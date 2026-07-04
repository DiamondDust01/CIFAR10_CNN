import os
import numpy as np
import time
import shutil
import argparse
import logging
import matplotlib.pyplot as plt
import sys
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from tqdm import tqdm

import torch.multiprocessing as mp
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import ReduceLROnPlateau

# --- Robust Path Setup ---
# Add the script's own directory to the path to ensure that sibling modules (models, utils) can be found.
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from torchvision import datasets, transforms as T_v1
import seaborn as sns
from models import WideResNet
from utils import RandAugment, Cutout, cutmix_data
from results_manager import ResultsManager
from pathlib import Path

# ================= CONFIGURAÇÕES =================
parser = argparse.ArgumentParser(description='Treinamento WideResNet no CIFAR-10.')
parser.add_argument('--epochs', type=int, default=150, help='Número base de épocas para treinar.')
args = parser.parse_args()

BATCH_SIZE = 512 # Reduzir para 512 para evitar OOM em GPUs com menos VRAM
EPOCHS = args.epochs
LEARNING_RATE = 0.4         # LR inicial para SGD (ajustado para batch size maior)
# Permite que o script find_max_batch_size.py sobrescreva o batch size
if 'FORCED_BATCH_SIZE' in os.environ:
    BATCH_SIZE = int(os.environ['FORCED_BATCH_SIZE'])

MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
VALIDATION_SPLIT = 0.2
SEED = 42
RUN_NAME = 'cifar10_train'
WARMUP_EPOCHS = 5 # Primeiras 5 épocas com LR crescente para estabilidade
# --- Defesa Nível 8: Sistema de Versionamento Automático de Execuções ---
def find_and_prepare_run_dir(base_dir, total_epochs_from_args):
    """
    Busca por um treino inacabado. Se encontrar, pergunta ao usuário se deseja continuar.
    Retorna o diretório da execução e o checkpoint (se houver).
    """
    base_dir = os.path.join('outputs', base_dir)
    os.makedirs(base_dir, exist_ok=True)
    run_nums = [int(d.split('_')[1]) for d in os.listdir(base_dir) if d.startswith('run_')]
    
    if not run_nums:
        return os.path.join(base_dir, 'run_01'), None

    # Itera da execução mais recente para a mais antiga
    for run_num in sorted(run_nums, reverse=True):
        run_dir = os.path.join(base_dir, f'run_{run_num:02d}')
        checkpoint_path = os.path.join(run_dir, 'model', 'checkpoint.pth')
        backup_path = checkpoint_path + '.bak'

        checkpoint_to_load = None
        if os.path.exists(checkpoint_path):
            checkpoint_to_load = checkpoint_path
        elif os.path.exists(backup_path):
            checkpoint_to_load = backup_path
        
        if checkpoint_to_load:
            try:
                ckpt = torch.load(checkpoint_to_load, map_location='cpu', weights_only=False)
                last_epoch = ckpt.get('epoch', 0)
                total_epochs_in_run = ckpt.get('current_max_epochs', total_epochs_from_args)
                
                if last_epoch < total_epochs_in_run:
                    print("\n" + "="*60)
                    print(f"🚨 Execução anterior inacabada encontrada em: {os.path.relpath(run_dir)}")
                    print(f"   Progresso: Época {last_epoch} de {total_epochs_in_run}")
                    print("="*60)
                    answer = input("Deseja continuar esta execução? (s/n): ").lower().strip()
                    if answer == 's':
                        return run_dir, ckpt # Retorna o diretório E o checkpoint já carregado
            except Exception as e:
                print(f"⚠️ Aviso: Não foi possível ler o checkpoint em {os.path.relpath(run_dir)}. {e}")

    # Se nenhum treino inacabado foi encontrado ou o usuário recusou, cria um novo.
    new_run_num = max(run_nums) + 1 if run_nums else 1
    return os.path.join(base_dir, f'run_{new_run_num:02d}'), None

def run_training():
    OUTPUT_BASE_DIR, checkpoint = find_and_prepare_run_dir(RUN_NAME, EPOCHS)
    OUTPUT_MODEL_DIR = os.path.join(OUTPUT_BASE_DIR, 'model')
    OUTPUT_PLOTS_DIR = os.path.join(OUTPUT_BASE_DIR, 'results', 'plots')
    OUTPUT_REPORTS_DIR = os.path.join(OUTPUT_BASE_DIR, 'results', 'reports')

    os.makedirs(OUTPUT_MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_PLOTS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_REPORTS_DIR, exist_ok=True)

    # --- Sistema de Log Profissional ---
    log_path = os.path.join(OUTPUT_BASE_DIR, 'training.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] - %(message)s',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stdout)
        ]
    )

    try:
        if mp.get_start_method() != 'forkserver':
            mp.set_start_method('forkserver', force=True)
            logging.info("🚀 Usando 'forkserver' para multiprocessing. num_workers > 0 é agora mais seguro.")
    except (RuntimeError, ValueError):
        logging.warning("⚠️ Não foi possível definir o método de start para 'forkserver'. Mantendo o padrão.")

    logging.info(f"📂 Resultados serão salvos em: {OUTPUT_BASE_DIR}")

    torch.set_float32_matmul_precision('high')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"🔥 Dispositivo: {device}")
    if torch.cuda.is_available():
        logging.info(f"🧠 GPU: {torch.cuda.get_device_name(0)}")

    torch.backends.cudnn.benchmark = True

    from torchvision.transforms import v2 as T_v2

    # Transformação na CPU (apenas o essencial)
    cpu_transform = T_v1.ToTensor()

    # --- Agendamento de Augmentation ---
    # 1. Estratégia Agressiva (para fases de LR alto)
    aggressive_gpu_transform = T_v2.Compose([
        T_v2.RandomCrop(32, padding=4),
        T_v2.RandomHorizontalFlip(),
        T_v2.RandAugment(magnitude=14),
        # CutMix/MixUp são aplicados ANTES da normalização
        T_v2.RandomChoice([T_v2.CutMix(num_classes=10), T_v2.MixUp(num_classes=10)]),
        T_v2.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010]),
    ]).to(device)

    # 2. Estratégia Estável (para fase de LR baixo, ajuste fino)
    stable_gpu_transform = T_v2.Compose([
        T_v2.RandomCrop(32, padding=4), # Mantém augmentations espaciais
        T_v2.RandomHorizontalFlip(),
        T_v2.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010]),
    ]).to(device)

    logging.info("Carregando CIFAR‑10...")
    full_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=cpu_transform)
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=cpu_transform)

    val_size = int(len(full_dataset) * VALIDATION_SPLIT)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    logging.info(f"Treino: {train_size}, Validação: {val_size}, Teste: {len(test_dataset)}")

    model = WideResNet(depth=28, widen_factor=8, dropRate=0.3, num_classes=10).to(device)

    # --- Otimização de Performance Final: Channels Last ---
    model = model.to(memory_format=torch.channels_last)
    logging.info("🚀 Modelo convertido para o formato de memória 'Channels Last'.")


    # ================= CHECKPOINT (opcional) =================
    CHECKPOINT_PATH = os.path.join(OUTPUT_MODEL_DIR, 'checkpoint.pth')
    start_epoch = 0
    history = {'accuracy':[], 'val_accuracy':[], 'loss':[], 'val_loss':[], 'lr': []}
    best_val_acc = 0.0
    epochs_no_improve = 0
    EARLY_STOP_PATIENCE = 25 # Parar após 25 épocas sem melhora

    # --- Sistema de Extensão Adaptativa ---
    current_max_epochs = EPOCHS
    total_extended_epochs = 0
    MAX_EXTENSIONS = 5
    EXTENSION_AMOUNT = 10
    PERFORMANCE_THRESHOLD = 0.94 # Limiar mais alto para CIFAR-10
    threshold_reached_epoch = None

    if checkpoint:
        logging.info(f"🚨 Checkpoint encontrado! Carregando progresso...")
        
        # Lógica de carregamento inteligente para lidar com checkpoints antigos e novos
        state_dict = checkpoint['model_state_dict']
        if any(key.startswith('_orig_mod.') for key in state_dict.keys()):
            logging.warning("Detectado checkpoint de um modelo compilado. Removendo prefixos '_orig_mod.'.")
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                new_state_dict[k.replace('_orig_mod.', '')] = v
            state_dict = new_state_dict

        # Carrega o state_dict ANTES de compilar o modelo
        model.load_state_dict(state_dict)
        start_epoch = checkpoint['epoch']
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        history = checkpoint.get('history', history)
        epochs_no_improve = checkpoint.get('epochs_no_improve', 0)
        current_max_epochs = checkpoint.get('current_max_epochs', EPOCHS)
        total_extended_epochs = checkpoint.get('total_extended_epochs', 0)
        threshold_reached_epoch = checkpoint.get('threshold_reached_epoch', None)
        logging.info(f"👉 Retomando da época {start_epoch}")
    else:
        logging.info("🚀 Nenhum checkpoint encontrado. Iniciando do zero.")

    # --- Otimização de Performance Nível 1: Compilador torch.compile ---
    logging.info("🚀 Compilando o modelo com torch.compile() para máxima performance...")
    model = torch.compile(model, mode="reduce-overhead")

    # ================= OTIMIZADOR E SCHEDULER =================
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY, nesterov=True, foreach=True)

    # Carrega o estado do otimizador e do scheduler APÓS terem sido criados
    if checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # --- Otimização de Performance Nível 2: Automatic Mixed Precision (AMP) --- (Chamada atualizada)
    scaler = torch.amp.GradScaler()

    # ================= LOOP DE TREINAMENTO =================
    if start_epoch > 0:
        logging.info(f"🚀 Continuando treino do CIFAR-10 com WRN-28-8 a partir da época {start_epoch}.")
    else:
        logging.info(f"🚀 Iniciando treino do zero no CIFAR-10 com WRN-28-8 por {EPOCHS} épocas (base).")
        logging.warning("⚠️ A primeira época será mais lenta devido à compilação do modelo (torch.compile). Isso é normal e acontece apenas uma vez.")


    start_time = time.time()
    try:
        epoch = start_epoch
        while epoch < current_max_epochs:
            # --- NOVA ESTRATÉGIA DE LEARNING RATE DEFINITIVA ---
            if epoch < WARMUP_EPOCHS:
                # 1. Aquecimento por 5 épocas
                lr_scale = (epoch + 1) / WARMUP_EPOCHS
                current_lr = LEARNING_RATE * lr_scale
                gpu_transform = aggressive_gpu_transform
            elif epoch < WARMUP_EPOCHS + 10:
                # 2. LR alto por 10 épocas para convergência rápida
                current_lr = LEARNING_RATE
                gpu_transform = aggressive_gpu_transform
            else:
                # 3. LR estável de 0.01 para o resto do treino
                current_lr = 0.01
                gpu_transform = stable_gpu_transform
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
            model.train()
            running_loss, correct, total = 0., 0, 0
            
            num_batches = len(train_loader)
            log_interval = max(1, num_batches // 10) # Logar a cada 10%

            for i, (images, labels) in enumerate(train_loader):
                optimizer.zero_grad()
                
                # Usa autocast para rodar o forward pass em precisão mista
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    # Converte o lote de entrada para o formato channels_last
                    images, labels = images.to(device, memory_format=torch.channels_last), labels.to(device)
                    images, labels = gpu_transform(images, labels) # Augmentation na GPU (inclui CutMix/MixUp)
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                
                # --- Defesa Proativa: Gradient Clipping ---
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                scaler.step(optimizer)
                scaler.update()
                running_loss += loss.item() * images.size(0)

                # Detecção de Perda NaN com recuperação de checkpoint
                if torch.isnan(loss):
                    logging.error("="*60)
                    logging.error("🆘  PERDA NaN DETECTADA! O TREINAMENTO DIVERGIU.")
                    logging.error("   Iniciando recuperação a partir do último CHECKPOINT estável...")
                    logging.error("="*60)
                    
                    # Tenta carregar o checkpoint principal, se falhar, tenta o backup
                    try:
                        checkpoint = torch.load(CHECKPOINT_PATH, weights_only=False)
                    except:
                        logging.warning("Falha ao carregar checkpoint principal, tentando backup...")
                        checkpoint = torch.load(CHECKPOINT_PATH + '.bak')

                    model.load_state_dict(checkpoint['model_state_dict'])
                    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    optimizer.param_groups[0]['lr'] *= 0.5 # Reduz LR para segurança
                    logging.warning(f"   Checkpoint restaurado. LR reduzido para: {optimizer.param_groups[0]['lr']:.1e}")
                    epoch = checkpoint['epoch'] -1 # Reinicia a partir da época do checkpoint
                    break # Interrompe a época de treino
                
                # Log de progresso manual
                if (i + 1) % log_interval == 0 or (i + 1) == num_batches:
                    # Usar \r para sobrescrever a mesma linha no terminal
                    progress_msg = f"  Ep {epoch+1}/{current_max_epochs} | Progresso: {int(100 * (i + 1) / num_batches)}% | Loss: {loss.item():.4f}"
                    sys.stdout.write(f"\r{progress_msg}")
                    sys.stdout.flush()

            epoch_loss = running_loss / len(train_loader.dataset)
            epoch_acc = 0 # Acurácia de treino não é calculada com CutMix/MixUp
            history['loss'].append(epoch_loss)
            history['accuracy'].append(epoch_acc)

            model.eval()
            val_loss, val_correct, val_total = 0., 0, 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device, memory_format=torch.channels_last), labels.to(device)
                    images = T_v2.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])(images)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item() * images.size(0)
                    _, preds = torch.max(outputs, 1)
                    val_total += labels.size(0)
                    val_correct += (preds == labels).sum().item()
            val_loss /= val_total
            val_acc = val_correct / val_total
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_acc)
            
            current_lr = optimizer.param_groups[0]['lr']
            history['lr'].append(current_lr)

            # Limpa a linha de progresso antes de imprimir o resumo final da época
            sys.stdout.write("\r" + " " * 100 + "\r")
            logging.info(f"Ep {epoch+1}: Train Loss={epoch_loss:.4f} | Val Loss={val_loss:.4f}, Acc={val_acc:.4f} | LR: {current_lr:.1e} | No-Impr: {epochs_no_improve}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_path = os.path.join(OUTPUT_MODEL_DIR, 'cifar10_model.pth')
                # Salva o state_dict do modelo original, não do modelo compilado
                model_to_save = model._orig_mod if hasattr(model, '_orig_mod') else model
                torch.save(model_to_save.state_dict(), best_model_path)
                logging.info(f"  -> Melhor modelo salvo! (Val Acc={val_acc:.4f})")
                epochs_no_improve = 0

                if best_val_acc >= PERFORMANCE_THRESHOLD and total_extended_epochs < (MAX_EXTENSIONS * EXTENSION_AMOUNT):
                    current_max_epochs += EXTENSION_AMOUNT
                    total_extended_epochs += EXTENSION_AMOUNT
                    logging.info(f"📈 PERFORMANCE ALTA! Estendendo o treinamento em {EXTENSION_AMOUNT} épocas. Novo total: {current_max_epochs}")
                
                if best_val_acc >= PERFORMANCE_THRESHOLD and threshold_reached_epoch is None:
                    threshold_reached_epoch = epoch + 1
            else:
                epochs_no_improve += 1
            
            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                logging.info("="*60)
                logging.info(f"EARLY STOPPING: A acurácia de validação não melhora há {EARLY_STOP_PATIENCE} épocas.")
                logging.info("Encerrando o treinamento.")
                logging.info("="*60)
                break

            if (epoch + 1) % 10 == 0:
                temp_checkpoint_path = CHECKPOINT_PATH + '.tmp' # Checkpoints Atômicos
                # Para checkpoints, também salvamos o modelo original para consistência
                model_to_save = model._orig_mod if hasattr(model, '_orig_mod') else model
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model_to_save.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_acc': best_val_acc,
                    'history': history,
                    'epochs_no_improve': epochs_no_improve,
                    'current_max_epochs': current_max_epochs,
                    'total_extended_epochs': total_extended_epochs,
                    'threshold_reached_epoch': threshold_reached_epoch
                }, temp_checkpoint_path)
                if os.path.exists(CHECKPOINT_PATH):
                    os.rename(CHECKPOINT_PATH, CHECKPOINT_PATH + '.bak')
                os.rename(temp_checkpoint_path, CHECKPOINT_PATH)
                logging.info(f"  -> 💾 Checkpoint salvo na época {epoch + 1}!")

                # --- NOVO: Salva um relatório de performance do checkpoint ---
                try:
                    summary_path = os.path.join(OUTPUT_REPORTS_DIR, f'checkpoint_epoch_{epoch+1}_summary.txt')
                    with open(summary_path, 'w') as f:
                        f.write(f"--- Checkpoint Performance Summary ---\n\n")
                        f.write(f"Epoch: {epoch + 1}\n")
                        f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                        f.write("-" * 36 + "\n")
                        f.write(f"Validation Accuracy: {val_acc:.4f}\n")
                        f.write(f"Validation Loss:     {val_loss:.4f}\n")
                        f.write(f"Best Val Acc (so far): {best_val_acc:.4f}\n")
                        f.write(f"Current Learning Rate: {current_lr:.1e}\n")
                        f.write(f"Epochs without improve: {epochs_no_improve}\n")
                    logging.info(f"  -> 📄 Relatório do checkpoint salvo em: {os.path.relpath(summary_path)}")
                except Exception as e:
                    logging.error(f"  -> ❌ Falha ao salvar o relatório do checkpoint: {e}")

            
            epoch += 1

    finally:
        # Finalização Segura
        logging.info("="*60)
        logging.info("FINALIZANDO: Executando avaliação final e salvando relatórios.")
        logging.info("="*60)

        end_time = time.time()
        total_duration = end_time - start_time
        duration_str = time.strftime("%H:%M:%S", time.gmtime(total_duration))
        logging.info(f"--- RELATÓRIO DE CRONOMETRAGEM ---")
        logging.info(f"Início: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")
        logging.info(f"Fim:    {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
        logging.info(f"Duração Total: {duration_str}")
        if threshold_reached_epoch:
            logging.info("--- RELATÓRIO DE TREINAMENTO ADAPTATIVO ---")
            logging.info(f"🎯 Meta de {PERFORMANCE_THRESHOLD*100:.0f}% de acurácia atingida na época: {threshold_reached_epoch}")
            logging.info(f"📈 Total de épocas extras adicionadas: {total_extended_epochs}")
            logging.info(f"🏁 Treinamento finalizado com um total de {current_max_epochs} épocas planejadas.")
            logging.info("-----------------------------------------")

        best_model_path = os.path.join(OUTPUT_MODEL_DIR, 'cifar10_model.pth')
        if os.path.exists(best_model_path):
            # Carrega o state_dict no modelo original
            model_to_load = model._orig_mod if hasattr(model, '_orig_mod') else model
            model_to_load.load_state_dict(torch.load(best_model_path))
            logging.info("✅ Melhor modelo restaurado para avaliação final.")

            model.eval()
            all_preds, all_labels = [], []
            with torch.no_grad():
                for images, labels in test_loader:
                    images, labels = images.to(device, memory_format=torch.channels_last), labels.to(device)
                    images = T_v2.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])(images)
                    outputs = model(images)
                    _, preds = torch.max(outputs, 1)
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

            test_acc = accuracy_score(all_labels, all_preds) * 100
            logging.info(f"🎯 Acurácia Teste Final (CIFAR-10): {test_acc:.2f}%")

            # ================= NOVO SISTEMA DE SALVAMENTO DE RESULTADOS =================
            logging.info("="*60)
            logging.info("💾 Salvando resultados completos do treinamento...")
            logging.info("="*60)
            
            results_manager = ResultsManager(OUTPUT_BASE_DIR, dataset_name='CIFAR-10')
            
            # Define nomes das classes do CIFAR-10
            cifar10_classes = [
                'airplane', 'automobile', 'bird', 'cat', 'deer',
                'dog', 'frog', 'horse', 'ship', 'truck'
            ]
            results_manager.set_class_names(cifar10_classes)
            
            # Prepara parâmetros do modelo
            model_params = {
                'architecture': 'WideResNet-28-8',
                'depth': 28,
                'widen_factor': 8,
                'dropout_rate': 0.3,
                'num_classes': 10,
                'input_size': '32x32'
            }
            
            # Salva todos os resultados
            results_manager.save_final_results(
                predictions=np.array(all_preds),
                true_labels=np.array(all_labels),
                history=history,
                test_accuracy=test_acc / 100,  # Converte para decimal
                start_time=start_time,
                end_time=end_time,
                num_epochs=epoch,
                best_val_acc=best_val_acc,
                model_params=model_params
            )
            
            # Remove a mensagem genérica e adiciona um resumo detalhado dos locais de salvamento.
            logging.info("="*60)
            logging.info("🗂️  RESUMO DOS ARQUIVOS SALVOS")
            logging.info("="*60)
            logging.info(f"  - Log completo do treino: {log_path}")
            logging.info(f"  - Melhor modelo (.pth):   {best_model_path}")
            logging.info(f"  - Relatórios (txt, html): {OUTPUT_REPORTS_DIR}")
            logging.info(f"  - Gráficos (png):         {OUTPUT_PLOTS_DIR}")
            logging.info("="*60)
        else:
            logging.error("❌ Melhor modelo não encontrado. Não foi possível gerar relatórios finais.")

if __name__ == '__main__':
    run_training()