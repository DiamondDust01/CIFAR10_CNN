"""
Sistema de Gerenciamento de Resultados para Treinamento de CNN
Salva automaticamente: logs, gráficos, relatórios, métricas em JSON e HTML
"""

import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support, balanced_accuracy_score
)
from datetime import datetime
from pathlib import Path


class ResultsManager:
    """Gerencia o salvamento de todos os resultados do treinamento"""
    
    def __init__(self, output_base_dir, dataset_name='CIFAR-10'):
        self.output_base_dir = output_base_dir
        self.dataset_name = dataset_name
        self.reports_dir = os.path.join(output_base_dir, 'results', 'reports')
        self.plots_dir = os.path.join(output_base_dir, 'results', 'plots')
        
        # Cria diretórios se não existirem
        os.makedirs(self.reports_dir, exist_ok=True)
        os.makedirs(self.plots_dir, exist_ok=True)
        
        self.metrics = {}
        self.class_names = None
        
    def set_class_names(self, class_names):
        """Define os nomes das classes"""
        self.class_names = class_names
        
    def save_final_results(self, predictions, true_labels, history, 
                          test_accuracy, start_time, end_time, 
                          num_epochs, best_val_acc=None, model_params=None):
        """
        Salva todos os resultados do treinamento
        
        Args:
            predictions: array de predições do modelo
            true_labels: array de labels verdadeiros
            history: dict com histórico de loss/acurácia
            test_accuracy: acurácia final de teste
            start_time: timestamp de início
            end_time: timestamp de fim
            num_epochs: número de épocas treinadas
            best_val_acc: melhor acurácia de validação
            model_params: dict com parâmetros do modelo
        """
        
        # Calcula métricas
        self._calculate_metrics(predictions, true_labels, test_accuracy, 
                               start_time, end_time, num_epochs, best_val_acc, model_params)
        
        # Salva em diferentes formatos
        self.save_text_report(predictions, true_labels)
        self.save_json_metrics()
        self.save_html_report(predictions, true_labels, history, num_epochs)
        self.save_detailed_plots(predictions, true_labels, history)
        self.save_performance_summary()
        
        print(f"\n✅ Todos os resultados salvos em: {self.reports_dir}")
        
    def _calculate_metrics(self, predictions, true_labels, test_accuracy, 
                          start_time, end_time, num_epochs, best_val_acc, model_params):
        """Calcula e armazena todas as métricas"""
        
        # Métricas básicas
        self.metrics['dataset'] = self.dataset_name
        self.metrics['timestamp'] = datetime.now().isoformat()
        self.metrics['test_accuracy'] = float(test_accuracy)
        self.metrics['best_val_accuracy'] = float(best_val_acc) if best_val_acc else None
        self.metrics['num_epochs'] = int(num_epochs)
        self.metrics['num_predictions'] = len(predictions)
        self.metrics['num_classes'] = len(np.unique(true_labels))
        
        # Tempo
        duration = end_time - start_time
        self.metrics['duration_seconds'] = duration
        self.metrics['duration_formatted'] = time.strftime("%H:%M:%S", time.gmtime(duration))
        self.metrics['start_time'] = datetime.fromtimestamp(start_time).isoformat()
        self.metrics['end_time'] = datetime.fromtimestamp(end_time).isoformat()
        
        # Métricas por classe
        precision, recall, f1, support = precision_recall_fscore_support(
            true_labels, predictions, labels=range(self.metrics['num_classes']), 
            zero_division=0
        )
        
        self.metrics['per_class_metrics'] = {
            int(i): {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1_score': float(f1[i]),
                'support': int(support[i])
            }
            for i in range(self.metrics['num_classes'])
        }
        
        # Métricas agregadas
        self.metrics['macro_precision'] = float(np.mean(precision))
        self.metrics['macro_recall'] = float(np.mean(recall))
        self.metrics['macro_f1'] = float(np.mean(f1))
        self.metrics['weighted_f1'] = float(np.average(f1, weights=support))
        self.metrics['balanced_accuracy'] = float(balanced_accuracy_score(true_labels, predictions))
        
        # Parâmetros do modelo
        if model_params:
            self.metrics['model_params'] = model_params
            
    def save_text_report(self, predictions, true_labels):
        """Salva relatório detalhado em formato texto"""
        
        report_path = os.path.join(self.reports_dir, 'final_report.txt')
        
        with open(report_path, 'w', encoding='utf-8') as f:
            # Cabeçalho
            f.write("=" * 80 + "\n")
            f.write(f"RELATÓRIO FINAL DE TREINAMENTO - {self.dataset_name}\n")
            f.write("=" * 80 + "\n\n")
            
            # Timestamp
            f.write(f"Data e Hora: {self.metrics['timestamp']}\n")
            f.write(f"Início: {self.metrics['start_time']}\n")
            f.write(f"Fim: {self.metrics['end_time']}\n")
            f.write(f"Duração Total: {self.metrics['duration_formatted']}\n\n")
            
            # Resultados principais
            f.write("-" * 80 + "\n")
            f.write("RESULTADOS PRINCIPAIS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Acurácia Teste Final: {self.metrics['test_accuracy']:.4f} ({self.metrics['test_accuracy']*100:.2f}%)\n")
            if self.metrics['best_val_accuracy']:
                f.write(f"Melhor Acurácia Validação: {self.metrics['best_val_accuracy']:.4f} ({self.metrics['best_val_accuracy']*100:.2f}%)\n")
            f.write(f"Acurácia Balanceada: {self.metrics['balanced_accuracy']:.4f} ({self.metrics['balanced_accuracy']*100:.2f}%)\n")
            f.write(f"Épocas Treinadas: {self.metrics['num_epochs']}\n")
            f.write(f"Total de Predições: {self.metrics['num_predictions']}\n")
            f.write(f"Número de Classes: {self.metrics['num_classes']}\n\n")
            
            # Métricas agregadas
            f.write("-" * 80 + "\n")
            f.write("MÉTRICAS AGREGADAS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Macro Precision: {self.metrics['macro_precision']:.4f}\n")
            f.write(f"Macro Recall: {self.metrics['macro_recall']:.4f}\n")
            f.write(f"Macro F1-Score: {self.metrics['macro_f1']:.4f}\n")
            f.write(f"Weighted F1-Score: {self.metrics['weighted_f1']:.4f}\n\n")
            
            # Relatório por classe
            f.write("-" * 80 + "\n")
            f.write("RELATÓRIO POR CLASSE\n")
            f.write("-" * 80 + "\n")
            f.write(classification_report(true_labels, predictions, 
                                        target_names=self.class_names if self.class_names else None))
            
            # Matriz de confusão (texto)
            f.write("\n" + "-" * 80 + "\n")
            f.write("MATRIZ DE CONFUSÃO\n")
            f.write("-" * 80 + "\n")
            cm = confusion_matrix(true_labels, predictions)
            f.write(str(cm) + "\n")
            
    def save_json_metrics(self):
        """Salva métricas em JSON para processamento posterior"""
        
        json_path = os.path.join(self.reports_dir, 'metrics.json')
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.metrics, f, indent=2, ensure_ascii=False)
            
    def save_html_report(self, predictions, true_labels, history, num_epochs):
        """Salva relatório em HTML com visualizações"""
        
        html_path = os.path.join(self.reports_dir, 'report.html')
        
        # Prepara dados para gráficos
        cm = confusion_matrix(true_labels, predictions)
        
        html_content = f"""
        <!DOCTYPE html>
        <html lang="pt-BR">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Relatório de Treinamento - {self.dataset_name}</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                body {{
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    margin: 0;
                    padding: 20px;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    min-height: 100vh;
                }}
                .container {{
                    max-width: 1200px;
                    margin: 0 auto;
                    background: white;
                    border-radius: 10px;
                    box-shadow: 0 10px 40px rgba(0,0,0,0.3);
                    padding: 30px;
                }}
                h1 {{
                    color: #333;
                    border-bottom: 3px solid #667eea;
                    padding-bottom: 10px;
                    text-align: center;
                }}
                h2 {{
                    color: #667eea;
                    margin-top: 30px;
                    border-left: 4px solid #667eea;
                    padding-left: 10px;
                }}
                .metrics-grid {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                    gap: 15px;
                    margin: 20px 0;
                }}
                .metric-card {{
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white;
                    padding: 15px;
                    border-radius: 8px;
                    text-align: center;
                    box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                }}
                .metric-card .label {{
                    font-size: 12px;
                    opacity: 0.9;
                    margin-bottom: 5px;
                }}
                .metric-card .value {{
                    font-size: 24px;
                    font-weight: bold;
                }}
                .chart {{
                    margin: 30px 0;
                    border: 1px solid #eee;
                    border-radius: 8px;
                    padding: 15px;
                    background: #f9f9f9;
                }}
                table {{
                    width: 100%;
                    border-collapse: collapse;
                    margin: 20px 0;
                }}
                th, td {{
                    border: 1px solid #ddd;
                    padding: 12px;
                    text-align: left;
                }}
                th {{
                    background: #667eea;
                    color: white;
                }}
                tr:nth-child(even) {{
                    background: #f9f9f9;
                }}
                .timestamp {{
                    color: #666;
                    font-size: 12px;
                    text-align: center;
                    margin-top: 20px;
                    padding-top: 20px;
                    border-top: 1px solid #ddd;
                }}
                .good {{ color: #27ae60; font-weight: bold; }}
                .warning {{ color: #f39c12; font-weight: bold; }}
                .bad {{ color: #e74c3c; font-weight: bold; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>📊 Relatório de Treinamento - {self.dataset_name}</h1>
                
                <h2>📈 Métricas Principais</h2>
                <div class="metrics-grid">
                    <div class="metric-card">
                        <div class="label">Acurácia Teste</div>
                        <div class="value">{self.metrics['test_accuracy']*100:.2f}%</div>
                    </div>
                    <div class="metric-card">
                        <div class="label">Acurácia Balanceada</div>
                        <div class="value">{self.metrics['balanced_accuracy']*100:.2f}%</div>
                    </div>
                    <div class="metric-card">
                        <div class="label">Épocas</div>
                        <div class="value">{self.metrics['num_epochs']}</div>
                    </div>
                    <div class="metric-card">
                        <div class="label">Duração</div>
                        <div class="value">{self.metrics['duration_formatted']}</div>
                    </div>
                </div>
                
                <h2>⏱️ Informações de Execução</h2>
                <table>
                    <tr>
                        <th>Propriedade</th>
                        <th>Valor</th>
                    </tr>
                    <tr>
                        <td>Início</td>
                        <td>{self.metrics['start_time']}</td>
                    </tr>
                    <tr>
                        <td>Fim</td>
                        <td>{self.metrics['end_time']}</td>
                    </tr>
                    <tr>
                        <td>Duração Total</td>
                        <td>{self.metrics['duration_formatted']}</td>
                    </tr>
                    <tr>
                        <td>Dataset</td>
                        <td>{self.metrics['dataset']}</td>
                    </tr>
                    <tr>
                        <td>Número de Predições</td>
                        <td>{self.metrics['num_predictions']}</td>
                    </tr>
                    <tr>
                        <td>Número de Classes</td>
                        <td>{self.metrics['num_classes']}</td>
                    </tr>
                </table>
                
                <h2>📊 Métricas Agregadas</h2>
                <table>
                    <tr>
                        <th>Métrica</th>
                        <th>Valor</th>
                    </tr>
                    <tr>
                        <td>Macro Precision</td>
                        <td>{self.metrics['macro_precision']:.4f}</td>
                    </tr>
                    <tr>
                        <td>Macro Recall</td>
                        <td>{self.metrics['macro_recall']:.4f}</td>
                    </tr>
                    <tr>
                        <td>Macro F1-Score</td>
                        <td>{self.metrics['macro_f1']:.4f}</td>
                    </tr>
                    <tr>
                        <td>Weighted F1-Score</td>
                        <td>{self.metrics['weighted_f1']:.4f}</td>
                    </tr>
                </table>
                
                <div class="timestamp">
                    Gerado em: {datetime.now().strftime('%d/%m/%Y às %H:%M:%S')}
                </div>
            </div>
        </body>
        </html>
        """
        
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
            
    def save_detailed_plots(self, predictions, true_labels, history):
        """Salva múltiplos gráficos detalhados"""
        
        num_classes = self.metrics['num_classes']
        cm = confusion_matrix(true_labels, predictions)
        
        # 1. Matriz de Confusão Normalizada
        plt.figure(figsize=(12, 10))
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', 
                   xticklabels=range(num_classes), yticklabels=range(num_classes))
        plt.title('Matriz de Confusão Normalizada', fontsize=16, fontweight='bold')
        plt.ylabel('Label Verdadeiro', fontsize=12)
        plt.xlabel('Predição', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'confusion_matrix_normalized.png'), dpi=150)
        plt.close()
        
        # 2. Acurácia por Classe
        precision, recall, _, support = precision_recall_fscore_support(
            true_labels, predictions, labels=range(num_classes), zero_division=0
        )
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Precision por classe
        ax1.bar(range(num_classes), precision)
        ax1.set_xlabel('Classe', fontsize=12)
        ax1.set_ylabel('Precision', fontsize=12)
        ax1.set_title('Precision por Classe', fontsize=14, fontweight='bold')
        ax1.set_ylim([0, 1])
        ax1.grid(axis='y', alpha=0.3)
        
        # Recall por classe
        ax2.bar(range(num_classes), recall, color='orange')
        ax2.set_xlabel('Classe', fontsize=12)
        ax2.set_ylabel('Recall', fontsize=12)
        ax2.set_title('Recall por Classe', fontsize=14, fontweight='bold')
        ax2.set_ylim([0, 1])
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'precision_recall_per_class.png'), dpi=150)
        plt.close()
        
        # 3. Histórico de Treinamento (se disponível)
        if history:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Loss
            if 'loss' in history and 'val_loss' in history:
                axes[0, 0].plot(history['loss'], label='Treino', linewidth=2)
                axes[0, 0].plot(history['val_loss'], label='Validação', linewidth=2)
                axes[0, 0].set_xlabel('Época')
                axes[0, 0].set_ylabel('Loss')
                axes[0, 0].set_title('Histórico de Loss', fontweight='bold')
                axes[0, 0].legend()
                axes[0, 0].grid(True, alpha=0.3)
            
            # Acurácia
            if 'accuracy' in history and 'val_accuracy' in history:
                axes[0, 1].plot(history['accuracy'], label='Treino', linewidth=2)
                axes[0, 1].plot(history['val_accuracy'], label='Validação', linewidth=2)
                axes[0, 1].set_xlabel('Época')
                axes[0, 1].set_ylabel('Acurácia')
                axes[0, 1].set_title('Histórico de Acurácia', fontweight='bold')
                axes[0, 1].legend()
                axes[0, 1].grid(True, alpha=0.3)
            
            # Learning Rate
            if 'lr' in history:
                axes[1, 0].plot(history['lr'], color='green', linewidth=2)
                axes[1, 0].set_xlabel('Época')
                axes[1, 0].set_ylabel('Learning Rate')
                axes[1, 0].set_title('Histórico de Learning Rate', fontweight='bold')
                axes[1, 0].grid(True, alpha=0.3)
                axes[1, 0].set_yscale('log')
            
            # Distribuição de suporte por classe
            axes[1, 1].bar(range(num_classes), support, color='steelblue')
            axes[1, 1].set_xlabel('Classe')
            axes[1, 1].set_ylabel('Número de Amostras')
            axes[1, 1].set_title('Distribuição de Classes (Suporte)', fontweight='bold')
            axes[1, 1].grid(axis='y', alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.plots_dir, 'training_analysis.png'), dpi=150)
            plt.close()
            
    def save_performance_summary(self):
        """Salva um sumário visual de performance"""
        
        summary_path = os.path.join(self.reports_dir, 'performance_summary.txt')
        
        # Calcula rating baseado na acurácia
        acc = self.metrics['test_accuracy']
        if acc >= 0.95:
            rating = "⭐⭐⭐⭐⭐ EXCELENTE"
        elif acc >= 0.90:
            rating = "⭐⭐⭐⭐ BOM"
        elif acc >= 0.80:
            rating = "⭐⭐⭐ SATISFATÓRIO"
        elif acc >= 0.70:
            rating = "⭐⭐ RAZOÁVEL"
        else:
            rating = "⭐ PRECISA MELHORAR"
        
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("╔" + "═" * 78 + "╗\n")
            f.write("║" + f"  SUMÁRIO DE PERFORMANCE - {self.dataset_name}".ljust(78) + "║\n")
            f.write("╚" + "═" * 78 + "╝\n\n")
            
            f.write(f"🎯 RATING: {rating}\n\n")
            
            f.write("📊 ESTATÍSTICAS PRINCIPAIS:\n")
            f.write(f"   • Acurácia Teste: {self.metrics['test_accuracy']*100:.2f}%\n")
            f.write(f"   • Acurácia Balanceada: {self.metrics['balanced_accuracy']*100:.2f}%\n")
            f.write(f"   • Macro F1-Score: {self.metrics['macro_f1']:.4f}\n")
            f.write(f"   • Weighted F1-Score: {self.metrics['weighted_f1']:.4f}\n\n")
            
            f.write("⏱️  INFORMAÇÕES DE TEMPO:\n")
            f.write(f"   • Início: {self.metrics['start_time']}\n")
            f.write(f"   • Fim: {self.metrics['end_time']}\n")
            f.write(f"   • Duração: {self.metrics['duration_formatted']}\n")
            f.write(f"   • Épocas: {self.metrics['num_epochs']}\n\n")
            
            f.write("📈 DADOS:\n")
            f.write(f"   • Total de Predições: {self.metrics['num_predictions']}\n")
            f.write(f"   • Número de Classes: {self.metrics['num_classes']}\n")
            if self.metrics['best_val_accuracy']:
                f.write(f"   • Melhor Val Accuracy: {self.metrics['best_val_accuracy']*100:.2f}%\n\n")
            
            f.write("📂 ARQUIVOS GERADOS:\n")
            f.write(f"   • Relatório de Texto: {os.path.join(self.reports_dir, 'final_report.txt')}\n")
            f.write(f"   • Relatório HTML: {os.path.join(self.reports_dir, 'report.html')}\n")
            f.write(f"   • Métricas JSON: {os.path.join(self.reports_dir, 'metrics.json')}\n")
            f.write(f"   • Gráficos: {self.plots_dir}\n\n")
            
            f.write("✅ Sistema de gerenciamento de resultados ativado!\n")
