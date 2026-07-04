# Projeto CIFAR10_CNN com WideResNet

Este é um pacote autônomo para treinar um modelo WideResNet-28-8 no dataset CIFAR-10.

## 🚀 Como Usar

### 1. Instalação (Recomendado: Conda)
Este método recria o ambiente exato usado no desenvolvimento, garantindo máxima compatibilidade.
```bash
conda env create -f environment.yml
conda activate rocm_env
```

### Alternativa: Instalação com Pip
Se você não usa Conda, pode instalar as dependências com pip.
```bash
pip install -r requirements.txt
```

### 2. Executar o Treinamento
Para iniciar um novo treinamento a partir do zero, execute o seguinte comando a partir da pasta `CIFAR10_CNN/`:
```bash
python src/train.py --epochs 150
```
Os resultados serão salvos em uma nova pasta dentro de `outputs/`.

### 3. Resultados Incluídos
Este pacote já inclui os resultados da `run_06` do projeto original, localizados em `outputs/run_01/`. Você pode explorar esses resultados para ver a performance esperada.

Observações:

Essa é a versão resumida do projeto, sem testes de versões que antecedem o cifar 10 e sem alguns arquivos de checkpoint que excedem o limite de tamanho aceito no upload, a versao completa e sem cortes (com possíveis erros) está no arquivo zip do Google Drive.