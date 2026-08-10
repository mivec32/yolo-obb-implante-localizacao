import torch
import ultralytics
import os
from ultralytics import RTDETR
import keras

def main():
    #VERIFICAMOS AS VERSÕES E SE A GPU ESTÁ DISPONÍVEL
    print("Hello from dentes-implantes-ufac!")
    print("Torch:", torch.__version__)
    print("CUDA disponível:", torch.cuda.is_available())
    print("Keras:", keras.__version__)
    # Verifica se a GPU está disponível
    if torch.cuda.is_available():
        print(f"GPU disponível: {torch.cuda.get_device_name(0)}")
        print("CUDA usada pelo Torch:", torch.version.cuda)
    else:
        print("Nenhuma GPU encontrada. Usando a CPU.")

    print("Capacidade de computo do GPU:", torch.cuda.get_device_capability(0)) 
    print("versão doUltralytics:", ultralytics.__version__)

    #INICIAMOS TREIAMENTOS COM RTDETR
    # 1. Define o caminho correto para o arquivo data.yaml dentro da sua pasta
    # Usamos aspas para garantir que o Python leia corretamente os espaços no nome da pasta
    dataset_path = "Dental Implants 2.0.v3i.yaml.yolo26/data.yaml"
    # Verifica se o arquivo realmente existe antes de iniciar
    if not os.path.exists(dataset_path):
        print(f"Erro: O arquivo {dataset_path} não foi encontrado!")
        print("Verifique se o script Python está na mesma pasta que o diretório do dataset.")
    else:
        print(" Arquivo data.yaml encontrado com sucesso!")
        # 2. Carrega o modelo RT-DETR pré-treinado
        model = RTDETR('rtdetr-l.pt')
        results = model.train(
        data=dataset_path, # Aponta para o arquivo yaml correto
        epochs=100,
        imgsz=480,         # Resolução segura para não estourar a VRAM de 4GB
        batch=2,           # Batch size pequeno obrigatório para placas de 4GB
        device=0,          # Força o uso da GPU NVIDIA
        amp=True,          # Ativa precisão mista para economizar memória da placa
        workers=2          # Evita sobrecarga de processamento
        )
        

if __name__ == "__main__":
    main()