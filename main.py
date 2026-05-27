import torch
from utils import Kenaex_Detector, train_model, get_dataloaders

if __name__ == "__main__":

    VERSION = 4 
    TRAIN_DIR = "data/dataset/train"
    VAL_DIR = "data/dataset/val"
    
    print("Cargando el dataset y preparando los DataLoaders...")
    train_loader, val_loader = get_dataloaders(
        train_dir=TRAIN_DIR,
        val_dir=VAL_DIR,
        batch_size=128,   # Reduce a 16 u 8 si PyTorch te lanza un error de "Out of Memory" (OOM) en la GPU
        num_workers=4    # Si usas Windows y el script se congela o da error, cámbialo a 0
    )

    # 2. Configurar el dispositivo y el modelo
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo detectado para entrenamiento: {device}")
    
    # Instanciar el modelo customizado
    modelo = Kenaex_Detector(
                dims=[96, 192, 384, 768, 768, 768, 768], 
                depths=[2, 2, 6, 6, 2, 2, 2],
                drop_path_rate=0.2
            )
    
    # 3. Lanzar el entrenamiento
    print("Iniciando el bucle de entrenamiento...")
    modelo_entrenado = train_model(
        model=modelo,
        train_loader=train_loader,  
        val_loader=val_loader,      
        epochs=100,
        lr=5e-4,                    # ConvNeXt suele aguantar LRs un poco más altos con AdamW
        device=device,
        save_path=f'Kenaex_Detector_V{VERSION}.pth'
    )