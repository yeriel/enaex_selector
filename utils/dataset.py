import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

class ProcesamientoDataset(Dataset):
    """
    Dataset personalizado para la clasificación binaria de imágenes.
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        # Definimos qué carpeta corresponde a qué etiqueta (0 o 1)
        # Ajusta los nombres de las carpetas si los tuyos son diferentes
        self.class_to_idx = {
            'bad': 0, 
            'good': 1
        }
        
        # Recorremos las carpetas para guardar las rutas de las imágenes y sus etiquetas
        for class_name, label in self.class_to_idx.items():
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                print(f"Advertencia: No se encontró la carpeta {class_dir}")
                continue
                
            for file_name in os.listdir(class_dir):
                # Filtramos para asegurarnos de que sean imágenes
                if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    self.image_paths.append(os.path.join(class_dir, file_name))
                    self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 1. Cargar la imagen
        img_path = self.image_paths[idx]
        # Convertimos a RGB por si hay imágenes en blanco y negro o con canal Alfa (RGBA)
        image = Image.open(img_path).convert("RGB") 
        
        # 2. Obtener la etiqueta
        label = self.labels[idx]
        
        # 3. Aplicar transformaciones (Resize a 256x256, Tensores, etc.)
        if self.transform:
            image = self.transform(image)
            
        return image, label

def get_dataloaders(train_dir, val_dir, batch_size=32, num_workers=4):
    """
    Configura las transformaciones y retorna los DataLoaders listos para el entrenamiento.
    """
    # Estadísticas de ImageNet (Estándar para normalizar modelos como ConvNeXt)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    # Transformaciones para ENTRENAMIENTO (Incluye Data Augmentation)
    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)), # Tu requerimiento estricto de entrada
        transforms.RandomHorizontalFlip(p=0.5), # Aumento de datos básico
        transforms.RandomRotation(15),          # Rotación leve para mayor robustez
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    # Transformaciones para VALIDACIÓN (Sin Data Augmentation, solo preparación)
    val_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    # Instanciar los Datasets
    train_dataset = ProcesamientoDataset(root_dir=train_dir, transform=train_transforms)
    val_dataset = ProcesamientoDataset(root_dir=val_dir, transform=val_transforms)

    print(f"Imágenes de entrenamiento encontradas: {len(train_dataset)}")
    print(f"Imágenes de validación encontradas: {len(val_dataset)}")

    # Crear los DataLoaders
    # shuffle=True en train para que el modelo no aprenda de memoria el orden
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True # Acelera la transferencia de datos a la GPU
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader
