import torch
import os
# Asegúrate de importar tu modelo correctamente desde tu archivo utils
from utils import Kenaex_Detector 

def export_to_onnx(pth_path, onnx_path):
    print("Iniciando proceso de exportación a ONNX...")
    
    # 1. Configurar dispositivo (CPU es suficiente para exportar)
    device = torch.device("cpu")
    
    # 2. Instanciar la arquitectura original
    modelo = Kenaex_Detector(
        dims=[96, 192, 384, 768, 768, 768, 768], 
        depths=[2, 2, 6, 6, 2, 2, 2],
        drop_path_rate=0.2 
    )
    
    # 3. Cargar los pesos entrenados
    if not os.path.exists(pth_path):
        print(f"❌ Error: No se encontró el archivo de pesos: {pth_path}")
        return
        
    modelo.load_state_dict(torch.load(pth_path, map_location=device, weights_only=True))
    
    # 4. Poner el modelo en modo evaluación (MUY IMPORTANTE)
    # Esto desactiva el Dropout y fija las estadísticas del LayerNorm
    modelo.eval()
    modelo.to(device)
    
    # 5. Crear un tensor simulado (Dummy Input) con la forma exacta que espera el modelo
    # Formato: [Batch Size, Canales (RGB), Alto, Ancho]
    dummy_input = torch.randn(1, 3, 256, 256, device=device)
    
    # 6. Exportar
    print(f"Exportando modelo a {onnx_path}...")
    torch.onnx.export(
        modelo,                       # El modelo en memoria
        dummy_input,                  # El tensor de prueba
        onnx_path,                    # Ruta de salida
        export_params=True,           # Guardar los pesos dentro del archivo
        opset_version=18,             # Versión de ONNX compatible con ConvNeXt
        do_constant_folding=True,     # Optimización interna de ONNX
        input_names=['input_image'],  # Nombre de la entrada
        output_names=['logits'],      # Nombre de la salida (recordemos que escupe logits crudos)
        dynamic_axes={                # Permitir que el batch_size cambie en el futuro si quieres procesar varias fotos a la vez
            'input_image': {0: 'batch_size'},
            'logits': {0: 'batch_size'}
        }
    )
    
    print("✅ ¡Exportación completada con éxito!")

if __name__ == "__main__":
    # Ajusta los nombres si guardaste tu modelo con otra versión
    ARCHIVO_PTH = "Kenaex_Detector_V4.pth"
    ARCHIVO_ONNX = "Kenaex_Detector_V4.onnx"
    
    export_to_onnx(ARCHIVO_PTH, ARCHIVO_ONNX)