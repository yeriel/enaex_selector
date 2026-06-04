import onnxruntime as ort
import numpy as np
import os
import shutil
from PIL import Image
from tqdm import tqdm

def run_ultra_fast_classifier(onnx_path, source_dir, output_dir, batch_size=4):
    """
    Clasificador optimizado para imágenes grandes (4K).
    Separa imágenes en carpetas 'good' y 'bad' moviendo los archivos.
    """
    
    # 1. Configuración de ONNX para CPU (Usa todos los núcleos disponibles)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = os.cpu_count()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    try:
        session = ort.InferenceSession(onnx_path, sess_options=opts, providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
    except Exception as e:
        print(f"❌ Error al cargar el modelo ONNX: {e}")
        return

    # 2. Crear carpetas de destino
    for cat in ['good', 'bad']:
        os.makedirs(os.path.join(output_dir, cat), exist_ok=True)

    # 3. Listar archivos
    valid_exts = ('.png', '.jpg', '.jpeg', '.webp')
    files = [f for f in os.listdir(source_dir) if f.lower().endswith(valid_exts)]
    
    if not files:
        print(f"❌ No se encontraron imágenes válidas en: {source_dir}")
        return

    print(f"🚀 Iniciando clasificación de {len(files)} imágenes...")
    print(f"📦 Batch Size: {batch_size} | 🧠 RAM: 16GB optimizada")

    def preprocess_image(img_path):
        """
        Preprocesamiento robusto:
        - Carga eficiente.
        - Redimensionado rápido para 4K.
        - Forzado de float32 para evitar error tensor(double).
        """
        with Image.open(img_path) as img:
            # Redimensionar antes de convertir a array ahorra mucha RAM
            img_resized = img.convert('RGB').resize((256, 256), resample=Image.Resampling.BOX)
            img_data = np.array(img_resized).astype('float32') / 255.0
            
        # Normalización estándar de ImageNet en float32
        mean = np.array([0.485, 0.456, 0.406], dtype='float32')
        std = np.array([0.229, 0.224, 0.225], dtype='float32')
        
        # Operación matemática y transposición (HWC -> CHW)
        normalized = (img_data - mean) / std
        return normalized.transpose(2, 0, 1).astype('float32')

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    # 4. Bucle principal por lotes
    for i in tqdm(range(0, len(files), batch_size), desc="Procesando", unit="batch"):
        batch_files = files[i:i + batch_size]
        batch_paths = [os.path.join(source_dir, f) for f in batch_files]
        
        try:
            # Cargar y apilar el lote
            batch_tensors = [preprocess_image(p) for p in batch_paths]
            input_batch = np.stack(batch_tensors)
            
            # Ejecutar Inferencia
            outputs = session.run(None, {input_name: input_batch})[0]
            
            # Procesar resultados del lote
            # El modelo suele devolver (Batch, 1) o (Batch,)
            probs = sigmoid(outputs.flatten())
            
            for idx, prob in enumerate(probs):
                # Decisión
                label = 'good' if prob >= 0.5 else 'bad'
                
                # Mover archivo (Más rápido que copiar para generar datasets)
                dest_path = os.path.join(output_dir, label, batch_files[idx])
                shutil.move(batch_paths[idx], dest_path)
            
            # Limpieza explícita de memoria del lote
            del input_batch
            del batch_tensors

        except Exception as e:
            print(f"\n⚠️ Error en el lote que empieza con {batch_files[0]}: {e}")
            continue

    print("\n" + "="*40)
    print("✅ PROCESO FINALIZADO")
    print(f"📂 Origen: {source_dir} (ahora vacío o solo con errores)")
    print(f"📂 Destino: {output_dir}")
    print("="*40)

if __name__ == "__main__":
    # --- CONFIGURACIÓN DE RUTAS ---
    # Asegúrate de que estas carpetas existan o ajusta los nombres
    MODELO_PATH = "../weights/Kenaex_Detector_V1.onnx"
    CARPETA_ENTRADA = "raw" 
    CARPETA_SALIDA = "dataset_collahuasi"
    
    # Recomendado para 16GB RAM y fotos 4K: batch_size entre 2 y 4
    run_ultra_fast_classifier(
        onnx_path=MODELO_PATH,
        source_dir=CARPETA_ENTRADA,
        output_dir=CARPETA_SALIDA,
        batch_size=128
    )