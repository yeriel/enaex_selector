import onnxruntime as ort
import numpy as np
import os
import sys
from PIL import Image
from torchvision import transforms
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def run_validation(onnx_path, val_dir):
    # Nombre base para archivos de salida
    model_name = os.path.splitext(os.path.basename(onnx_path))[0]
    log_filename = f"results_{model_name}.txt"
    plot_filename = f"confusion_matrix_{model_name}.png"

    # Redirigir la salida a un archivo y a la consola simultáneamente
    class Logger(object):
        def __init__(self, filename):
            self.terminal = sys.stdout
            self.log = open(filename, "w", encoding="utf-8")
        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)
        def flush(self):
            pass

    sys.stdout = Logger(log_filename)

    print(f"🚀 Iniciando validación del modelo: {onnx_path}")
    
    # 1. Configuración de ONNX
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    
    # 2. Preparación de datos
    class_mapping = {'bad': 0, 'good': 1}
    y_true = []
    y_pred = []
    
    preprocess = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Recolectar todas las rutas de imágenes primero para tqdm
    all_images = []
    for class_name, class_idx in class_mapping.items():
        folder_path = os.path.join(val_dir, class_name)
        if os.path.exists(folder_path):
            for img_name in os.listdir(folder_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    all_images.append((os.path.join(folder_path, img_name), class_idx))

    if not all_images:
        print("❌ No se encontraron imágenes en las rutas especificadas.")
        return

    # 3. Inferencia con barra de progreso
    print(f"📸 Procesando {len(all_images)} imágenes...")
    for img_path, class_idx in tqdm(all_images, desc="Validando", unit="img", file=sys.stderr):
        try:
            image = Image.open(img_path).convert("RGB")
            input_tensor = preprocess(image).unsqueeze(0).numpy()
            
            outputs = session.run(None, {input_name: input_tensor})
            logit = outputs[0][0][0]
            prob = sigmoid(logit)
            
            prediction = 1 if prob >= 0.5 else 0
            y_true.append(class_idx)
            y_pred.append(prediction)
        except Exception as e:
            print(f"\n❌ Error en {img_path}: {e}")

    # 4. Cálculo de métricas
    print("\n" + "="*50)
    print(f"📊 REPORTE DE MÉTRICAS: {model_name}")
    print("="*50)
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    metrics_str = (
        f"Muestra total: {len(y_true)} imágenes\n"
        f"Accuracy:      {acc:.4f}\n"
        f"Precision:     {prec:.4f}\n"
        f"Recall:        {rec:.4f}\n"
        f"F1-Score:      {f1:.4f}\n"
    )
    print(metrics_str)
    print("Detalle por clase:")
    print(classification_report(y_true, y_pred, target_names=list(class_mapping.keys())))

    # 5. Generar y guardar Matriz de Confusión
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_mapping.keys(), 
                yticklabels=class_mapping.keys())
    plt.title(f'Matriz de Confusión - {model_name}')
    plt.xlabel('Predicción (Modelo)')
    plt.ylabel('Realidad (Etiqueta)')
    
    plt.savefig(plot_filename)
    print(f"✅ Resultados guardados en: {log_filename}")
    print(f"✅ Matriz de confusión guardada como: {plot_filename}")
    
    # Restaurar sys.stdout y cerrar log
    sys.stdout.log.close()
    sys.stdout = sys.stdout.terminal

if __name__ == "__main__":
    # CONFIGURACIÓN
    MODELO_ONNX = "weights/Kenaex_Detector_V1.onnx"
    DATASET_VAL = "data/dataset/test" 
    
    # Asegúrate de tener instalados: pip install tqdm scikit-learn matplotlib seaborn
    run_validation(MODELO_ONNX, DATASET_VAL)