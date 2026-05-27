# /// script
# dependencies = [
#   "tqdm",
# ]
# ///

import os
import shutil
import random
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

def get_tasks_generator(source_root, output_root, split_ratio, categories):
    """Generador que entrega una tarea a la vez para ahorrar RAM."""
    for cat in categories:
        cat_path = os.path.join(source_root, cat)
        if not os.path.exists(cat_path):
            continue
            
        files = os.listdir(cat_path)
        random.seed(42)
        random.shuffle(files)
        
        split_idx = int(len(files) * split_ratio)
        
        for i, f in enumerate(files):
            folder_type = "train" if i < split_idx else "val"
            dest_dir = os.path.join(output_root, folder_type, cat)
            os.makedirs(dest_dir, exist_ok=True)
            
            # Solo entregamos las rutas, no cargamos el contenido
            yield (os.path.join(cat_path, f), os.path.join(dest_dir, f))

def copy_file(paths):
    """Función de trabajador para copiar un archivo."""
    src, dst = paths
    try:
        shutil.copy2(src, dst)
    except Exception as e:
        return f"Error en {src}: {e}"
    return None

def main():
    source_root = "data/raw"
    output_root = "dataset_1"
    categories = ["good", "bad"]
    split_ratio = 0.8

    # 1. Contar archivos primero (rápido) para la barra de progreso
    print("🔍 Contando archivos...")
    total_files = sum([len(os.listdir(os.path.join(source_root, c))) for c in categories if os.path.exists(os.path.join(source_root, c))])

    # 2. Procesar con generador y límite de hilos
    print(f"📦 Procesando {total_files} archivos...")
    
    # max_workers=None usa (número de CPUs * 5), pero para I/O disco
    # a veces menos es más estable. Aquí lo limitamos a 8-16.
    with ThreadPoolExecutor(max_workers=12) as executor:
        tasks = get_tasks_generator(source_root, output_root, split_ratio, categories)
        
        # list(tqdm(...)) obliga a cargar todo. Usamos un loop manual sobre el iterador:
        for _ in tqdm(executor.map(copy_file, tasks), total=total_files, desc="Progreso", unit="file"):
            pass

    print("\n✅ Proceso completado sin agotar la memoria.")

if __name__ == "__main__":
    main()