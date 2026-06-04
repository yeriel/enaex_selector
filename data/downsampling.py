import os
import shutil

def igualar_carpetas(ruta_padre):
    # 1. Obtener la lista de subcarpetas (solo directorios)
    subcarpetas = [f.path for f in os.scandir(ruta_padre) if f.is_dir()]
    
    # Filtrar para no procesar una carpeta "extra" si ya existe
    subcarpetas = [d for d in subcarpetas if os.path.basename(d).lower() != "extra"]

    if len(subcarpetas) != 2:
        print(f"Error: Se esperaban 2 subcarpetas, se encontraron {len(subcarpetas)}.")
        return

    # 2. Listar imágenes en cada carpeta
    extensiones_validas = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
    archivos_c1 = sorted([f for f in os.listdir(subcarpetas[0]) if f.lower().endswith(extensiones_validas)])
    archivos_c2 = sorted([f for f in os.listdir(subcarpetas[1]) if f.lower().endswith(extensiones_validas)])

    n1, n2 = len(archivos_c1), len(archivos_c2)
    print(f"Carpeta '{os.path.basename(subcarpetas[0])}': {n1} imágenes")
    print(f"Carpeta '{os.path.basename(subcarpetas[1])}': {n2} imágenes")

    if n1 == n2:
        print("Ambas carpetas ya tienen la misma cantidad.")
        return

    # 3. Determinar cuál tiene más y cuál es el objetivo
    if n1 > n2:
        carpeta_origen = subcarpetas[0]
        archivos_a_mover = archivos_c1[n2:] # Los que sobran después del índice n2
        cantidad_a_mover = n1 - n2
    else:
        carpeta_origen = subcarpetas[1]
        archivos_a_mover = archivos_c2[n1:] # Los que sobran después del índice n1
        cantidad_a_mover = n2 - n1

    # 4. Crear carpeta "extra" y mover archivos
    ruta_extra = os.path.join(ruta_padre, "extra")
    if not os.path.exists(ruta_extra):
        os.makedirs(ruta_extra)

    print(f"Moviendo {cantidad_a_mover} archivos sobrantes a la carpeta 'extra'...")
    
    for nombre_archivo in archivos_a_mover:
        origen = os.path.join(carpeta_origen, nombre_archivo)
        destino = os.path.join(ruta_extra, nombre_archivo)
        
        # Manejar colisión de nombres en la carpeta extra
        if os.path.exists(destino):
            nombre_sin_ext, ext = os.path.splitext(nombre_archivo)
            destino = os.path.join(ruta_extra, f"{nombre_sin_ext}_copia{ext}")
            
        shutil.move(origen, destino)

    print("¡Proceso completado!")

# --- USO DEL SCRIPT ---
# Cambia esta ruta por la carpeta que contiene las dos subcarpetas
ruta_de_mi_carpeta = "dataset_final/" 
igualar_carpetas(ruta_de_mi_carpeta)