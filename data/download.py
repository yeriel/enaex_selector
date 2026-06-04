import asyncio
import csv
import httpx
from pathlib import Path
from tqdm.asyncio import tqdm

# --- CONFIGURACIÓN ---
CSV_FILE = 'urls.csv'
FOLDER_RAW = Path('m')
#FOLDER_RESULTS = Path('z_results_azure')
CONCURRENCIA_MAX = 20  # Ajusta según tu velocidad de internet

async def descargar_archivo(client, url, carpeta_destino, semaforo, pbar):
    url = url.strip().strip('"').strip("'")
    if not url or not url.startswith('http'):
        pbar.update(1)
        return

    nombre_archivo = url.split('/')[-1].split('?')[0]
    ruta_final = carpeta_destino / nombre_archivo

    # Verificación de existencia para evitar redescarga
    if ruta_final.exists():
        # Opcional: print(f"⏭️ Saltando (ya existe): {nombre_archivo}")
        pbar.update(1)
        return

    async with semaforo:
        try:
            response = await client.get(url, timeout=20.0, follow_redirects=True)
            
            if response.status_code == 200:
                ruta_final.write_bytes(response.content)
            else:
                # Si quieres ver errores específicos, puedes usar pbar.write()
                pbar.write(f"❌ Error {response.status_code} en {nombre_archivo}")
        except Exception as e:
            pbar.write(f"⚠️ Fallo en {nombre_archivo}: {e}")
        finally:
            pbar.update(1)

async def main():
    # Crear carpetas
    FOLDER_RAW.mkdir(parents=True, exist_ok=True)
    #FOLDER_RESULTS.mkdir(parents=True, exist_ok=True)

    lista_descargas = []

    # Leer el CSV
    try:
        with open(CSV_FILE, mode='r', encoding='utf-8') as f:
            lector = csv.DictReader(f)
            for fila in lector:
                url_raw = fila.get('image_url')
                #url_res = fila.get('ia_results_url')

                if url_raw:
                    lista_descargas.append((url_raw, FOLDER_RAW))
                # if url_res:
                #    lista_descargas.append((url_res, FOLDER_RESULTS))
    except FileNotFoundError:
        print(f"❌ No se encontró el archivo {CSV_FILE}")
        return

    if not lista_descargas:
        print("No hay URLs para procesar.")
        return

    semaforo = asyncio.Semaphore(CONCURRENCIA_MAX)
    limits = httpx.Limits(max_keepalive_connections=5, max_connections=CONCURRENCIA_MAX)

    # Configuración de la barra de progreso
    print(f"🚀 Procesando {len(lista_descargas)} archivos...")
    
    async with httpx.AsyncClient(limits=limits) as client:
        # Usamos tqdm para envolver el proceso
        with tqdm(total=len(lista_descargas), unit="file", desc="Descargando") as pbar:
            tareas = [
                descargar_archivo(client, url, carpeta, semaforo, pbar) 
                for url, carpeta in lista_descargas
            ]
            await asyncio.gather(*tareas)

if __name__ == "__main__":
    try:
        asyncio.run(main())
        print("\n✨ ¡Proceso finalizado con éxito!")
    except KeyboardInterrupt:
        print("\n\n🚫 Proceso cancelado por el usuario.")