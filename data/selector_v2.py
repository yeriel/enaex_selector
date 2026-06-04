# /// script
# dependencies = [
#     "Pillow",
# ]
# ///

import os
import shutil
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

class ImageRefiner:
    def __init__(self, root):
        self.root = root
        self.root.title("Cribador Pro - Depurador (Izquierda: Mantener / Derecha: Mover)")
        
        # --- Maximizar ventana ---
        self.screen_width = self.root.winfo_screenwidth()
        self.screen_height = self.root.winfo_screenheight()
        self.root.geometry(f"{self.screen_width}x{self.screen_height}")
        
        try:
            self.root.state('zoomed')
        except tk.TclError:
            pass 

        self.root.configure(bg="#121212")

        # Variables de estado
        self.src_dir = ""
        self.dest_dir = ""
        self.image_list = []
        self.stats = {"mantenidas": 0, "movidas": 0}

        # --- EVENTOS ---
        self.root.bind('<Left>', lambda e: self.process_image("keep"))   # Izquierda = Se queda
        self.root.bind('<Right>', lambda e: self.process_image("move"))  # Derecha = Se va al destino

        # --- INTERFAZ ---
        self.header = tk.Frame(root, bg="#1a1a1a", height=80)
        self.header.pack(fill="x", side="top")

        # Panel de botones Origen/Destino
        self.btn_frame = tk.Frame(self.header, bg="#1a1a1a")
        self.btn_frame.pack(side="left", padx=20, pady=10)

        tk.Button(self.btn_frame, text="📁 1. ORIGEN", command=self.load_source, 
                  bg="#2b5797", fg="white", relief="flat", padx=10, pady=5,
                  font=("Segoe UI", 12, "bold")).pack(side="top", pady=2, fill="x")
                  
        tk.Button(self.btn_frame, text="📁 2. DESTINO", command=self.load_dest, 
                  bg="#b91d47", fg="white", relief="flat", padx=10, pady=5,
                  font=("Segoe UI", 12, "bold")).pack(side="bottom", pady=2, fill="x")

        # --- NUEVO: Panel para Adelantar (Saltar N imágenes) ---
        self.skip_frame = tk.Frame(self.header, bg="#1a1a1a")
        self.skip_frame.pack(side="left", padx=10, pady=10)

        tk.Label(self.skip_frame, text="Adelantar N imágenes:", fg="#ffffff", bg="#1a1a1a", font=("Segoe UI", 10)).pack(side="top")
        
        self.skip_controls = tk.Frame(self.skip_frame, bg="#1a1a1a")
        self.skip_controls.pack(side="top", pady=2)
        
        # Input para definir cuántas imágenes saltar (por defecto 5)
        self.entry_skip = tk.Entry(self.skip_controls, width=5, font=("Segoe UI", 12), justify="center")
        self.entry_skip.insert(0, "5")
        self.entry_skip.pack(side="left", padx=5)
        
        # Botón para ejecutar el salto
        tk.Button(self.skip_controls, text="⏭️ Saltar", command=self.skip_images,
                  bg="#d35400", fg="white", relief="flat", padx=10, pady=2,
                  font=("Segoe UI", 10, "bold")).pack(side="left")
        # -------------------------------------------------------

        self.label_info = tk.Label(self.header, text="Configura Origen y Destino", 
                                   fg="#00ffcc", bg="#1a1a1a", font=("Segoe UI", 16, "bold"))
        self.label_info.pack(side="left", expand=True)

        self.label_stats = tk.Label(self.header, text="Mantenidas: 0 | Movidas: 0", 
                                     fg="#ffffff", bg="#1a1a1a", font=("Segoe UI", 16, "bold"))
        self.label_stats.pack(side="right", padx=20)

        # Contenedor de imagen
        self.frame_main = tk.Frame(root, bg="#121212")
        self.frame_main.pack(expand=True, fill="both")

        self.label_display = tk.Label(self.frame_main, bg="#1e1e1e", bd=0)
        self.label_display.pack(expand=True, fill="both")

        # Footer
        self.footer = tk.Label(root, text="⬅️ IZQ: MANTENER  |  DER ➡️: MOVER A DESTINO", 
                               fg="#aaaaaa", bg="#121212", font=("Segoe UI", 18, "bold"), pady=15)
        self.footer.pack(side="bottom")

    def load_source(self):
        directory = filedialog.askdirectory(title="Carpeta ORIGEN")
        if not directory: return
        self.src_dir = directory
        valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
        self.image_list = sorted([f for f in os.listdir(self.src_dir) 
                                  if f.lower().endswith(valid_extensions) 
                                  and os.path.isfile(os.path.join(self.src_dir, f))])
        if not self.image_list:
            messagebox.showwarning("Aviso", "No hay imágenes en origen.")
            return
        self.check_ready_and_start()

    def load_dest(self):
        directory = filedialog.askdirectory(title="Carpeta DESTINO")
        if not directory: return
        self.dest_dir = directory
        self.check_ready_and_start()

    def check_ready_and_start(self):
        if self.src_dir and self.dest_dir:
            if self.src_dir == self.dest_dir:
                messagebox.showerror("Error", "Origen y destino deben ser diferentes.")
                return
            self.stats = {"mantenidas": 0, "movidas": 0}
            self.update_stats_label()
            self.show_image()

    def show_image(self):
        if not self.image_list or not self.src_dir or not self.dest_dir:
            if self.src_dir and self.dest_dir:
                self.label_info.config(text="✨ ¡Proceso finalizado!")
                self.label_display.config(image='', text="No quedan imágenes", fg="white", font=("Segoe UI", 24, "bold"))
            return

        filename = self.image_list[0]
        self.label_info.config(text=f"Revisando: {filename} ({len(self.image_list)} restantes)")
        path = os.path.join(self.src_dir, filename)
        
        try:
            with Image.open(path) as img:
                max_width = self.screen_width - 100
                max_height = self.screen_height - 250
                
                img_copy = img.copy()
                img_copy.thumbnail((max_width, max_height)) 
                img_tk = ImageTk.PhotoImage(img_copy)
                
            self.label_display.config(image=img_tk)
            self.label_display.image = img_tk
        except Exception as e:
            print(f"Error cargando la imagen: {e}") 
            self.image_list.pop(0)
            self.show_image()

    def process_image(self, action):
        if not self.image_list or not self.src_dir or not self.dest_dir: return
        
        filename = self.image_list.pop(0)
        src_path = os.path.join(self.src_dir, filename)

        if action == "move":
            dest_path = os.path.join(self.dest_dir, filename)
            try:
                self.label_display.config(image='')
                self.label_display.image = None
                
                shutil.move(src_path, dest_path)
                self.stats["movidas"] += 1
            except Exception as e:
                messagebox.showerror("Error", f"Fallo al mover:\n{e}")
                self.image_list.insert(0, filename)
                return
        else:
            self.stats["mantenidas"] += 1

        self.update_stats_label()
        self.show_image()

    # --- NUEVA FUNCIÓN: Adelantar imágenes ---
    def skip_images(self):
        if not self.image_list or not self.src_dir or not self.dest_dir:
            return

        try:
            # Obtenemos el número ingresado en el Entry
            n_to_skip = int(self.entry_skip.get())
            if n_to_skip <= 0:
                return
        except ValueError:
            messagebox.showwarning("Error", "Ingresa un número válido para adelantar.")
            return

        # Nos aseguramos de no intentar saltar más imágenes de las que quedan
        actual_skip = min(n_to_skip, len(self.image_list))
        
        # Eliminamos las imágenes de la lista (simulando la acción "mantener")
        for _ in range(actual_skip):
            self.image_list.pop(0)
            self.stats["mantenidas"] += 1
            
        self.update_stats_label()
        self.show_image()

    def update_stats_label(self):
        self.label_stats.config(text=f"Mantenidas: {self.stats['mantenidas']} | Movidas: {self.stats['movidas']}")

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageRefiner(root)
    root.mainloop()