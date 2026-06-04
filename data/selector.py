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

class ImageTrimmer:
    def __init__(self, root):
        self.root = root
        self.root.title("Cribador Pro - Clasificador Good/Bad")
        
        # --- MEJORA: Maximizar ventana ---
        # Obtenemos la resolución de la pantalla
        self.screen_width = self.root.winfo_screenwidth()
        self.screen_height = self.root.winfo_screenheight()
        
        # Establecemos la ventana inicial al tamaño de la pantalla
        self.root.geometry(f"{self.screen_width}x{self.screen_height}")
        
        # Minimizamos/Maximizamos nativamente (ideal para Windows, deja la barra de tareas visible)
        try:
            self.root.state('zoomed')
        except tk.TclError:
            pass # Si el OS no soporta 'zoomed' (ej. algunos Linux), ya tiene el tamaño de pantalla arriba

        self.root.configure(bg="#121212")

        self.directory = ""
        self.good_dir = ""
        self.bad_dir = ""
        self.image_list = []
        self.current_index = 0
        self.stats = {"good": 0, "bad": 0}

        # --- EVENTOS ---
        self.root.bind('<Right>', lambda e: self.process_image("good"))
        self.root.bind('<Left>', lambda e: self.process_image("bad"))

        # --- INTERFAZ ---
        self.header = tk.Frame(root, bg="#1a1a1a", height=80)
        self.header.pack(fill="x", side="top")

        # MEJORA: Botón con texto más grande
        tk.Button(self.header, text="📁 CARGAR CARPETA", command=self.load_folder, 
                  bg="#3d3d3d", fg="white", relief="flat", padx=15, pady=10,
                  font=("Segoe UI", 14, "bold")).pack(side="left", padx=20, pady=10)

        # MEJORA: Etiquetas de información y estadísticas más grandes
        self.label_info = tk.Label(self.header, text="Selecciona una carpeta para clasificar", 
                                   fg="#00ffcc", bg="#1a1a1a", font=("Segoe UI", 16, "bold"))
        self.label_info.pack(side="left", expand=True)

        self.label_stats = tk.Label(self.header, text="Good: 0 | Bad: 0", 
                                     fg="#ffffff", bg="#1a1a1a", font=("Segoe UI", 16, "bold"))
        self.label_stats.pack(side="right", padx=20)

        # Contenedor de imagen
        self.frame_main = tk.Frame(root, bg="#121212")
        self.frame_main.pack(expand=True, fill="both")

        self.label_display = tk.Label(self.frame_main, bg="#1e1e1e", bd=0)
        self.label_display.pack(expand=True, fill="both")

        # MEJORA: Footer con instrucciones más visibles
        self.footer = tk.Label(root, text="⬅️ IZQ: BAD  |  DER ➡️: GOOD", 
                               fg="#aaaaaa", bg="#121212", font=("Segoe UI", 18, "bold"), pady=15)
        self.footer.pack(side="bottom")

    def load_folder(self):
        self.directory = filedialog.askdirectory()
        if not self.directory: return

        self.good_dir = os.path.join(self.directory, "good")
        self.bad_dir = os.path.join(self.directory, "bad")
        
        for folder in [self.good_dir, self.bad_dir]:
            if not os.path.exists(folder):
                os.makedirs(folder)

        valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
        self.image_list = sorted([f for f in os.listdir(self.directory) 
                                  if f.lower().endswith(valid_extensions) 
                                  and os.path.isfile(os.path.join(self.directory, f))])

        if not self.image_list:
            messagebox.showwarning("Aviso", "No hay imágenes en la raíz de esta carpeta.")
            return

        self.current_index = 0
        self.stats = {"good": 0, "bad": 0}
        self.update_stats_label()
        self.show_image()

    def show_image(self):
        if not self.image_list:
            self.label_info.config(text="✨ ¡Proceso finalizado!")
            self.label_display.config(image='', text="No quedan más imágenes", fg="white", font=("Segoe UI", 24, "bold"))
            self.label_display.image = None
            return

        filename = self.image_list[0]
        self.label_info.config(text=f"Clasificando: {filename} ({len(self.image_list)} restantes)")

        path = os.path.join(self.directory, filename)
        try:
            img = Image.open(path)
            
            # --- MEJORA: Adaptar la imagen al tamaño dinámico de tu pantalla ---
            # Se resta espacio (250px aprox) para que el header y el footer no tapen la imagen
            max_width = self.screen_width - 100
            max_height = self.screen_height - 250
            
            img.thumbnail((max_width, max_height)) 
            
            img_tk = ImageTk.PhotoImage(img)
            self.label_display.config(image=img_tk)
            self.label_display.image = img_tk
        except Exception:
            self.image_list.pop(0)
            self.show_image()

    def process_image(self, category):
        if not self.image_list: return
        
        filename = self.image_list.pop(0)
        src_path = os.path.join(self.directory, filename)
        dest_dir = self.good_dir if category == "good" else self.bad_dir
        dest_path = os.path.join(dest_dir, filename)

        try:
            self.label_display.config(image='')
            self.label_display.image = None
            
            shutil.move(src_path, dest_path)
            self.stats[category] += 1
            self.update_stats_label()
        except Exception as e:
            messagebox.showerror("Error", f"Error al mover: {e}")
        
        self.show_image()

    def update_stats_label(self):
        self.label_stats.config(
            text=f"Good: {self.stats['good']} | Bad: {self.stats['bad']}"
        )

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageTrimmer(root)
    root.mainloop()