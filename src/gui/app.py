import os
import sys
import cv2
import time
from PIL import Image
import customtkinter as ctk

src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
project_root = os.path.dirname(src_dir)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from inference import CrackDetector, CLASS_TRANSLATIONS

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

CLASS_HEX_COLORS = {
    "alligator cracking": "#e74c3c",     
    "edge cracking": "#e67e22",          
    "longitudinal cracking": "#9b59b6",  
    "manhole": "#7f8c8d",                
    "patching": "#2ecc71",               
    "pothole": "#f1c40f",                
    "rutting": "#1abc9c",                
    "transverse cracking": "#3498db"     
}

RU_TO_ENG_CLASS = {v: k for k, v in CLASS_TRANSLATIONS.items()}

class RoadDamageApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("Детектор дефектов дорожного покрытия (Вариант 9)")
        self.geometry("1200x800")
        self.minsize(1050, 720)
        
        self.available_models = ["yolov8n", "rtdetr", "faster_rcnn", "fcos", "retinanet"]
        self.active_model_name = "rtdetr"
        self.checkpoints_dir = os.path.join(project_root, "runs", "checkpoints")
        
        self.detector = CrackDetector(model_name=self.active_model_name, checkpoints_dir=self.checkpoints_dir)
        
        self.loaded_image_path = None
        self.current_processed_img = None
        self.zoom_factor = 1.0
        
        self.setup_layout()
        
    def setup_layout(self):
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=0, minsize=280) 
        self.grid_columnconfigure(1, weight=1)              
        
        self.sidebar = ctk.CTkFrame(self, corner_radius=0, fg_color="#f1f3f5")
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(10, weight=1) 
        
        self.sidebar_label = ctk.CTkLabel(
            self.sidebar, 
            text="Дорожный Контроль", 
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color="#2c3e50"
        )
        self.sidebar_label.grid(row=0, column=0, padx=20, pady=(25, 5))
        
        self.subtitle_label = ctk.CTkLabel(
            self.sidebar, 
            text="Вариант 9 • Детекция дефектов", 
            font=ctk.CTkFont(family="Segoe UI", size=12, slant="italic"), 
            text_color="#7f8c8d"
        )
        self.subtitle_label.grid(row=1, column=0, padx=20, pady=(0, 25))
        
        self.model_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.model_frame.grid(row=2, column=0, padx=20, pady=10, sticky="ew")
        
        self.model_title = ctk.CTkLabel(
            self.model_frame, 
            text="Архитектура нейросети:", 
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), 
            anchor="w"
        )
        self.model_title.pack(fill="x", pady=(0, 5))
        
        self.model_menu = ctk.CTkComboBox(
            self.model_frame, 
            values=self.available_models, 
            command=self.change_model,
            font=ctk.CTkFont(family="Segoe UI", size=13)
        )
        self.model_menu.set(self.active_model_name)
        self.model_menu.pack(fill="x")
        
        self.conf_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.conf_frame.grid(row=3, column=0, padx=20, pady=15, sticky="ew")
        
        self.conf_title = ctk.CTkLabel(
            self.conf_frame, 
            text="Порог уверенности: 0.25", 
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"), 
            anchor="w"
        )
        self.conf_title.pack(fill="x", pady=(0, 5))
        
        self.conf_slider = ctk.CTkSlider(
            self.conf_frame, 
            from_=0.1, 
            to=1.0, 
            number_of_steps=18, 
            command=self.update_conf_label
        )
        self.conf_slider.set(0.25)
        self.conf_slider.pack(fill="x")
        
        self.action_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.action_frame.grid(row=4, column=0, padx=20, pady=15, sticky="ew")
        
        self.btn_load_image = ctk.CTkButton(
            self.action_frame, 
            text="Загрузить фото", 
            command=self.load_image, 
            height=38,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            fg_color="#3498db",
            hover_color="#2980b9"
        )
        self.btn_load_image.pack(fill="x", pady=6)
        
        self.btn_reset = ctk.CTkButton(
            self.action_frame, 
            text="Сбросить", 
            command=self.reset_all, 
            height=38, 
            font=ctk.CTkFont(family="Segoe UI", size=13),
            fg_color="#e74c3c", 
            hover_color="#c0392b"
        )
        self.btn_reset.pack(fill="x", pady=6)
        
        self.workspace = ctk.CTkFrame(self, fg_color="#f8f9fa", corner_radius=0)
        self.workspace.grid(row=0, column=1, sticky="nsew", padx=0, pady=0)
        
        self.workspace.grid_rowconfigure(0, weight=0, minsize=75)
        self.workspace.grid_rowconfigure(1, weight=1)            
        self.workspace.grid_rowconfigure(2, weight=0, minsize=65)
        self.workspace.grid_columnconfigure(0, weight=1)         
        self.workspace.grid_columnconfigure(1, weight=0, minsize=450)
        
        self.header_frame = ctk.CTkFrame(self.workspace, height=60, fg_color="white", corner_radius=8, border_width=1, border_color="#e9ecef")
        self.header_frame.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=15, pady=(15, 10))
        
        self.lbl_status = ctk.CTkLabel(
            self.header_frame, 
            text="Статус: Ожидание загрузки изображения", 
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            text_color="#2c3e50"
        )
        self.lbl_status.pack(side="left", padx=15, pady=15)
        
        self.lbl_latency = ctk.CTkLabel(
            self.header_frame, 
            text="Время инференса: -- мс", 
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            text_color="#7f8c8d"
        )
        self.lbl_latency.pack(side="right", padx=15, pady=15)
        
        self.viewer_container = ctk.CTkFrame(self.workspace, fg_color="#e9ecef", corner_radius=8, border_width=1, border_color="#dee2e6")
        self.viewer_container.grid(row=1, column=0, sticky="nsew", padx=15, pady=15)
        
        self.viewer_container.grid_propagate(False)
        self.viewer_container.pack_propagate(False)
        
        self.display_label = ctk.CTkLabel(
            self.viewer_container, 
            text="Пожалуйста, выберите фото для анализа дефектов дорожного покрытия", 
            text_color="#495057", 
            font=ctk.CTkFont(family="Segoe UI", size=14)
        )
        self.display_label.pack(expand=True, fill="both")
        
        self.stats_frame = ctk.CTkFrame(self.workspace, fg_color="white", corner_radius=8, border_width=1, border_color="#e9ecef")
        self.stats_frame.grid(row=1, column=1, sticky="nsew", padx=15, pady=15)
        
        self.lbl_stats_title = ctk.CTkLabel(
            self.stats_frame, 
            text="Сводка дефектов", 
            font=ctk.CTkFont(family="Segoe UI", size=16, weight="bold"),
            text_color="#2c3e50"
        )
        self.lbl_stats_title.pack(pady=(20, 15))
        
        self.defects_container = ctk.CTkFrame(self.stats_frame, fg_color="transparent")
        self.defects_container.pack(fill="both", expand=True, padx=15)
        
        self.defect_rows = {}
        self.defect_labels = {}
        
        for ru_name in CLASS_TRANSLATIONS.values():
            eng_name = RU_TO_ENG_CLASS[ru_name]
            hex_color = CLASS_HEX_COLORS[eng_name]
            
            row_frame = ctk.CTkFrame(self.defects_container, fg_color="#f8f9fa", height=36, corner_radius=6)
            row_frame.pack(fill="x", pady=4)
            row_frame.pack_propagate(False)
            
            badge = ctk.CTkLabel(
                row_frame, 
                text=" ■", 
                text_color=hex_color, 
                font=ctk.CTkFont(size=16)
            )
            badge.pack(side="left", padx=(8, 2))
            
            count_lbl = ctk.CTkLabel(
                row_frame, 
                text="0", 
                font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
                text_color="#7f8c8d",
                width=30,
                anchor="e"
            )
            count_lbl.pack(side="right", padx=10)
            
            name_lbl = ctk.CTkLabel(
                row_frame, 
                text=ru_name, 
                font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
                text_color="#495057",
                anchor="w"
            )
            name_lbl.pack(side="left", padx=5, fill="x", expand=True)
            
            self.defect_rows[ru_name] = row_frame
            self.defect_labels[ru_name] = count_lbl
            
        self.total_frame = ctk.CTkFrame(self.stats_frame, fg_color="#f8f9fa", height=45, corner_radius=6, border_width=1, border_color="#dee2e6")
        self.total_frame.pack(fill="x", padx=15, pady=(15, 20))
        self.total_frame.pack_propagate(False)
        
        self.total_label = ctk.CTkLabel(
            self.total_frame, 
            text="Всего дефектов: 0", 
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"), 
            text_color="#27ae60",
            anchor="w"
        )
        self.total_label.pack(side="left", padx=15, fill="both", expand=True)
        
        self.zoom_frame = ctk.CTkFrame(self.workspace, height=45, fg_color="white", corner_radius=8, border_width=1, border_color="#e9ecef")
        self.zoom_frame.grid(row=2, column=0, columnspan=2, sticky="ew", padx=15, pady=(5, 15))
        self.zoom_frame.pack_propagate(False)
        
        self.lbl_zoom = ctk.CTkLabel(
            self.zoom_frame, 
            text="Масштаб: 100%", 
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color="#495057"
        )
        self.lbl_zoom.pack(side="left", padx=15)
        
        self.btn_zoom_out = ctk.CTkButton(
            self.zoom_frame, 
            text="-", 
            width=30, 
            height=26, 
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#95a5a6",
            hover_color="#7f8c8d",
            command=self.zoom_out
        )
        self.btn_zoom_out.pack(side="left", padx=5)
        
        self.zoom_slider = ctk.CTkSlider(
            self.zoom_frame, 
            from_=0.1, 
            to=2.0, 
            number_of_steps=19, 
            command=self.on_zoom_slider_change,
            width=180
        )
        self.zoom_slider.set(1.0)
        self.zoom_slider.pack(side="left", padx=5)
        
        self.btn_zoom_in = ctk.CTkButton(
            self.zoom_frame, 
            text="+", 
            width=30, 
            height=26, 
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#95a5a6",
            hover_color="#7f8c8d",
            command=self.zoom_in
        )
        self.btn_zoom_in.pack(side="left", padx=5)
        
        self.btn_zoom_fit = ctk.CTkButton(
            self.zoom_frame, 
            text="Вписать в окно", 
            width=110, 
            height=26, 
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            fg_color="#3498db",
            hover_color="#2980b9",
            command=self.zoom_fit
        )
        self.btn_zoom_fit.pack(side="left", padx=15)
        
        self.viewer_container.bind("<Configure>", self.on_viewer_resize)
        self._last_resize_time = 0
        
    def on_viewer_resize(self, event):
        if self.current_processed_img is not None:
            now = time.time()
            if now - self._last_resize_time > 0.05:
                self._last_resize_time = now
                self.display_processed_frame(self.current_processed_img)
                
    def on_zoom_slider_change(self, val):
        self.zoom_factor = float(val)
        self.lbl_zoom.configure(text=f"Масштаб: {int(self.zoom_factor * 100)}%")
        if self.current_processed_img is not None:
            self.display_processed_frame(self.current_processed_img)
            
    def zoom_in(self):
        new_val = min(2.0, self.zoom_slider.get() + 0.1)
        self.zoom_slider.set(new_val)
        self.on_zoom_slider_change(new_val)
        
    def zoom_out(self):
        new_val = max(0.1, self.zoom_slider.get() - 0.1)
        self.zoom_slider.set(new_val)
        self.on_zoom_slider_change(new_val)
        
    def zoom_fit(self):
        self.zoom_slider.set(1.0)
        self.on_zoom_slider_change(1.0)
        
    def update_conf_label(self, val):
        self.conf_title.configure(text=f"Порог уверенности: {val:.2f}")
        if self.loaded_image_path:
            self.process_static_image()
            
    def change_model(self, model_name):
        self.lbl_status.configure(text=f"Загрузка модели {model_name}...")
        self.update()
        self.active_model_name = model_name
        self.detector.set_model(model_name)
        self.lbl_status.configure(text=f"Модель {model_name} успешно загружена")
        
        if self.loaded_image_path:
            self.process_static_image()
            

            
    def load_image(self):
        file_path = ctk.filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if not file_path:
            return
            
        self.loaded_image_path = file_path
        self.lbl_status.configure(text=f"Фото загружено: {os.path.basename(file_path)}")
        self.process_static_image()
        
    def process_static_image(self):
        if not self.loaded_image_path:
            return
            
        conf = self.conf_slider.get()
        try:
            annotated_img, stats, latency = self.detector.run_inference(self.loaded_image_path, conf)
            self.current_processed_img = annotated_img
            self.display_processed_frame(annotated_img)
            self.update_stats_ui(stats, latency)
        except Exception as e:
            self.lbl_status.configure(text=f"Ошибка обработки изображения: {str(e)}")
            
    def display_processed_frame(self, frame_bgr):
        if frame_bgr is None:
            return
            
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        
        w_container = self.viewer_container.winfo_width()
        h_container = self.viewer_container.winfo_height()
        
        if w_container <= 10 or h_container <= 10:
            w_container = 750
            h_container = 550
            
        padding = 24
        max_w = max(10, w_container - padding)
        max_h = max(10, h_container - padding)
        
        w_img, h_img = pil_img.size
        ratio = min(max_w / w_img, max_h / h_img)
        w_fit = w_img * ratio
        h_fit = h_img * ratio
        
        new_w = max(10, int(w_fit * self.zoom_factor))
        new_h = max(10, int(h_fit * self.zoom_factor))
        
        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(new_w, new_h))
        
        self.display_label.configure(image=ctk_img, text="")
        self.display_label.image = ctk_img
        
    def update_stats_ui(self, stats, latency):
        self.lbl_latency.configure(text=f"Время инференса: {latency:.1f} мс")
        
        total = 0
        for ru_name in CLASS_TRANSLATIONS.values():
            count = stats.get(ru_name, 0)
            total += count
            
            self.defect_labels[ru_name].configure(text=str(count))
            
            if count > 0:
                self.defect_rows[ru_name].configure(fg_color="#fdf2e9")
                self.defect_labels[ru_name].configure(text_color="#e67e22")
            else:
                self.defect_rows[ru_name].configure(fg_color="#f8f9fa")
                self.defect_labels[ru_name].configure(text_color="#7f8c8d")
                
        self.total_label.configure(text=f"Всего дефектов: {total}")
        if total > 0:
            self.total_label.configure(text_color="#e74c3c")
            self.total_frame.configure(border_color="#f5b041")
        else:
            self.total_label.configure(text_color="#27ae60")
            self.total_frame.configure(border_color="#dee2e6")
            
    def reset_all(self):
        self.loaded_image_path = None
        self.current_processed_img = None
        self.display_label.configure(image=None, text="Пожалуйста, выберите фото для анализа дефектов дорожного покрытия")
        self.lbl_status.configure(text="Статус: Ожидание загрузки изображения")
        self.lbl_latency.configure(text="Время инференса: -- мс")
        self.zoom_slider.set(1.0)
        self.zoom_factor = 1.0
        self.lbl_zoom.configure(text="Масштаб: 100%")
        self.update_stats_ui({}, 0.0)
        
    def destroy(self):
        super().destroy()

if __name__ == "__main__":
    app = RoadDamageApp()
    app.mainloop()
