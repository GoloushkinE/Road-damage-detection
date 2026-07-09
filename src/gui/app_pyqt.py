import sys
import os
import cv2
import numpy as np
from PIL import Image

try:
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QSlider, QPushButton, QFileDialog, QGroupBox,
        QFormLayout, QFrame, QStatusBar, QTableWidget, QTableWidgetItem,
        QHeaderView
    )
    from PyQt6.QtGui import QPixmap, QImage, QFont, QColor
    from PyQt6.QtCore import Qt, QSize
except ImportError:
    print("PyQt6 не найден. Пожалуйста, запустите в правильном виртуальном окружении.")
    sys.exit(1)

src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
project_root = os.path.dirname(src_dir)
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from inference import CrackDetector, CLASS_TRANSLATIONS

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

class RoadDamagePyQtApp(QMainWindow):
    def __init__(self):
        super().__init__()
        
        self.setWindowTitle("Анализатор дорожного полотна «Дефект-Сканер»")
        self.resize(1200, 750)
        self.setMinimumSize(1000, 650)
        
        self.active_model_name = "rtdetr"
        self.checkpoints_dir = os.path.join(project_root, "runs", "checkpoints")
        self.detector = CrackDetector(model_name=self.active_model_name, checkpoints_dir=self.checkpoints_dir)
        
        self.loaded_image_path = None
        self.current_processed_img = None
        
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QHBoxLayout(self.central_widget)
        self.main_layout.setContentsMargins(15, 15, 15, 15)
        self.main_layout.setSpacing(15)
        
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f4f6f9;
            }
            QGroupBox {
                font-size: 13px;
                font-weight: bold;
                color: #2c3e50;
                border: 1px solid #dcdfe6;
                border-radius: 6px;
                margin-top: 15px;
                padding-top: 25px;
                background-color: white;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 12px;
                padding: 0 6px;
                background-color: white;
            }
            QLabel {
                font-family: "Segoe UI";
                color: #2c3e50;
            }
            QPushButton {
                background-color: #2980b9;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px 16px;
                font-weight: bold;
                font-size: 12px;
                min-height: 20px;
            }
            QPushButton:hover {
                background-color: #3498db;
            }
            QPushButton:pressed {
                background-color: #1f618d;
            }
            QPushButton#btn_reset {
                background-color: #c0392b;
            }
            QPushButton#btn_reset:hover {
                background-color: #e74c3c;
            }
            QPushButton#btn_reset:pressed {
                background-color: #962d22;
            }
            QTableWidget {
                border: 1px solid #dcdfe6;
                gridline-color: #e4e7ed;
                background-color: white;
                color: #2c3e50;
                font-family: "Segoe UI";
                font-size: 11px;
            }
            QHeaderView::section {
                background-color: #f5f7fa;
                color: #2c3e50;
                font-weight: bold;
                border: 1px solid #dcdfe6;
                padding: 4px;
                font-size: 11px;
            }
        """)
        
        self.setup_ui()
        
    def setup_ui(self):
        self.viewer_frame = QFrame()
        self.viewer_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.viewer_frame.setStyleSheet("""
            background-color: #eaecef; 
            border: 1px solid #dcdfe6; 
            border-radius: 8px;
        """)
        
        viewer_layout = QVBoxLayout(self.viewer_frame)
        viewer_layout.setContentsMargins(10, 10, 10, 10)
        
        self.lbl_image = QLabel("Пожалуйста, загрузите дорожный снимок для автоматического анализа дефектов")
        self.lbl_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_image.setStyleSheet("color: #2c3e50; font-size: 14px; font-weight: bold; border: none; background: transparent;")
        self.lbl_image.setWordWrap(True)
        viewer_layout.addWidget(self.lbl_image)
        
        self.main_layout.addWidget(self.viewer_frame, 1)
        
        self.right_panel = QWidget()
        self.right_panel.setFixedWidth(380)
        right_layout = QVBoxLayout(self.right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(15)
        
        self.group_settings = QGroupBox("Параметры инспекции")
        settings_layout = QVBoxLayout(self.group_settings)
        settings_layout.setContentsMargins(15, 15, 15, 15)
        settings_layout.setSpacing(12)
        
        info_layout = QHBoxLayout()
        info_layout.addWidget(QLabel("Используемая модель:"))
        self.lbl_model_name = QLabel("RT-DETR-l")
        self.lbl_model_name.setStyleSheet("font-weight: bold; color: #27ae60;")
        info_layout.addWidget(self.lbl_model_name)
        settings_layout.addLayout(info_layout)
        
        self.lbl_conf = QLabel("Порог уверенности: 0.25")
        self.lbl_conf.setStyleSheet("font-weight: bold; color: #2c3e50; font-size: 12px;")
        settings_layout.addWidget(self.lbl_conf)
        
        self.slider_conf = QSlider(Qt.Orientation.Horizontal)
        self.slider_conf.setRange(10, 100)
        self.slider_conf.setValue(25)
        self.slider_conf.setTickInterval(10)
        self.slider_conf.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider_conf.valueChanged.connect(self.on_slider_change)
        settings_layout.addWidget(self.slider_conf)
        
        file_row_layout = QHBoxLayout()
        file_row_layout.setSpacing(10)
        
        self.lbl_filename = QLabel("Файл не выбран")
        self.lbl_filename.setStyleSheet("color: #7f8c8d; font-style: italic; font-size: 11px;")
        self.lbl_filename.setWordWrap(False)
        file_row_layout.addWidget(self.lbl_filename, 1)
        
        self.btn_load = QPushButton("Загрузить фото")
        self.btn_load.clicked.connect(self.load_image)
        file_row_layout.addWidget(self.btn_load)
        
        settings_layout.addLayout(file_row_layout)
        
        right_layout.addWidget(self.group_settings)
        
        self.group_stats = QGroupBox("Сводная ведомость")
        stats_layout = QVBoxLayout(self.group_stats)
        stats_layout.setContentsMargins(15, 15, 15, 15)
        stats_layout.setSpacing(10)
        
        self.table = QTableWidget()
        self.table.setColumnCount(3)
        self.table.setRowCount(len(CLASS_TRANSLATIONS))
        self.table.setHorizontalHeaderLabels(["Тип дефекта", "Маркер", "Кол-во"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        
        self.row_mapping = {}
        for row_idx, ru_name in enumerate(CLASS_TRANSLATIONS.values()):
            eng_name = RU_TO_ENG_CLASS[ru_name]
            hex_color = CLASS_HEX_COLORS[eng_name]
            
            name_item = QTableWidgetItem(ru_name)
            name_item.setForeground(QColor("#2c3e50"))
            name_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            
            marker_item = QTableWidgetItem("■")
            marker_item.setForeground(QColor(hex_color))
            marker_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            marker_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            font = marker_item.font()
            font.setPointSize(12)
            font.setBold(True)
            marker_item.setFont(font)
            
            count_item = QTableWidgetItem("0")
            count_item.setForeground(QColor("#7f8c8d"))
            count_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            count_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            
            self.table.setItem(row_idx, 0, name_item)
            self.table.setItem(row_idx, 1, marker_item)
            self.table.setItem(row_idx, 2, count_item)
            
            self.row_mapping[ru_name] = row_idx
            
        stats_layout.addWidget(self.table)
        
        self.lbl_latency = QLabel("Время обработки: -- мс")
        self.lbl_latency.setStyleSheet("font-weight: bold; color: #7f8c8d; font-size: 11px;")
        stats_layout.addWidget(self.lbl_latency)
        
        self.total_frame = QFrame()
        self.total_frame.setStyleSheet("background-color: #f8f9fa; border: 1px solid #dee2e6; border-radius: 4px; padding: 4px;")
        total_frame_layout = QHBoxLayout(self.total_frame)
        total_frame_layout.setContentsMargins(12, 6, 12, 6)
        
        self.lbl_total = QLabel("Всего найдено дефектов: 0")
        self.lbl_total.setStyleSheet("font-weight: bold; color: #27ae60; font-size: 13px; border: none; background: transparent;")
        total_frame_layout.addWidget(self.lbl_total)
        
        stats_layout.addWidget(self.total_frame)
        right_layout.addWidget(self.group_stats)
        
        self.btn_reset = QPushButton("Сбросить результаты")
        self.btn_reset.setObjectName("btn_reset")
        self.btn_reset.clicked.connect(self.reset_all)
        right_layout.addWidget(self.btn_reset)
        
        self.main_layout.addWidget(self.right_panel)
        
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.setStyleSheet("background-color: #f5f7fa; color: #2c3e50;")
        self.status_bar.showMessage("Система запущена. Ожидание загрузки снимка дороги.")
        
    def on_slider_change(self, val):
        conf = val / 100.0
        self.lbl_conf.setText(f"Порог уверенности: {conf:.2f}")
        if self.loaded_image_path:
            self.process_image()
            
    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, 
            "Выберите снимок дороги", 
            "", 
            "Изображения (*.jpg *.jpeg *.png *.bmp *.webp)"
        )
        if not file_path:
            return
            
        self.loaded_image_path = file_path
        self.lbl_filename.setText(os.path.basename(file_path))
        self.status_bar.showMessage(f"Файл загружен: {os.path.basename(file_path)}")
        self.process_image()
        
    def process_image(self):
        if not self.loaded_image_path:
            return
            
        conf = self.slider_conf.value() / 100.0
        try:
            annotated_img, stats, latency = self.detector.run_inference(self.loaded_image_path, conf)
            self.current_processed_img = annotated_img
            
            self.update_image_display()
            self.update_stats_ui(stats, latency)
        except Exception as e:
            self.status_bar.showMessage(f"Ошибка инференса: {str(e)}")
            
    def update_image_display(self):
        if self.current_processed_img is None:
            return
            
        frame_rgb = cv2.cvtColor(self.current_processed_img, cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb.shape
        bytes_per_line = ch * w
        
        q_img = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        
        lbl_w = max(50, self.lbl_image.width() - 8)
        lbl_h = max(50, self.lbl_image.height() - 8)
        
        scaled_pixmap = pixmap.scaled(
            lbl_w, 
            lbl_h, 
            Qt.AspectRatioMode.KeepAspectRatio, 
            Qt.TransformationMode.SmoothTransformation
        )
        
        self.lbl_image.setPixmap(scaled_pixmap)
        
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.current_processed_img is not None:
            self.update_image_display()
            
    def update_stats_ui(self, stats, latency):
        self.lbl_latency.setText(f"Время обработки: {latency:.1f} мс")
        self.status_bar.showMessage(f"Анализ завершен. Время инференса: {latency:.1f} мс")
        
        total = 0
        for ru_name, row_idx in self.row_mapping.items():
            count = stats.get(ru_name, 0)
            total += count
            
            name_item = self.table.item(row_idx, 0)
            marker_item = self.table.item(row_idx, 1)
            count_item = self.table.item(row_idx, 2)
            
            count_item.setText(str(count))
            
            if count > 0:
                bg_color = QColor("#eef7ff")
                name_item.setBackground(bg_color)
                marker_item.setBackground(bg_color)
                count_item.setBackground(bg_color)
                
                name_item.setForeground(QColor("#1a5276"))
                count_item.setForeground(QColor("#a93226"))
                
                font = name_item.font()
                font.setBold(True)
                name_item.setFont(font)
                count_item.setFont(font)
            else:
                bg_color = QColor("#ffffff")
                name_item.setBackground(bg_color)
                marker_item.setBackground(bg_color)
                count_item.setBackground(bg_color)
                
                name_item.setForeground(QColor("#2c3e50"))
                count_item.setForeground(QColor("#7f8c8d"))
                
                font = name_item.font()
                font.setBold(False)
                name_item.setFont(font)
                count_item.setFont(font)
                
        self.lbl_total.setText(f"Всего найдено дефектов: {total}")
        if total > 0:
            self.lbl_total.setStyleSheet("font-weight: bold; color: #c0392b; font-size: 13px; border: none; background: transparent;")
            self.total_frame.setStyleSheet("background-color: #fdf2e9; border: 1px solid #f5dab1; border-radius: 4px; padding: 4px;")
        else:
            self.lbl_total.setStyleSheet("font-weight: bold; color: #27ae60; font-size: 13px; border: none; background: transparent;")
            self.total_frame.setStyleSheet("background-color: #f8f9fa; border: 1px solid #dee2e6; border-radius: 4px; padding: 4px;")
            
    def reset_all(self):
        self.loaded_image_path = None
        self.current_processed_img = None
        
        self.lbl_image.clear()
        self.lbl_image.setText("Пожалуйста, загрузите дорожный снимок для автоматического анализа дефектов")
        
        self.slider_conf.setValue(25)
        self.lbl_conf.setText("Порог уверенности: 0.25")
        
        self.lbl_filename.setText("Файл не выбран")
        
        self.lbl_latency.setText("Время обработки: -- мс")
        self.update_stats_ui({}, 0.0)
        self.status_bar.showMessage("Система запущена. Ожидание загрузки снимка дороги.")

def main():
    app = QApplication(sys.argv)
    window = RoadDamagePyQtApp()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
