import os
import time
import cv2
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO, RTDETR

import sys
src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from train import get_faster_rcnn, get_fcos, get_retinanet

CLASS_TRANSLATIONS = {
    "alligator cracking": "Аллигаторная сетка трещин",
    "edge cracking": "Краевые трещины",
    "longitudinal cracking": "Продольные трещины",
    "manhole": "Люк",
    "patching": "Заплатка",
    "pothole": "Выбоина / Яма",
    "rutting": "Колея",
    "transverse cracking": "Поперечные трещины"
}

CLASS_COLORS = {
    "alligator cracking": (0, 0, 255),
    "edge cracking": (255, 128, 0),
    "longitudinal cracking": (255, 0, 255),
    "manhole": (128, 128, 128),
    "patching": (0, 255, 0),
    "pothole": (0, 255, 255),
    "rutting": (128, 0, 255),
    "transverse cracking": (255, 0, 0)
}

INDEX_TO_CLASS = [
    "alligator cracking",
    "edge cracking",
    "longitudinal cracking",
    "manhole",
    "patching",
    "pothole",
    "rutting",
    "transverse cracking"
]

class CrackDetector:
    def __init__(self, model_name="yolov8n", checkpoints_dir="../runs/checkpoints"):
        self.model_name = model_name
        self.checkpoints_dir = checkpoints_dir
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.load_model()
        
    def load_model(self):
        print(f"Загрузка весов для модели: {self.model_name}...")
        
        if self.model_name == "yolov8n":
            best_pt_path = os.path.join(self.checkpoints_dir, self.model_name, "weights", "best.pt")
            if not os.path.exists(best_pt_path):
                print(f"Веса не найдены в {best_pt_path}. Используем дефолтные {self.model_name}.pt")
                best_pt_path = "yolov8n.pt"
            self.model = YOLO(best_pt_path)
            
        elif self.model_name == "rtdetr":
            best_pt_path = os.path.join(self.checkpoints_dir, self.model_name, "weights", "best.pt")
            if not os.path.exists(best_pt_path):
                print(f"Веса не найдены в {best_pt_path}. Используем дефолтные rtdetr-l.pt")
                best_pt_path = "rtdetr-l.pt"
            self.model = RTDETR(best_pt_path)
            
        elif self.model_name in ["faster_rcnn", "fcos", "retinanet"]:
            best_pth_path = os.path.join(self.checkpoints_dir, self.model_name, "weights", "best.pth")
            
            if self.model_name == "faster_rcnn":
                self.model = get_faster_rcnn()
            elif self.model_name == "fcos":
                self.model = get_fcos()
            elif self.model_name == "retinanet":
                self.model = get_retinanet()
                
            if os.path.exists(best_pth_path):
                self.model.load_state_dict(torch.load(best_pth_path, map_location=self.device))
                print(f"Веса загружены из {best_pth_path}")
            else:
                print(f"Предупреждение: Чекпоинт {best_pth_path} не найден! Модель будет запущена со случайными весами.")
                
            self.model.to(self.device)
            self.model.eval()

    def set_model(self, model_name):
        if self.model_name != model_name:
            self.model_name = model_name
            self.load_model()
            
    def run_inference(self, image_input, conf_threshold=0.25):
        """
        Runs inference on an image.
        Args:
            image_input: path to image (str) or a cv2 image (numpy array)
            conf_threshold: confidence threshold (float)
        Returns:
            annotated_image: cv2 image with bounding boxes
            stats: dict of defect types and their counts
            latency_ms: time taken for prediction
        """
        if isinstance(image_input, str):
            import numpy as np
            image = cv2.imdecode(np.fromfile(image_input, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Не удалось загрузить изображение: {image_input}")
        else:
            image = image_input.copy()
            
        h_orig, w_orig = image.shape[:2]
        stats = {}
        annotated_image = image.copy()
        start_time = time.time()
        
        if self.model_name in ["yolov8n", "rtdetr"]:
            results = self.model.predict(
                source=image,
                conf=conf_threshold,
                device=self.device,
                verbose=False
            )[0]
            
            latency_ms = (time.time() - start_time) * 1000
            
            boxes = results.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                cls_name = results.names[cls_id]
                
                ru_cls_name = CLASS_TRANSLATIONS.get(cls_name, cls_name)
                stats[ru_cls_name] = stats.get(ru_cls_name, 0) + 1
                
                color = CLASS_COLORS.get(cls_name, (0, 255, 0))
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
                
                label = f"{cls_name} {conf:.2f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                thickness = 1
                (w, h), _ = cv2.getTextSize(label, font, font_scale, thickness)
                cv2.rectangle(annotated_image, (x1, y1 - h - 5), (x1 + w, y1), color, -1)
                cv2.putText(annotated_image, label, (x1, y1 - 4), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
                
        else:
            target_size = (640, 640)
            
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, target_size)
            img_tensor = torch.as_tensor(img_resized, dtype=torch.float32).permute(2, 0, 1) / 255.0
            img_tensor = img_tensor.unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                preds = self.model(img_tensor)[0]
                
            latency_ms = (time.time() - start_time) * 1000
            
            pred_boxes = preds["boxes"].cpu().numpy()
            pred_scores = preds["scores"].cpu().numpy()
            pred_labels = preds["labels"].cpu().numpy()
            
            keep_idx = pred_scores >= conf_threshold
            pred_boxes = pred_boxes[keep_idx]
            pred_scores = pred_scores[keep_idx]
            pred_labels = pred_labels[keep_idx]
            
            scale_x = w_orig / target_size[0]
            scale_y = h_orig / target_size[1]
            
            for box, score, label_id in zip(pred_boxes, pred_scores, pred_labels):
                xmin, ymin, xmax, ymax = box
                xmin = int(xmin * scale_x)
                xmax = int(xmax * scale_x)
                ymin = int(ymin * scale_y)
                ymax = int(ymax * scale_y)
                
                cls_idx = int(label_id - 1)
                if 0 <= cls_idx < len(INDEX_TO_CLASS):
                    cls_name = INDEX_TO_CLASS[cls_idx]
                else:
                    cls_name = f"unknown_{label_id}"
                    
                ru_cls_name = CLASS_TRANSLATIONS.get(cls_name, cls_name)
                stats[ru_cls_name] = stats.get(ru_cls_name, 0) + 1
                
                color = CLASS_COLORS.get(cls_name, (0, 255, 0))
                cv2.rectangle(annotated_image, (xmin, ymin), (xmax, ymax), color, 2)
                
                label = f"{cls_name} {score:.2f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                thickness = 1
                (w, h), _ = cv2.getTextSize(label, font, font_scale, thickness)
                cv2.rectangle(annotated_image, (xmin, ymin - h - 5), (xmin + w, ymin), color, -1)
                cv2.putText(annotated_image, label, (xmin, ymin - 4), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
                
        return annotated_image, stats, latency_ms
