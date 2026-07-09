import os
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import cv2
from PIL import Image
from ultralytics import YOLO, RTDETR
import torchvision.models.detection as torchvision_det
from torchvision.models import ResNet50_Weights

PROJECT_ROOT = "../"
DATA_YAML = os.path.join(PROJECT_ROOT, "data", "data.yaml")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")
CHECKPOINTS_DIR = os.path.join(RUNS_DIR, "checkpoints")

os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Используем устройство: {device}")

class YoloDataset(Dataset):
    def __init__(self, data_dir, split="train", target_size=(640, 640)):
        self.img_dir = os.path.join(data_dir, split, "images")
        self.label_dir = os.path.join(data_dir, split, "labels")
        self.target_size = target_size
        
        if not os.path.exists(self.img_dir):
            raise FileNotFoundError(f"Директория изображений {self.img_dir} не найдена")
            
        self.image_files = [f for f in os.listdir(self.img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
        print(f"Найдено {len(self.image_files)} изображений в сплите {split}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h_orig, w_orig = img.shape[:2]
        
        img_resized = cv2.resize(img, self.target_size)
        img_tensor = torch.as_tensor(img_resized, dtype=torch.float32).permute(2, 0, 1) / 255.0
        
        base_name = os.path.splitext(img_name)[0]
        label_path = os.path.join(self.label_dir, base_name + ".txt")
        
        boxes = []
        labels = []
        
        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    class_id = int(parts[0])
                    x_c, y_c, w, h = map(float, parts[1:5])
                    
                    xmin = (x_c - w / 2) * w_orig
                    ymin = (y_c - h / 2) * h_orig
                    xmax = (x_c + w / 2) * w_orig
                    ymax = (y_c + h / 2) * h_orig
                    
                    scale_x = self.target_size[0] / w_orig
                    scale_y = self.target_size[1] / h_orig
                    xmin *= scale_x
                    xmax *= scale_x
                    ymin *= scale_y
                    ymax *= scale_y
                    
                    xmin = max(0.0, min(xmin, self.target_size[0] - 1))
                    xmax = max(0.0, min(xmax, self.target_size[0]))
                    ymin = max(0.0, min(ymin, self.target_size[1] - 1))
                    ymax = max(0.0, min(ymax, self.target_size[1]))
                    
                    if (xmax > xmin + 1.0) and (ymax > ymin + 1.0):
                        boxes.append([xmin, ymin, xmax, ymax])
                        labels.append(class_id + 1)
                        
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            
        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = torch.tensor([idx])
        target["area"] = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]) if len(boxes) > 0 else torch.zeros((0,), dtype=torch.float32)
        target["iscrowd"] = torch.zeros((len(boxes),), dtype=torch.int64)
        
        return img_tensor, target

def collate_fn(batch):
    return tuple(zip(*batch))


def get_faster_rcnn():
    weights = torchvision_det.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = torchvision_det.fasterrcnn_resnet50_fpn(weights=weights)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision_det.faster_rcnn.FastRCNNPredictor(in_features, 9)
    return model

def get_fcos():
    weights = torchvision_det.FCOS_ResNet50_FPN_Weights.DEFAULT
    model = torchvision_det.fcos_resnet50_fpn(weights=weights)
    
    in_channels = model.head.classification_head.cls_logits.in_channels
    
    model.head.classification_head.cls_logits = nn.Conv2d(in_channels, 9, kernel_size=3, stride=1, padding=1)
    
    model.head.classification_head.num_classes = 9
    
    nn.init.normal_(model.head.classification_head.cls_logits.weight, std=0.01)
    
    import math
    prior = 0.01
    bias_value = -math.log((1 - prior) / prior)
    nn.init.constant_(model.head.classification_head.cls_logits.bias, bias_value)
    
    return model

def get_retinanet():
    model = torchvision_det.retinanet_resnet50_fpn(weights_backbone=ResNet50_Weights.DEFAULT, num_classes=9)
    return model


def train_torchvision_model(model_name, model, train_loader, val_loader, num_epochs=15, patience=3):
    model_dir = os.path.join(CHECKPOINTS_DIR, model_name)
    best_model_path = os.path.join(model_dir, "weights", "best.pth")
    if os.path.exists(best_model_path):
        print(f"{model_name} уже обучена (best.pth найден). Пропускаем обучение.")
        return
        
    print(f"\n==================== НАЧАЛО ОБУЧЕНИЯ МОДЕЛИ: {model_name} ====================")
    model.to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)
    
    best_val_loss = float("inf")
    epochs_no_improve = 0
    best_epoch = -1
    os.makedirs(os.path.join(model_dir, "weights"), exist_ok=True)
    
    history = {
        "train_loss": [],
        "val_loss": [],
        "training_time_seconds": 0,
        "best_epoch": -1
    }
    
    start_time = time.time()
    
    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_train_loss = 0.0
        
        for images, targets in train_loader:
            images = list(img.to(device) for img in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            
            epoch_train_loss += losses.item()
            
        epoch_train_loss /= len(train_loader)
        
        model.train()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images = list(img.to(device) for img in images)
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                epoch_val_loss += losses.item()
                
        epoch_val_loss /= len(val_loader)
        lr_scheduler.step()
        
        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        
        print(f"Эпоха {epoch:02d}/{num_epochs:02d} | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}")
        
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            epochs_no_improve = 0
            best_epoch = epoch
            torch.save(model.state_dict(), best_model_path)
            
            metadata = {
                "model_name": model_name,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "training_time_seconds": time.time() - start_time
            }
            with open(os.path.join(CHECKPOINTS_DIR, f"{model_name}_meta.json"), "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=4)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Ранняя остановка сработала на эпохе {epoch} (Val Loss не улучшался {patience} эпох)")
                break
                
    elapsed_time = time.time() - start_time
    history["training_time_seconds"] = elapsed_time
    history["best_epoch"] = best_epoch
    
    with open(os.path.join(RUNS_DIR, f"{model_name}_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)
        
    print(f"Обучение {model_name} завершено за {elapsed_time:.1f} сек. Лучший лосс: {best_val_loss:.4f}")


def train_yolov8():
    best_pt_path = os.path.join(CHECKPOINTS_DIR, "yolov8n", "weights", "best.pt")
    if os.path.exists(best_pt_path):
        print("yolov8n уже обучена (best.pt найден). Пропускаем обучение.")
        return
        
    print(f"\n==================== НАЧАЛО ОБУЧЕНИЯ МОДЕЛИ: yolov8n ====================")
    start_time = time.time()
    
    model = YOLO("yolov8n.pt")
    model.train(
        data=DATA_YAML,
        epochs=15,
        patience=3,
        imgsz=640,
        batch=16,
        device=0,
        project=CHECKPOINTS_DIR,
        name="yolov8n",
        exist_ok=True,
        seed=42
    )
    
    elapsed = time.time() - start_time
    save_ultralytics_history("yolov8n", elapsed)

def train_rtdetr():
    best_pt_path = os.path.join(CHECKPOINTS_DIR, "rtdetr", "weights", "best.pt")
    if os.path.exists(best_pt_path):
        print("rtdetr уже обучена (best.pt найден). Пропускаем обучение.")
        return
        
    print(f"\n==================== НАЧАЛО ОБУЧЕНИЯ МОДЕЛИ: rtdetr ====================")
    start_time = time.time()
    
    model = RTDETR("rtdetr-l.pt")
    model.train(
        data=DATA_YAML,
        epochs=15,
        patience=3,
        imgsz=640,
        batch=8,
        device=0,
        project=CHECKPOINTS_DIR,
        name="rtdetr",
        exist_ok=True,
        seed=42
    )
    
    elapsed = time.time() - start_time
    save_ultralytics_history("rtdetr", elapsed)

def save_ultralytics_history(model_name, elapsed_time):
    results_csv = os.path.join(CHECKPOINTS_DIR, model_name, "results.csv")
    history = {
        "train_loss": [],
        "val_loss": [],
        "metrics_mAP50": [],
        "metrics_mAP50_95": [],
        "training_time_seconds": elapsed_time
    }
    
    if os.path.exists(results_csv):
        try:
            df = pd.read_csv(results_csv)
            df.columns = [c.strip() for c in df.columns]
            
            box_loss_cols = [c for c in df.columns if "train/box_loss" in c or "train/loss" in c]
            val_loss_cols = [c for c in df.columns if "val/box_loss" in c or "val/loss" in c]
            map50_cols = [c for c in df.columns if "mAP50(B)" in c or "mAP50" in c]
            
            if box_loss_cols:
                history["train_loss"] = df[box_loss_cols[0]].tolist()
            if val_loss_cols:
                history["val_loss"] = df[val_loss_cols[0]].tolist()
            if map50_cols:
                history["metrics_mAP50"] = df[map50_cols[0]].tolist()
                
            best_epoch_idx = df[map50_cols[0]].idxmax() if map50_cols else -1
            best_epoch = int(best_epoch_idx + 1) if best_epoch_idx != -1 else len(df)
            best_mAP50 = float(df[map50_cols[0]].iloc[best_epoch_idx]) if map50_cols and best_epoch_idx != -1 else 0.0
            
            metadata = {
                "model_name": model_name,
                "best_epoch": best_epoch,
                "best_val_mAP50": best_mAP50,
                "training_time_seconds": elapsed_time
            }
            
            with open(os.path.join(CHECKPOINTS_DIR, f"{model_name}_meta.json"), "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=4)
        except Exception as e:
            print(f"Ошибка парсинга csv для {model_name}: {e}")
            
    with open(os.path.join(RUNS_DIR, f"{model_name}_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)


def main():
    try:
        train_yolov8()
    except Exception as e:
        print(f"Ошибка при обучении yolov8n: {e}")
        
    try:
        train_rtdetr()
    except Exception as e:
        print(f"Ошибка при обучении rtdetr: {e}")
        
    print("\nПодготовка PyTorch Dataloaders для Torchvision моделей...")
    
    train_dataset = YoloDataset(DATA_DIR, split="train", target_size=(640, 640))
    val_dataset = YoloDataset(DATA_DIR, split="valid", target_size=(640, 640))
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0, collate_fn=collate_fn)
    
    try:
        model = get_faster_rcnn()
        train_torchvision_model("faster_rcnn", model, train_loader, val_loader, num_epochs=15, patience=3)
    except Exception as e:
        print(f"Ошибка при обучении Faster R-CNN: {e}")
        
    try:
        model = get_fcos()
        train_torchvision_model("fcos", model, train_loader, val_loader, num_epochs=15, patience=3)
    except Exception as e:
        print(f"Ошибка при обучении FCOS: {e}")
        
    try:
        model = get_retinanet()
        train_torchvision_model("retinanet", model, train_loader, val_loader, num_epochs=15, patience=3)
    except Exception as e:
        print(f"Ошибка при обучении RetinaNet: {e}")
        
    print("\nОбучение всех 5 архитектур успешно завершено!")

if __name__ == "__main__":
    main()
