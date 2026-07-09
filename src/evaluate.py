import os
import json
import time
import torch
import numpy as np
from torch.utils.data import DataLoader
from ultralytics import YOLO, RTDETR
import torchvision.models.detection as torchvision_det
from torchmetrics.detection.mean_ap import MeanAveragePrecision

import sys
src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from train import YoloDataset, collate_fn, get_faster_rcnn, get_fcos, get_retinanet

PROJECT_ROOT = "../"
DATA_YAML = os.path.join(PROJECT_ROOT, "data", "data.yaml")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")
CHECKPOINTS_DIR = os.path.join(RUNS_DIR, "checkpoints")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def calculate_precision_recall(preds, targets, iou_threshold=0.5):
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    for p, t in zip(preds, targets):
        p_boxes = p["boxes"].numpy()
        p_scores = p["scores"].numpy()
        p_labels = p["labels"].numpy()
        
        t_boxes = t["boxes"].numpy()
        t_labels = t["labels"].numpy()
        
        high_conf_idx = p_scores >= 0.25
        p_boxes = p_boxes[high_conf_idx]
        p_labels = p_labels[high_conf_idx]
        
        if len(t_boxes) == 0:
            total_fp += len(p_boxes)
            continue
            
        if len(p_boxes) == 0:
            total_fn += len(t_boxes)
            continue
            
        matched_gt = set()
        tp = 0
        fp = 0
        
        for p_box, p_lbl in zip(p_boxes, p_labels):
            best_iou = -1
            best_gt_idx = -1
            
            for g_idx, (t_box, t_lbl) in enumerate(zip(t_boxes, t_labels)):
                if g_idx in matched_gt or p_lbl != t_lbl:
                    continue
                    
                xi1 = max(p_box[0], t_box[0])
                yi1 = max(p_box[1], t_box[1])
                xi2 = min(p_box[2], t_box[2])
                yi2 = min(p_box[3], t_box[3])
                
                inter_area = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
                box1_area = (p_box[2] - p_box[0]) * (p_box[3] - p_box[1])
                box2_area = (t_box[2] - t_box[0]) * (t_box[3] - t_box[1])
                union_area = box1_area + box2_area - inter_area
                
                iou = inter_area / union_area if union_area > 0 else 0.0
                
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = g_idx
                    
            if best_iou >= iou_threshold:
                tp += 1
                matched_gt.add(best_gt_idx)
            else:
                fp += 1
                
        fn = len(t_boxes) - len(matched_gt)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    return precision, recall

def evaluate_torchvision_model(model_name, model_fn, target_size=(640, 640)):
    best_pth_path = os.path.join(CHECKPOINTS_DIR, model_name, "weights", "best.pth")
    if not os.path.exists(best_pth_path):
        print(f"Ошибка: Веса для {model_name} в {best_pth_path} не найдены.")
        return None
        
    file_size_mb = os.path.getsize(best_pth_path) / (1024 * 1024)
    
    model = model_fn()
    model.load_state_dict(torch.load(best_pth_path, map_location=device))
    model.to(device)
    model.eval()
    
    num_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    
    test_dataset = YoloDataset(DATA_DIR, split="test", target_size=target_size)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=0, collate_fn=collate_fn)
    
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    
    all_preds = []
    all_targets = []
    
    total_time_ms = 0.0
    total_images = 0
    
    print(f"Запуск оценки {model_name} на тестовом сплите...")
    with torch.no_grad():
        for images, targets in test_loader:
            images_device = list(img.to(device) for img in images)
            
            start = time.time()
            preds = model(images_device)
            latency = (time.time() - start) * 1000
            
            total_time_ms += latency
            total_images += len(images)
            
            cpu_preds = []
            for p in preds:
                cpu_preds.append({
                    'boxes': p['boxes'].cpu(),
                    'scores': p['scores'].cpu(),
                    'labels': p['labels'].cpu()
                })
            cpu_targets = []
            for t in targets:
                cpu_targets.append({
                    'boxes': t['boxes'].cpu(),
                    'labels': t['labels'].cpu()
                })
                
            metric.update(cpu_preds, cpu_targets)
            all_preds.extend(cpu_preds)
            all_targets.extend(cpu_targets)
            
    res = metric.compute()
    map50 = float(res["map_50"])
    map95 = float(res["map"])
    
    precision, recall = calculate_precision_recall(all_preds, all_targets)
    
    avg_latency_ms = total_time_ms / total_images if total_images > 0 else 0.0
    fps = 1000.0 / avg_latency_ms if avg_latency_ms > 0 else 0.0
    
    return {
        "mAP50": map50,
        "mAP50_95": map95,
        "precision": precision,
        "recall": recall,
        "total_latency_ms": avg_latency_ms,
        "FPS": fps,
        "parameters_count_million": num_params_m,
        "file_size_mb": file_size_mb
    }

def evaluate_ultralytics_model(model_name, model_type="yolo"):
    best_pt_path = os.path.join(CHECKPOINTS_DIR, model_name, "weights", "best.pt")
    if not os.path.exists(best_pt_path):
        print(f"Ошибка: Веса для {model_name} в {best_pt_path} не найдены.")
        return None
        
    file_size_mb = os.path.getsize(best_pt_path) / (1024 * 1024)
    
    if model_type == "yolo":
        model = YOLO(best_pt_path)
    else:
        model = RTDETR(best_pt_path)
        
    num_params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    
    print(f"Запуск оценки {model_name} на тестовом сплите...")
    val_results = model.val(
        data=DATA_YAML,
        split="test",
        device=0,
        plots=False
    )
    
    map50 = float(val_results.results_dict["metrics/mAP50(B)"])
    map95 = float(val_results.results_dict["metrics/mAP50-95(B)"])
    precision = float(val_results.results_dict["metrics/precision(B)"])
    recall = float(val_results.results_dict["metrics/recall(B)"])
    
    preprocess_ms = float(val_results.speed["preprocess"])
    inference_ms = float(val_results.speed["inference"])
    postprocess_ms = float(val_results.speed["postprocess"])
    total_latency_ms = preprocess_ms + inference_ms + postprocess_ms
    fps = 1000.0 / total_latency_ms if total_latency_ms > 0 else 0.0
    
    return {
        "mAP50": map50,
        "mAP50_95": map95,
        "precision": precision,
        "recall": recall,
        "total_latency_ms": total_latency_ms,
        "FPS": fps,
        "parameters_count_million": num_params_m,
        "file_size_mb": file_size_mb
    }

def main():
    print("\nЗАПУСК ОЦЕНКИ ВСЕХ АРХИТЕКТУР")
    results = {}
    
    res = evaluate_ultralytics_model("yolov8n", "yolo")
    if res: results["yolov8n"] = res
    
    res = evaluate_ultralytics_model("rtdetr", "rtdetr")
    if res: results["rtdetr"] = res
    
    res = evaluate_torchvision_model("faster_rcnn", get_faster_rcnn, target_size=(640, 640))
    if res: results["faster_rcnn"] = res
    
    res = evaluate_torchvision_model("fcos", get_fcos, target_size=(640, 640))
    if res: results["fcos"] = res
    
    res = evaluate_torchvision_model("retinanet", get_retinanet, target_size=(640, 640))
    if res: results["retinanet"] = res
    
    output_path = os.path.join(RUNS_DIR, "evaluation_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
        
    print(f"\nОценка всех моделей завершена. Сводные результаты сохранены в {output_path}")

if __name__ == "__main__":
    main()
