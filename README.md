# 🧠 Brain Tumor Detection with YOLOv8 and Supervision

## 📌 Overview
This project implements a modular pipeline for brain tumor detection using [Ultralytics YOLOv8](https://docs.ultralytics.com) and [Supervision](https://github.com/roboflow/supervision). It includes training, prediction, label parsing, and metric evaluation (F1, Precision, Recall) on a custom dataset of medical images.

## 🧪 Features
- YOLOv8 training with custom `data.yaml`
- Automated prediction and result saving
- Label parsing from YOLO format to `xyxy` coordinates
- Evaluation using Supervision metrics: `F1Score`, `Precision`, `Recall`
- Cropping and saving detected regions (optional)

## 🚀 Training

from ultralytics import YOLO

model = YOLO("yolov8n")
model.train(
    data="D:\\My projects\\Brain Tumor\\data.yaml",
    epochs=50,
    imgsz=600,
    batch=20,
    patience=20
)


## 🔍 Inference
model = YOLO("D:\\My projects\\Brain Tumor\\runs\\detect\\train\\weights\\best.pt")
result = model.predict(
    source="D:\\My projects\\Brain Tumor\\test\\images",
    save=True
)

## 📊 Evaluation
from supervision.metrics import F1Score, Precision, Recall

f1_result = F1Score().update(preds, test_labels).compute()
precision_result = Precision().update(preds, test_labels).compute()
recall_result = Recall().update(preds, test_labels).compute()

print("F1@0.5:", f1_result.f1_50)
print("Precision@0.5:", precision_result.precision_at_50)
print("Recall@0.5:", recall_result.recall_at_50)


## 🧠 Label Parsing Logic
Labels are parsed from YOLO format and converted to xyxy using image dimensions (600x600). This ensures compatibility with Supervision’s metric evaluation.
## 📌 Requirements
- Python ≥ 3.8
- Ultralytics
- Supervision
- NumPy
- Pandas
## Install dependencies:
pip install ultralytics supervision opencv-python numpy pandas

## 📈 Metrics
Evaluation is performed at IoU threshold 0.5:
- F1 Score: f1_result.f1_50
- Precision: precision_result.precision_at_50
- Recall: recall_result.recall_at_50
## 🧩 Notes
- All paths are Windows-style and should be adjusted for other OSes.
- Ensure label files are in YOLO format: class x_center y_center width height
- Cropped outputs are saved in the Cropped folder (optional).

## 📫 Contact
Feel free to reach out via LinkedIn or GitHub for collaboration or freelance opportunities.
\https://www.linkedin.com/in/alireza-sobhani-385134245
  
```python
