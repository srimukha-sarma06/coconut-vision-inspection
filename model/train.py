from ultralytics import YOLO

# Load YOLOv8n-Seg pretrained model
model = YOLO("yolov8n-seg.pt")

# Train on your Roboflow-exported dataset
model.train(
    data="data.yaml",   # Path to your dataset YAML
    epochs=100,
    imgsz=640,
    batch=16,
    task="segment"
)

