from ultralytics import YOLO

# Load trained YOLOv8-Seg model
model = YOLO("model/best.pt")

# Export INT8 quantized model (TFLite format)
model.export(
    format="tflite",
    imgsz=640,
    int8=True
)

print("INT8 quantized model exported!")
