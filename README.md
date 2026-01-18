# Coconut Vision Inspection & Sorting Bot

## Overview
This project implements a **vision-based coconut inspection and sorting system** using a **custom YOLOv8-Seg model** trained on a dataset created and annotated in **Roboflow**.

The system performs:
- **Coconut detection and segmentation**
- **Size classification using bounding box dimensions**
- **Crack detection using an OpenCV pipeline applied to the segmentation mask**
- **Serial control of servo-driven sorting hardware**

The model was additionally **quantized to INT8**, achieving approximately **89% mAP** while improving inference speed and reducing memory footprint for edge deployment.

---

## System Architecture
Camera 
→ YOLOv8-Seg (FP32 / INT8) 
→ Segmentation Mask Extraction 
→ OpenCV Crack Detection Pipeline 
→ Size Classification (Bounding Box Analysis) 
→ Serial Commands → Servo Motors & Conveyor Actuation

---

## Repository Structure
crack_det/ # OpenCV-based crack detection and control pipeline
data/ # Sample images and Roboflow dataset exports (not full dataset)
model/ # YOLOv8-Seg weights, configs, and quantization notes
results/ # Inference outputs, benchmarks, and evaluation results


---

## Hardware & Software

### Hardware
- Camera (USB / PiCamera / IP Camera) 
- Conveyor belt system 
- Nylon pin sorting platform 
- Servo motors 
- Microcontroller / motor controller (via serial interface) 

### Software
- Python 3.9+ 
- Ultralytics YOLOv8-Seg 
- OpenCV 
- NumPy 
- PySerial 
- TensorFlow Lite / ONNX (for INT8 model export, optional) 

---

## Dataset & Training
- Built a **custom dataset using Roboflow** from real-world conveyor images 
- Annotated coconuts for **segmentation and detection** 
- Exported in **YOLO-Seg format** 
- Trained a **YOLOv8-Seg model** for detection, segmentation, and size estimation 
- Performed **INT8 quantization** to optimize the model for edge deployment while maintaining ~89% mAP 

---

## Setup

### Install Dependencies
```bash
pip install ultralytics opencv-python numpy pyserial torch

