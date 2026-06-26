# Multi-Platform Object Detection & Tracking System

This repository contains 4 distinct versions of a real-time object detection and tracking system using YOLOv8, Deep SORT, and TensorFlow.js.

## 🌟 Available Versions

### 📂 Version 1: Python Desktop App (`detect.py`)
- **Engine**: YOLOv8m (Medium) + Deep SORT
- **Usage**: **HIGH ACCURACY**. Best for detecting small objects like phones or remote items.
- **Run**: `python detect.py`

### 🌐 Version 2: Browser Web App (`index.html`)
- **Engine**: TensorFlow.js + MobileNetV2
- **Usage**: **MOBILE SPEED**. Faster and easier to run, but less accurate for small objects.
- **Run**: Open `index.html` in your browser.

### 🐍 Version 3: Flask Web App (`app.py`)
- **Engine**: Flask + YOLOv8 MJPEG Stream
- **Usage**: Streams detection from a server to multiple clients.
- **Run**: `python app.py` then visit `http://localhost:5000`

### 📓 Version 4: Google Colab Notebook (`ObjectDetection.ipynb`)
- **Engine**: Ultralytics YOLOv8 (GPU accelerated)
- **Usage**: Batch processing for images and videos with free cloud GPU.
- **Run**: Upload to Google Colab and run all cells.

---

## 🛠️ Installation (Python Versions)

```bash
pip install ultralytics deep-sort-realtime opencv-python flask
```

## 🎨 Design Styling
All versions share a common premium design language:
- **L-Shaped Corner Accents**: Professional aesthetic for bounding boxes.
- **Semi-transparent Fills**: 8% opacity color fill for better visibility.
- **Dynamic Coloring**: Unique, consistent colors for all 80 COCO classes.
- **Real-time Stats**: FPS and ID tracking displayed prominently.

## ⌨️ Controls
- **'q'**: Quit detection (Python versions)
- **Browser**: Stop by closing the tab or reloading.
