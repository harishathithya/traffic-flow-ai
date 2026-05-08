# Traffic Flow AI Detection System

A real-time vehicle detection system using YOLO and OpenCV for traffic analysis.

## Features
- Real-time vehicle detection using YOLOv8
- Live bounding box visualization
- Per-frame vehicle count display
- Supports both drone and street-level videos

## Requirements
- Python 3.8+
- opencv-python
- ultralytics
- numpy

## Installation
1. Clone this repository
2. Install dependencies:
```bash
pip install opencv-python ultralytics numpy

USAGE
'''bash
python traffic_ai.py
press "q" to exit the application

How It Works
Loads YOLOv8 nano model
Processes video frame by frame
Detects vehicles with confidence threshold > 0.3
Draws green bounding boxes around detected vehicles
Displays detection count per frame in real-time

Project Structure
traffic-flow-ai/
├── traffic_ai.py
├── traffic.mp4
├── README.md
└── yolov8n.pt

Technologies Used
YOLOv8 (Object Detection)
OpenCV (Video Processing)
Python 3
NumPy (Numerical Computing)

Results
Processes video in real-time
Detects multiple vehicle types (cars, trucks, buses, motorcycles)
Shows per-frame detection statistics
Accurate bounding box visualization

Author
Harish Athithya R|Grade11|2026

License
MIT