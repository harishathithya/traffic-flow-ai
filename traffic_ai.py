import cv2
import numpy as np
from ultralytics import YOLO

# Load the pre-trained YOLO model
model = YOLO('yolov8n.pt')

# Open the video file
video_path = r'C:\Users\admin\Desktop\traffic flow\traffic.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Error: Could not open video file!")
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

confidence_threshold = 0.3
frame_count = 0

print("🚗 Traffic Flow AI Starting...")
print(f"Video Resolution: {frame_width}x{frame_height}")
print(f"FPS: {fps}")
print("=" * 50)

while True:
    ret, frame = cap.read()
    
    if not ret:
        break
    
    frame_count += 1
    frame_resized = cv2.resize(frame, (640, 480))
    
    results = model(frame_resized, verbose=False)
    detections = results[0]
    vehicles_in_frame = 0
    
    for detection in detections.boxes.data:
        x1, y1, x2, y2, conf, cls = detection
        
        if conf < confidence_threshold:
            continue
        
        class_id = int(cls)
        class_name = model.names[class_id]
        
        vehicle_keywords = ['car', 'truck', 'bus', 'motorcycle', 'bike', 'vehicle']
        if not any(keyword in class_name.lower() for keyword in vehicle_keywords):
            continue
        
        vehicles_in_frame += 1
        
        scale_x = frame_width / 640
        scale_y = frame_height / 480
        
        x1, y1, x2, y2 = int(x1 * scale_x), int(y1 * scale_y), int(x2 * scale_x), int(y2 * scale_y)
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{class_name}: {conf:.2f}"
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Display stats on frame
    cv2.putText(frame, f"Frame: {frame_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    cv2.putText(frame, f"Detections in This Frame: {vehicles_in_frame}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    cv2.imshow("Traffic Flow AI Detection", frame)
    
    # Print stats for each frame
    print(f"Frame {frame_count}: {vehicles_in_frame} detections")
    
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("=" * 50)
print(f"✅ Analysis Complete!")
print(f"Total Frames Processed: {frame_count}")
