# -*- coding: utf-8 -*-
import cv2
from ultralytics import YOLO
import os

# 所需加载的模型路径（相对路径）
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "best.pt")
model = YOLO(path)

# 自动探测可用摄像头 ID
ID = 0
while ID < 10:
    cap = cv2.VideoCapture(ID)
    ret, frame = cap.read()
    if not ret:
        ID += 1
    else:
        print("摄像头 ID:", ID)
        break

# 循环读取并推理
while cap.isOpened():
    success, frame = cap.read()
    if success:
        results = model(frame)
        annotated_frame = results[0].plot()
        cv2.imshow("YOLOv8 Inference", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        break

cap.release()
cv2.destroyAllWindows()
