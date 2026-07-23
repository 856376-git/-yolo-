# -*- coding: utf-8 -*-
from ultralytics import YOLO

# 加载预训练模型
model = YOLO("yolov8n.pt")

if __name__ == '__main__':
    # 训练：数据集 yaml 见 datasets/steel_defect.yaml，可改成自己的绝对路径
    results = model.train(
        data='datasets/steel_defect.yaml',
        epochs=100,
        batch=8,
        imgsz=640,
        project='runs/train',
        name='exp',
    )
    # 如需导出 ONNX，取消下一行注释
    # success = model.export(format='onnx')
