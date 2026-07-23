# -*- coding: utf-8 -*-
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
from PIL import Image, ImageTk, ImageDraw, ImageFont
import numpy as np
from ultralytics import YOLO
import threading
import time
import os

# ================= 1. 配置区域 =================
# 模型路径（相对路径，跨机器可跑）
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "best.pt")

# 英文标签 -> 中文标
CLASS_NAMES_ZH = {
    0: '裂纹', 1: '夹杂', 2: '斑块',
    3: '麻点', 4: '压入氧化铁皮', 5: '划痕'
}

# 类别颜色 (BGR)
CLASS_COLORS = {
    0: (0, 0, 255),    1: (0, 255, 0),
    2: (255, 0, 0),    3: (0, 255, 255),
    4: (255, 0, 255),  5: (255, 255, 0)
}

# ================= 2. 全局变量 =================
cap = None
is_running = False

# ================= 3. 中文绘制函数 =================
def draw_boxes_with_chinese(image, results):
    img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("simhei.ttf", 20, encoding="utf-8")
    except:
        font = ImageFont.truetype("msyh.ttc", 20, encoding="utf-8")

    boxes = results[0].boxes
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])

        label_text = f"{CLASS_NAMES_ZH.get(cls_id, '未知')} {conf:.2f}"
        color_bgr = CLASS_COLORS.get(cls_id, (0, 255, 0))
        color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])

        draw.rectangle([(x1, y1), (x2, y2)], outline=color_rgb, width=3)
        bbox = draw.textbbox((x1, y1), label_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        draw.rectangle([(x1, max(0, y1 - text_h - 4)), (x1 + text_w + 4, max(0, y1))], fill=color_rgb)
        draw.text((x1 + 2, max(0, y1 - text_h - 4)), label_text, font=font, fill=(255, 255, 255))

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# ================= 4. GUI 主程序 =================
class SteelDefectApp:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLOv8 钢材表面缺陷检测系统 | 工业质检")
        self.root.geometry("1200x750")
        self.root.config(bg="#1A2333")

        try:
            self.model = YOLO(MODEL_PATH)
            messagebox.showinfo("加载成功", "模型加载成功！")
        except Exception as e:
            messagebox.showerror("模型加载失败", f"错恏:{str(e)}")
            self.model = None

        self.setup_ui()

    def setup_ui(self):
        title_label = tk.Label(self.root, text="钢材表面缺陷智能检测系统",
                               font=("微软雅黑", 22, "bold"),
                               bg="#1A2333", fg="#3498DB")
        title_label.pack(pady=15)

        btn_frame = tk.Frame(self.root, bg="#2C3E50", padx=20, pady=15)
        btn_frame.pack(fill=tk.X)

        self.btn_img = tk.Button(btn_frame, text="🖼 图片检测", font=("微软雅黑", 12, "bold"),
                                 bg="#3498DB", fg="white", width=15, height=2,
                                 command=self.open_image_detect)
        self.btn_img.grid(row=0, column=0, padx=15)

        self.btn_video = tk.Button(btn_frame, text="🎬 视频检测", font=("微软雅黑", 12, "bold"),
                                   bg="#2ECC71", fg="white", width=15, height=2,
                                   command=self.open_video_detect)
        self.btn_video.grid(row=0, column=1, padx=15)

        self.btn_stop = tk.Button(btn_frame, text="⏹ 停止检测", font=("微软雅黑", 12, "bold"),
                                  bg="#E74C3C", fg="white", width=15, height=2,
                                  command=self.stop_detect)
        self.btn_stop.grid(row=0, column=2, padx=15)

        display_frame = tk.Frame(self.root, bg="#1A2333")
        display_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        self.origin_label = tk.Label(display_frame, text="原始画面",
                                     font=("微软雅黑", 14), bg="#34495E", fg="white")
        self.origin_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10)

        self.result_label = tk.Label(display_frame, text="检测结果",
                                     font=("微软雅黑", 14), bg="#34495E", fg="white")
        self.result_label.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10)

    def show_frame(self, frame, label):
        max_w = 520
        h, w = frame.shape[:2]
        scale = max_w / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        frame = cv2.resize(frame, (new_w, new_h))
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(img)
        label.config(image=imgtk, text="")
        label.image = imgtk

    def open_image_detect(self):
        self.stop_detect()
        path = filedialog.askopenfilename(filetypes=[("图片", "*.jpg *.png *.jpeg")])
        if not path:
            return

        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
        self.show_frame(img, self.origin_label)

        res = self.model(img)
        draw_img = draw_boxes_with_chinese(img, res)
        self.show_frame(draw_img, self.result_label)

    def open_video_detect(self):
        self.stop_detect()
        path = filedialog.askopenfilename(filetypes=[("视频", "*.mp4 *.avi *.mov")])
        if not path:
            return

        global cap, is_running
        cap = cv2.VideoCapture(path)
        is_running = True
        thread = threading.Thread(target=self.video_loop, daemon=True)
        thread.start()

    def video_loop(self):
        global cap, is_running
        # 获取视频真实帧率，自动计算播放速度
        fps = cap.get(cv2.CAP_PROP_FPS)
        delay = 1 / fps if fps > 0 else 0.03

        while is_running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            self.show_frame(frame, self.origin_label)
            res = self.model(frame)
            draw_frame = draw_boxes_with_chinese(frame, res)
            self.show_frame(draw_frame, self.result_label)

            # 按视频原帧率同步播放
            time.sleep(delay)

        self.stop_detect()

    def stop_detect(self):
        global cap, is_running
        is_running = False
        if cap:
            cap.release()
        cv2.destroyAllWindows()

    def on_close(self):
        self.stop_detect()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = SteelDefectApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
