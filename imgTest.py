# -*- coding: utf-8 -*-
import os
import subprocess

# 测试图片目录与输出视频路径（相对路径，按需可改）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(BASE_DIR, "datasets", "test", "images")
OUTPUT_VIDEO = os.path.join(BASE_DIR, "demo_video.mp4")
LIST_FILE = os.path.join(IMAGE_DIR, "list.txt")

# 1. 自动获取所有图片（取前 10 张）
images = [f for f in os.listdir(IMAGE_DIR) if f.endswith(('.jpg', '.jpeg', '.png'))][:10]

# 2. 生成 FFmpeg 需要的列文件
with open(LIST_FILE, "w", encoding="utf-8") as f:
    for img in images:
        f.write(f"file '{img}'\n")
        f.write("duration 5\n")  # 每张停留 5 秒

# 3. 调用 FFmpeg 生成视频
command = [
    "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", LIST_FILE,
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "1", OUTPUT_VIDEO
]

subprocess.run(command, shell=True)
print(f"视频生成成功！路径：{OUTPUT_VIDEO}")
