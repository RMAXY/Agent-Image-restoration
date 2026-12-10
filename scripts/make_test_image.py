"""生成一对测试图：干净图 + 混合退化图（噪声+模糊+低光+低分辨率）。

不依赖网络，直接绘制合成图像，用于本地跑通 Agent 闭环。
用法：python scripts/make_test_image.py
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def make_clean(size=512):
    img = Image.new("RGB", (size, size))
    d = ImageDraw.Draw(img)
    for y in range(size):  # 渐变背景
        d.line([(0, y), (size, y)], fill=(60 + y // 4, 90 + y // 6, 140))
    d.ellipse([80, 80, 260, 260], fill=(220, 90, 60), outline=(255, 255, 255), width=3)
    d.rectangle([300, 120, 460, 300], fill=(70, 180, 110), outline=(255, 255, 255), width=3)
    for i in range(10):  # 细条纹，考察细节保持
        d.line([(60 + i * 20, 340), (60 + i * 20, 470)], fill=(240, 240, 240), width=2)
    d.text((300, 380), "TEST 123", fill=(255, 255, 255))
    d.text((300, 400), "sharp edges", fill=(255, 230, 120))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def degrade(clean):
    img = cv2.GaussianBlur(clean, (9, 9), 3.0)                    # 模糊
    img = (img.astype(np.float32) * 0.55).astype(np.uint8)        # 压暗
    noise = np.random.default_rng(42).normal(0, 20, img.shape)    # 高斯噪声
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)  # 降分辨率
    return img


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    clean = make_clean()
    cv2.imwrite(os.path.join(DATA, "clean.png"), clean)
    cv2.imwrite(os.path.join(DATA, "degraded.png"), degrade(clean))
    print(f"已生成: {DATA}\\clean.png (512x512) 和 degraded.png (256x256, 噪声+模糊+低光)")