"""CPU 占位修复工具：用传统图像算法模拟四种修复能力。

目的：不依赖 GPU 和模型权重，先把 Agent 的"感知->规划->执行->评估->重试"
闭环完整跑通。效果有限是预期内的，后续替换为真实深度学习模型。
"""
import cv2
import numpy as np

from .base import RestorationTool


class DenoiseTool(RestorationTool):
    name = "denoise"
    treats = "noise"
    description = "去噪：非局部均值滤波（后续替换为 NAFNet/Restormer）"

    def run(self, img):
        return cv2.fastNlMeansDenoisingColored(img, None, 7, 7, 7, 21)


class DeblurTool(RestorationTool):
    name = "deblur"
    treats = "blur"
    description = "去模糊：反锐化掩模增强（后续替换为 Restormer/NAFNet 去模糊权重）"

    def run(self, img):
        blurred = cv2.GaussianBlur(img, (0, 0), 2.0)
        return cv2.addWeighted(img, 1.8, blurred, -0.8, 0)


class LowLightTool(RestorationTool):
    name = "low_light"
    treats = "low_light"
    description = "低光增强：gamma 校正 + CLAHE 局部对比度（后续替换为 RetinexFormer 等）"

    def run(self, img):
        # gamma < 1 提亮暗部
        lut = np.array([((i / 255.0) ** 0.6) * 255 for i in range(256)], dtype=np.uint8)
        bright = cv2.LUT(img, lut)
        lab = cv2.cvtColor(bright, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


class SuperResolutionTool(RestorationTool):
    name = "super_resolution"
    treats = "low_resolution"
    description = "超分辨率：2 倍双三次插值放大（后续替换为 Real-ESRGAN）"

    def run(self, img):
        h, w = img.shape[:2]
        return cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)


# 工具注册表：规划器通过 name 查找工具
TOOL_REGISTRY = {
    t.name: t for t in [DenoiseTool(), DeblurTool(), LowLightTool(), SuperResolutionTool()]
}