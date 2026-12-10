"""感知模块：判断图像存在哪些退化及严重程度。

两种模式：
1. 规则模式（默认，纯 CPU、零成本）：用传统图像统计量估计退化。
2. VLM 模式（--vlm，需环境变量 ZHIPUAI_API_KEY）：调用免费的 GLM-4V-Flash
   看图输出结构化 JSON。失败时自动回退到规则模式。
"""
import base64
import json
import os
import re

import cv2
import numpy as np


def measure(img: np.ndarray) -> dict:
    """提取四个基础统计量，供规则感知和质量评估共用。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 清晰度在轻度去噪后的图上统计，避免噪声把拉普拉斯方差撑高、掩盖模糊
    smooth = cv2.medianBlur(gray, 3)
    lap_var = float(cv2.Laplacian(smooth, cv2.CV_64F).var())  # 清晰度：越大越清晰
    # 噪声估计：原图与中值滤波之差的标准差（越大噪声越重）
    noise_sigma = float(np.std(gray.astype(np.float32) - cv2.medianBlur(gray, 3)))
    brightness = float(gray.mean())                          # 平均亮度 0~255
    min_side = min(img.shape[:2])                            # 短边分辨率
    return {"sharpness": lap_var, "noise_sigma": noise_sigma,
            "brightness": brightness, "min_side": min_side}


def analyze_rules(img: np.ndarray) -> dict:
    """规则感知：统计量 + 阈值 -> 退化列表（severity 取 0~1）。"""
    m = measure(img)
    degradations = []
    if m["noise_sigma"] > 6:
        degradations.append({"type": "noise",
                             "severity": round(min(m["noise_sigma"] / 25, 1.0), 2)})
    if m["sharpness"] < 120:
        degradations.append({"type": "blur",
                             "severity": round(min(1 - m["sharpness"] / 120, 1.0), 2)})
    if m["brightness"] < 90:
        degradations.append({"type": "low_light",
                             "severity": round(min(1 - m["brightness"] / 90, 1.0), 2)})
    if m["min_side"] < 400:
        degradations.append({"type": "low_resolution",
                             "severity": round(min(1 - m["min_side"] / 400, 1.0), 2)})
    return {"source": "rules", "metrics": m, "degradations": degradations}


VLM_PROMPT = """你是图像修复调度系统的感知模块。请分析这张图片的退化情况，只输出 JSON，不要其他文字。
格式：{"degradations": [{"type": "noise|blur|low_light|low_resolution", "severity": 0到1的小数}]}
没有明显退化则输出 {"degradations": []}。"""


def analyze_vlm(image_path: str) -> dict | None:
    """调用 GLM-4V-Flash 分析退化。任何失败返回 None（上层回退规则模式）。"""
    api_key = os.environ.get("ZHIPUAI_API_KEY")
    if not api_key:
        print("[感知] 未设置 ZHIPUAI_API_KEY，回退规则模式")
        return None
    try:
        import requests
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        resp = requests.post(
            "https://open.bigmodel.cn/api/paas/v4/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": "glm-4v-flash", "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": b64}},
                {"type": "text", "text": VLM_PROMPT}]}]},
            timeout=60)
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        match = re.search(r"\{.*\}", text, re.S)   # 从回复中抠出 JSON
        data = json.loads(match.group(0))
        data["source"] = "glm-4v-flash"
        return data
    except Exception as e:
        print(f"[感知] VLM 调用失败（{e}），回退规则模式")
        return None


def analyze(image_path: str, img: np.ndarray, use_vlm: bool = False) -> dict:
    if use_vlm:
        result = analyze_vlm(image_path)
        if result is not None:
            result["metrics"] = measure(img)
            return result
    return analyze_rules(img)