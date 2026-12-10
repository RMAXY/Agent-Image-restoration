"""评估模块：无参考质量打分（0~100），供反思闭环判断是否达标。

当前为规则打分（清晰度/噪声/亮度加权），纯 CPU；
后续在 Colab 上替换为 pyiqa 的 MUSIQ / CLIP-IQA，接口不变。
"""
import numpy as np

from .perception import measure


def score(img: np.ndarray) -> dict:
    m = measure(img)
    sharp = min(m["sharpness"] / 300, 1.0) * 100      # 清晰度满分线 300
    noise = max(1 - m["noise_sigma"] / 20, 0.0) * 100  # 噪声越低分越高
    bright = max(1 - abs(m["brightness"] - 128) / 128, 0.0) * 100  # 亮度适中为佳
    total = round(0.5 * sharp + 0.3 * noise + 0.2 * bright, 1)
    return {"total": total, "sharpness_score": round(sharp, 1),
            "noise_score": round(noise, 1), "brightness_score": round(bright, 1),
            "metrics": m}


def weakest_dimension(result: dict) -> str:
    """找出最拖后腿的维度，反思时针对性补一步。"""
    dims = {"sharpness_score": "deblur", "noise_score": "denoise",
            "brightness_score": "low_light"}
    weakest = min(dims, key=lambda k: result[k])
    return dims[weakest]