"""工具基类：统一所有修复工具的接口。"""
import numpy as np


class RestorationTool:
    name: str = "base"          # 工具唯一标识，规划器按它引用
    treats: str = "none"        # 该工具处理的退化类型
    description: str = ""       # 给 VLM/日志看的能力说明

    def run(self, img: np.ndarray) -> np.ndarray:
        """输入 BGR uint8 图像，返回修复后的 BGR uint8 图像。"""
        raise NotImplementedError