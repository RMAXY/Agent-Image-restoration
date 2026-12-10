"""修复工具库：每个工具对应一种退化类型。

当前为 CPU 占位实现（stub），接口与真实模型一致；
后续在 Colab 上接入 Real-ESRGAN / NAFNet 等预训练模型时，
只需新增同接口的工具类并注册到 TOOL_REGISTRY，调度逻辑零改动。
"""
from .stub_tools import TOOL_REGISTRY