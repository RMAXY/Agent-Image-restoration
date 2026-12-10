"""规划模块：根据感知结果决定修复工具及执行顺序。

顺序原则（毕设核心创新点的雏形）：
先去噪（避免噪声被后续步骤放大）-> 再去模糊 -> 再低光增强 -> 最后超分
（超分放最后，避免在前面步骤处理更大的图，也避免放大伪影）。
"""

# 退化类型 -> (工具名, 顺序优先级, 决策理由)
PLAN_RULES = {
    "noise":          ("denoise", 1, "先降噪，防止噪声被锐化/超分放大"),
    "blur":           ("deblur", 2, "去噪后再恢复边缘细节"),
    "low_light":      ("low_light", 3, "提亮放在细节恢复之后，避免放大暗部噪声"),
    "low_resolution": ("super_resolution", 4, "超分最后执行，输出高分辨率结果"),
}


def make_plan(perception: dict) -> list[dict]:
    """输入感知结果，输出有序执行计划。"""
    steps = []
    for deg in perception.get("degradations", []):
        rule = PLAN_RULES.get(deg["type"])
        if rule is None:
            continue
        tool, priority, reason = rule
        steps.append({"tool": tool, "priority": priority,
                      "severity": deg.get("severity", 0.5), "reason": reason})
    steps.sort(key=lambda s: s["priority"])
    return steps