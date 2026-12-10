"""Agent 主循环：感知 -> 规划 -> 逐步执行 -> 评估 -> 不达标则反思重试。

所有中间结果和完整决策日志保存到输出目录，方便演示和论文画图。
"""
import json
import os
import time

import cv2

from . import evaluator, perception, planner
from .tools import TOOL_REGISTRY


def run_pipeline(image_path: str, out_dir: str, use_vlm: bool = False,
                 threshold: float = 60.0, max_rounds: int = 2) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"读不到图像: {image_path}")

    log = {"input": image_path, "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "rounds": []}
    cv2.imwrite(os.path.join(out_dir, "00_input.png"), img)

    # 1. 感知
    perc = perception.analyze(image_path, img, use_vlm=use_vlm)
    log["perception"] = perc
    print(f"[感知] 来源={perc['source']}，检测到退化: "
          f"{[d['type'] for d in perc['degradations']] or '无'}")

    # 2. 规划
    plan = planner.make_plan(perc)
    log["initial_plan"] = plan
    print(f"[规划] 执行顺序: {[s['tool'] for s in plan] or '无需修复'}")

    # 3~5. 执行 -> 评估 -> 反思重试
    step_idx = 0
    for round_id in range(1, max_rounds + 1):
        round_log = {"round": round_id, "steps": []}
        for step in plan:
            tool = TOOL_REGISTRY[step["tool"]]
            t0 = time.time()
            img = tool.run(img)
            step_idx += 1
            fname = f"{step_idx:02d}_{tool.name}.png"
            cv2.imwrite(os.path.join(out_dir, fname), img)
            record = {"tool": tool.name, "reason": step["reason"],
                      "output": fname, "seconds": round(time.time() - t0, 2)}
            round_log["steps"].append(record)
            print(f"[执行] {tool.name}（{step['reason']}）-> {fname}")

        quality = evaluator.score(img)
        round_log["quality"] = quality
        log["rounds"].append(round_log)
        print(f"[评估] 第 {round_id} 轮总分 {quality['total']}（达标线 {threshold}）")

        if quality["total"] >= threshold or round_id == max_rounds:
            break

        # 反思：找最弱维度，针对性追加一步
        extra_tool = evaluator.weakest_dimension(quality)
        plan = [{"tool": extra_tool, "reason": f"反思：第 {round_id} 轮 "
                 f"{quality['total']} 分未达标，针对最弱维度追加 {extra_tool}"}]
        print(f"[反思] 未达标，追加 {extra_tool} 再试一轮")

    cv2.imwrite(os.path.join(out_dir, "final.png"), img)
    log["final"] = "final.png"
    log["final_score"] = quality["total"]
    with open(os.path.join(out_dir, "decision_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print(f"[完成] 最终得分 {quality['total']}，结果与决策日志已保存到 {out_dir}")
    return log