"""命令行演示入口：python scripts/run_demo.py --input data/degraded.png

可选参数：
  --out outputs/demo1     输出目录
  --vlm                   用 GLM-4V-Flash 感知（需环境变量 ZHIPUAI_API_KEY）
  --threshold 60          质量达标线
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.pipeline import run_pipeline

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Agent 一体化图像修复演示")
    p.add_argument("--input", required=True, help="输入退化图像路径")
    p.add_argument("--out", default="outputs/demo", help="输出目录")
    p.add_argument("--vlm", action="store_true", help="启用 VLM 感知")
    p.add_argument("--threshold", type=float, default=60.0)
    args = p.parse_args()
    run_pipeline(args.input, args.out, use_vlm=args.vlm, threshold=args.threshold)