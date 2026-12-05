# -*- coding: utf-8 -*-
"""一键下载并校验第二路 chinese-roberta-wwm-ext 中文 AIGC 二分类检测头（约 400MB）。

用法示例：
    # 1. 安装依赖（若尚未安装）
    pip install torch transformers safetensors

    # 2. 默认从国内镜像下载 yuchuantian/AIGC_detector_zhv2 到 models/roberta-aigc-zh
    python scripts/setup_roberta.py

    # 3. 指定其他基于 chinese-roberta-wwm-ext 的公开权重
    python scripts/setup_roberta.py --preset zhv3
    python scripts/setup_roberta.py --preset hc3
    python scripts/setup_roberta.py --model yuchuantian/AIGC_detector_zhv2 --mirror https://hf-mirror.com
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PRESETS = {
    "zhv2": "yuchuantian/AIGC_detector_zhv2",
    "zhv3": "yuchuantian/AIGC_detector_zhv3",
    "hc3": "Hello-SimpleAI/chatgpt-detector-roberta-chinese",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="下载并验证 chinese-roberta-wwm-ext 二分类 AIGC 检测模型")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="zhv2", help="预置开源中文 AIGC RoBERTa 权重")
    parser.add_argument("--model", default="", help="自定义 HuggingFace 仓库 ID（覆盖 --preset）")
    parser.add_argument("--out", default=str(ROOT / "models" / "roberta-aigc-zh"), help="本地保存目录")
    parser.add_argument("--mirror", default="https://hf-mirror.com", help="HuggingFace 镜像地址（设为 none 使用官方源）")
    args = parser.parse_args()

    model_id = args.model.strip() or PRESETS[args.preset]
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mirror and args.mirror.lower() != "none":
        os.environ["HF_ENDPOINT"] = args.mirror

    try:
        import torch  # noqa: F401
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as e:
        print(f"[错误] 缺少依赖：{e}")
        print("请先执行：pip install torch transformers safetensors")
        return 1

    print(f"[1/3] 正在拉取模型权重：{model_id}（镜像：{os.environ.get('HF_ENDPOINT', 'huggingface.co')}）...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)

    print(f"[2/3] 正在保存离线权重至：{out_dir} ...")
    tokenizer.save_pretrained(str(out_dir))
    model.save_pretrained(str(out_dir))

    print("[3/3] 执行冒烟推理校验...")
    from services import roberta_detector
    import config

    config.ROBERTA_MODEL_DIR = out_dir
    config.ENABLE_ROBERTA_DETECTOR = "auto"
    roberta_detector.reset_detector_state()

    samples = [
        "实验在单张 RTX 4090 上跑了 120 轮，验证集 mAP 从 86.4% 提到 91.2%（p < 0.01），但夜间远距小目标仍偶有漏检。",
        "随着人工智能技术的迅猛发展，深度学习在复杂系统建模中扮演着至关重要的角色，为高精度预测提供了稳健支撑。",
    ]
    scores = roberta_detector.assess_paragraphs_ai_risk(samples)
    print(f"校验通过！状态：{roberta_detector.get_status()}")
    print(f"  人类样本 AI 置信度: {round(scores.get(0, 0.0) * 100, 1)}%")
    print(f"  AI 样本 AI 置信度 : {round(scores.get(1, 0.0) * 100, 1)}%")
    print("\n部署完成！重启 启动.bat 后将自动激活「第二路 RoBERTa 语义分类」与三路融合检测。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
