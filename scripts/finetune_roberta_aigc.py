# -*- coding: utf-8 -*-
"""基于 hfl/chinese-roberta-wwm-ext 微调中文学术 AIGC 二分类检测头（~400MB）。

适用场景：
    使用您自建或收集的「中文人类学位/期刊论文段落（label=0）」与
    「DeepSeek / Qwen / Kimi / GLM 生成段落（label=1）」JSONL 语料，
    微调专属 chinese-roberta-wwm-ext 二分类检测头，并直接导出到
    models/roberta-aigc-zh 供 aipolish 第二路（语义分类路）零配置自动加载。

数据格式（JSONL，每行一条 JSON）：
    {"text": "人类原创论文段落...", "label": 0}
    {"text": "DeepSeek/Qwen/Kimi/GLM 生成的论文段落...", "label": 1}

运行示例：
    python scripts/finetune_roberta_aigc.py --data data/zh_academic_aigc.jsonl --epochs 3 --batch_size 16
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path: Path) -> List[Tuple[str, int]]:
    items: List[Tuple[str, int]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = str(obj.get("text", "")).strip()
            lbl = int(obj.get("label", 0))
            if txt and lbl in (0, 1):
                items.append((txt, lbl))
    return items


def stratified_split(items: List[Tuple[str, int]], val_ratio: float, seed: int) -> Tuple[List, List]:
    rng = random.Random(seed)
    c0 = [x for x in items if x[1] == 0]
    c1 = [x for x in items if x[1] == 1]
    rng.shuffle(c0)
    rng.shuffle(c1)
    n0 = max(1, int(len(c0) * val_ratio)) if len(c0) > 1 else 0
    n1 = max(1, int(len(c1) * val_ratio)) if len(c1) > 1 else 0
    val = c0[:n0] + c1[:n1]
    train = c0[n0:] + c1[n1:]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def main() -> int:
    parser = argparse.ArgumentParser(description="微调 chinese-roberta-wwm-ext 中文学术 AIGC 二分类检测头")
    parser.add_argument("--data", required=True, help="JSONL 数据集路径（含 text 与 label=0|1 字段）")
    parser.add_argument("--base_model", default="hfl/chinese-roberta-wwm-ext", help="底座模型 ID 或本地目录")
    parser.add_argument("--out", default=str(ROOT / "models" / "roberta-aigc-zh"), help="微调后权重保存目录")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mirror", default="https://hf-mirror.com", help="HuggingFace 镜像地址")
    args = parser.parse_args()

    if args.mirror and args.mirror.lower() != "none":
        os.environ["HF_ENDPOINT"] = args.mirror

    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    except ImportError as e:
        print(f"[错误] 缺少微调依赖：{e}\n请先执行：pip install torch transformers safetensors")
        return 1

    data_path = Path(args.data)
    if not data_path.is_file():
        print(f"[错误] 数据集不存在：{data_path}")
        return 1

    items = load_jsonl(data_path)
    if len(items) < 20:
        print(f"[错误] 有效样本过少（{len(items)} 条），建议至少准备 500+ 条平衡语料。")
        return 1

    train_items, val_items = stratified_split(items, args.val_ratio, args.seed)
    print(f"加载完成：总计 {len(items)} 条（训练 {len(train_items)} / 验证 {len(val_items)}）")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=2,
        id2label={0: "human", 1: "AI"},
        label2id={"human": 0, "AI": 1},
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    class TextDataset(Dataset):
        def __init__(self, rows: List[Tuple[str, int]]):
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> Dict:
            txt, lbl = self.rows[idx]
            enc = tokenizer(txt, truncation=True, max_length=args.max_len, padding="max_length", return_tensors="pt")
            return {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": torch.tensor(lbl, dtype=torch.long),
            }

    train_loader = DataLoader(TextDataset(train_items), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TextDataset(val_items), batch_size=args.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

    best_f1 = -1.0
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(out.loss.item())

        model.eval()
        tp = fp = fn = tn = 0
        with torch.no_grad():
            for batch in val_loader:
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                preds = logits.argmax(dim=-1).cpu().tolist()
                golds = batch["labels"].tolist()
                for p, g in zip(preds, golds):
                    if p == 1 and g == 1:
                        tp += 1
                    elif p == 1 and g == 0:
                        fp += 1
                    elif p == 0 and g == 1:
                        fn += 1
                    else:
                        tn += 1

        acc = (tp + tn) / max(1, tp + fp + fn + tn)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        print(f"Epoch {epoch}/{args.epochs} | train_loss={loss_sum/max(1,len(train_loader)):.4f} | val_acc={acc:.4f} | val_f1={f1:.4f}")

        if f1 >= best_f1:
            best_f1 = f1
            tokenizer.save_pretrained(str(out_dir))
            model.save_pretrained(str(out_dir))

    print(f"\n微调完成！最佳验证 F1={best_f1:.4f}，权重已保存至 {out_dir}")
    print("重启 启动.bat 后，aipolish 将自动识别并加载该 chinese-roberta-wwm-ext 二分类检测头。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
