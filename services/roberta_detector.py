# -*- coding: utf-8 -*-
"""第二路（语义分类路）：基于 chinese-roberta-wwm-ext 微调二分类检测头的 AIGC 语义检测引擎。

架构特性：
1. 懒加载与优雅降级：未安装 torch/transformers 或尚未下载约 400MB 权重时零报错降级，不影响第一路（方案一统计+LLM）与第三路（六维可解释诊断）正常运行；
2. 优先加载本地离线权重目录（models/roberta-aigc-zh），兼容公开微调权重（默认 yuchuantian/AIGC_detector_zhv2，亦支持 zhv3、Hello-SimpleAI/chatgpt-detector-roberta-chinese 或自定义在 DeepSeek/Qwen/Kimi/GLM 中文论文语料上微调的 chinese-roberta-wwm-ext 检测头）；
3. 512-token 重叠滑动窗口（stride=256）处理超长学术段落，避免长段落后半段被截断漏检；
4. 智能解析 id2label 映射（自动兼容 AI / ChatGPT / machine / generated / LABEL_1），并接入 SQLite 持久化缓存。
"""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import config

logger = logging.getLogger("aipolish.roberta")

_MODEL_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()
_CACHE_DB: Path = config.BASE_DIR / "outputs" / "detect_cache.sqlite3"
_CACHE_DB_READY: Optional[Path] = None
_CACHE_MAX = 10000

_ROBERTA_SINGLETON: Dict[str, Any] = {
    "loaded": False,
    "failed": False,
    "error": "",
    "model_source": "",
    "device": "cpu",
    "ai_label_idx": 1,
    "tokenizer": None,
    "model": None,
}

_AI_LABEL_KEYWORDS = ("ai", "chatgpt", "gpt", "llm", "machine", "generated", "aigc", "fake", "model", "bot", "label_1")
_HUMAN_LABEL_KEYWORDS = ("human", "real", "manual", "organic", "label_0")


def resolve_ai_label_index(id2label: Optional[Dict[Any, str]], num_labels: int = 2) -> int:
    """智能解析二分类检测头的「AI 生成类」索引（默认 1，兼容各类中文 AIGC RoBERTa 权重）。"""
    if not id2label:
        return 1 if num_labels >= 2 else 0

    normalized: Dict[int, str] = {}
    for k, v in id2label.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            continue
        normalized[idx] = str(v or "").strip().lower()

    for idx, name in normalized.items():
        if any(tok == name or tok in name for tok in _AI_LABEL_KEYWORDS):
            if name != "label_0" and "human" not in name:
                return idx

    for idx, name in normalized.items():
        if any(tok == name or tok in name for tok in _HUMAN_LABEL_KEYWORDS):
            for other in sorted(normalized.keys()):
                if other != idx:
                    return other

    return 1 if 1 in normalized else max(normalized.keys(), default=1)


def _has_local_weights(model_dir: Path) -> bool:
    if not model_dir.is_dir():
        return False
    has_cfg = (model_dir / "config.json").is_file()
    has_bin = (
        (model_dir / "model.safetensors").is_file()
        or (model_dir / "pytorch_model.bin").is_file()
        or any(model_dir.glob("model-*.safetensors"))
        or any(model_dir.glob("pytorch_model-*.bin"))
    )
    return has_cfg and has_bin


def _deps_installed() -> Tuple[bool, str]:
    missing = []
    if importlib.util.find_spec("torch") is None:
        missing.append("torch")
    if importlib.util.find_spec("transformers") is None:
        missing.append("transformers")
    if missing:
        return False, f"缺少依赖：{', '.join(missing)}"
    return True, ""


def _chunk_token_ids(
    token_ids: Sequence[int],
    max_content_tokens: int,
    stride: int,
) -> List[List[int]]:
    """将超长段落 token 序列按重叠滑动窗口切分，确保段首、段中、段尾均完整参与语义判别。"""
    n = len(token_ids)
    if n == 0:
        return []
    if n <= max_content_tokens:
        return [list(token_ids)]
    step = max(1, max_content_tokens - max(0, min(stride, max_content_tokens - 1)))
    windows: List[List[int]] = []
    pos = 0
    while pos < n:
        end = min(n, pos + max_content_tokens)
        windows.append(list(token_ids[pos:end]))
        if end >= n:
            break
        pos += step
    return windows


def _aggregate_window_probs(probs: Sequence[float]) -> float:
    """多窗口概率融合：兼顾段落均值与高危窗口峰值（0.70*mean + 0.30*max）。"""
    if not probs:
        return 0.0
    if len(probs) == 1:
        return float(probs[0])
    mean_p = sum(probs) / len(probs)
    max_p = max(probs)
    return max(0.0, min(1.0, 0.70 * mean_p + 0.30 * max_p))


def _resolve_model_source() -> Tuple[str, bool]:
    """返回 (模型路径或RepoID, local_files_only)。"""
    local_dir = Path(config.ROBERTA_MODEL_DIR)
    if _has_local_weights(local_dir):
        return str(local_dir), True
    # auto 模式下仅使用本地缓存，避免在 Web 请求中阻塞下载 400MB；true 模式下允许联网拉取
    local_only = config.ENABLE_ROBERTA_DETECTOR != "true"
    return config.ROBERTA_MODEL_ID, local_only


def _ensure_loaded() -> bool:
    """线程安全懒加载 chinese-roberta-wwm-ext 二分类检测头。"""
    if config.ENABLE_ROBERTA_DETECTOR == "false":
        return False
    if _ROBERTA_SINGLETON["loaded"]:
        return True
    if _ROBERTA_SINGLETON["failed"]:
        return False

    with _MODEL_LOCK:
        if _ROBERTA_SINGLETON["loaded"]:
            return True
        if _ROBERTA_SINGLETON["failed"]:
            return False

        deps_ok, dep_err = _deps_installed()
        if not deps_ok:
            _ROBERTA_SINGLETON["failed"] = True
            _ROBERTA_SINGLETON["error"] = (
                f"{dep_err}；如需启用第二路 RoBERTa 语义分类，请安装 torch/transformers 并运行 scripts/setup_roberta.py"
            )
            return False

        model_source, local_only = _resolve_model_source()
        if config.HF_ENDPOINT and not os.environ.get("HF_ENDPOINT"):
            os.environ["HF_ENDPOINT"] = config.HF_ENDPOINT

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=local_only)
            model = AutoModelForSequenceClassification.from_pretrained(model_source, local_files_only=local_only)

            if config.ROBERTA_DEVICE == "cuda" or (config.ROBERTA_DEVICE == "auto" and torch.cuda.is_available()):
                device = "cuda"
            else:
                device = "cpu"

            model.to(device)
            model.eval()

            id2label = getattr(model.config, "id2label", None)
            num_labels = getattr(model.config, "num_labels", 2)
            ai_idx = resolve_ai_label_index(id2label, num_labels=num_labels)

            _ROBERTA_SINGLETON.update({
                "loaded": True,
                "failed": False,
                "error": "",
                "model_source": model_source,
                "device": device,
                "ai_label_idx": ai_idx,
                "tokenizer": tokenizer,
                "model": model,
            })
            logger.info(
                "第二路 RoBERTa 语义分类器已就绪: source=%s device=%s ai_label_idx=%d",
                model_source, device, ai_idx,
            )
            return True
        except Exception as e:
            _ROBERTA_SINGLETON["failed"] = True
            _ROBERTA_SINGLETON["model_source"] = model_source
            if local_only:
                _ROBERTA_SINGLETON["error"] = (
                    f"本地未找到 RoBERTa 检测权重（{model_source}），请运行 python scripts/setup_roberta.py 一键下载或放入 models/roberta-aigc-zh"
                )
            else:
                _ROBERTA_SINGLETON["error"] = f"RoBERTa 模型加载失败: {e}"
            logger.info("第二路 RoBERTa 未启用（将自动运行第一路+第三路）: %s", _ROBERTA_SINGLETON["error"])
            return False


def reset_detector_state() -> None:
    """重置加载状态（测试或新下载权重后热重载使用）。"""
    with _MODEL_LOCK:
        _ROBERTA_SINGLETON.update({
            "loaded": False,
            "failed": False,
            "error": "",
            "model_source": "",
            "device": "cpu",
            "ai_label_idx": 1,
            "tokenizer": None,
            "model": None,
        })


def is_available() -> bool:
    """判断第二路 RoBERTa 检测头当前是否可用（仅在依赖齐备且本地已有权重或显式开启时尝试加载）。"""
    if config.ENABLE_ROBERTA_DETECTOR == "false":
        return False
    if _ROBERTA_SINGLETON["loaded"]:
        return True
    if _ROBERTA_SINGLETON["failed"]:
        return False
    deps_ok, _ = _deps_installed()
    if not deps_ok:
        return False
    return _ensure_loaded()


def get_status() -> Dict[str, Any]:
    """返回第二路 RoBERTa 语义检测头的运行态元信息（供 /api/detect 与前端状态徽章展示）。"""
    mode = config.ENABLE_ROBERTA_DETECTOR
    if mode == "false":
        return {
            "enabled": False,
            "ready": False,
            "model_source": config.ROBERTA_MODEL_ID,
            "device": "none",
            "reason": "已在 .env 中关闭 ENABLE_ROBERTA_DETECTOR=false",
        }
    deps_ok, dep_err = _deps_installed()
    local_dir = Path(config.ROBERTA_MODEL_DIR)
    has_local = _has_local_weights(local_dir)
    if _ROBERTA_SINGLETON["loaded"]:
        return {
            "enabled": True,
            "ready": True,
            "model_source": _ROBERTA_SINGLETON["model_source"],
            "device": _ROBERTA_SINGLETON["device"],
            "ai_label_idx": _ROBERTA_SINGLETON["ai_label_idx"],
            "reason": "chinese-roberta-wwm-ext 二分类语义检测头运行中",
        }
    if not deps_ok:
        return {
            "enabled": True,
            "ready": False,
            "model_source": str(local_dir) if has_local else config.ROBERTA_MODEL_ID,
            "device": "none",
            "reason": f"{dep_err}（安装 transformers + torch 并运行 scripts/setup_roberta.py 即可激活第二路）",
        }
    if _ROBERTA_SINGLETON["failed"]:
        return {
            "enabled": True,
            "ready": False,
            "model_source": _ROBERTA_SINGLETON["model_source"] or config.ROBERTA_MODEL_ID,
            "device": "none",
            "reason": _ROBERTA_SINGLETON["error"],
        }
    if not has_local and mode == "auto":
        return {
            "enabled": True,
            "ready": False,
            "model_source": config.ROBERTA_MODEL_ID,
            "device": "none",
            "reason": "未检测到本地权重目录 models/roberta-aigc-zh，运行 python scripts/setup_roberta.py 一键部署约 400MB 权重后自动激活",
        }
    return {
        "enabled": True,
        "ready": False,
        "model_source": str(local_dir) if has_local else config.ROBERTA_MODEL_ID,
        "device": "auto",
        "reason": "已就绪，将在首次检测时懒加载模型权重",
    }


# ---------- SQLite 持久化缓存（与 LLM 缓存隔离前缀，零重复推理） ----------
def _get_cache_conn() -> sqlite3.Connection:
    global _CACHE_DB_READY
    db_path = _CACHE_DB
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    if _CACHE_DB_READY != db_path:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detect_cache (
                k TEXT PRIMARY KEY,
                prob REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        conn.commit()
        _CACHE_DB_READY = db_path
    return conn


def _cache_key(model_source: str, text: str) -> str:
    raw = f"roberta_v1\x00{model_source}\x00{text.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_get(key: str) -> Optional[float]:
    with _CACHE_LOCK:
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = _get_cache_conn()
            row = conn.execute("SELECT prob FROM detect_cache WHERE k = ?", (key,)).fetchone()
            if row is not None:
                return float(row[0])
        except sqlite3.Error:
            pass
        finally:
            if conn is not None:
                conn.close()
    return None


def _cache_put(key: str, value: float) -> None:
    now = time.time()
    with _CACHE_LOCK:
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = _get_cache_conn()
            conn.execute(
                "INSERT OR REPLACE INTO detect_cache (k, prob, updated_at) VALUES (?, ?, ?)",
                (key, float(value), now),
            )
            cnt = conn.execute("SELECT COUNT(*) FROM detect_cache").fetchone()[0]
            if cnt > _CACHE_MAX:
                overflow = cnt - _CACHE_MAX
                conn.execute(
                    "DELETE FROM detect_cache WHERE k IN (SELECT k FROM detect_cache ORDER BY updated_at ASC LIMIT ?)",
                    (overflow,),
                )
            conn.commit()
        except sqlite3.Error:
            pass
        finally:
            if conn is not None:
                conn.close()


def _infer_texts(texts: List[str]) -> List[float]:
    """使用已加载的 RoBERTa 二分类头批量推理（支持 512-token 重叠滑窗）。"""
    import torch

    tokenizer = _ROBERTA_SINGLETON["tokenizer"]
    model = _ROBERTA_SINGLETON["model"]
    device = _ROBERTA_SINGLETON["device"]
    ai_idx = _ROBERTA_SINGLETON["ai_label_idx"]

    max_len = max(64, int(config.ROBERTA_MAX_LENGTH))
    stride = max(0, int(config.ROBERTA_STRIDE))
    batch_size = max(1, int(config.ROBERTA_BATCH_SIZE))
    max_content = max_len - 2

    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 101
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 102
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    all_windows: List[List[int]] = []
    window_owners: List[int] = []

    for idx, txt in enumerate(texts):
        ids = tokenizer.encode(txt, add_special_tokens=False)
        chunks = _chunk_token_ids(ids, max_content_tokens=max_content, stride=stride)
        if not chunks:
            chunks = [[]]
        for ch in chunks:
            all_windows.append([cls_id] + ch + [sep_id])
            window_owners.append(idx)

    win_probs: List[float] = []
    with torch.no_grad():
        for start in range(0, len(all_windows), batch_size):
            batch = all_windows[start:start + batch_size]
            b_max = max(len(seq) for seq in batch)
            input_ids = []
            attn_mask = []
            for seq in batch:
                pad_len = b_max - len(seq)
                input_ids.append(seq + [pad_id] * pad_len)
                attn_mask.append([1] * len(seq) + [0] * pad_len)
            t_ids = torch.tensor(input_ids, dtype=torch.long, device=device)
            t_mask = torch.tensor(attn_mask, dtype=torch.long, device=device)
            logits = model(input_ids=t_ids, attention_mask=t_mask).logits
            probs = torch.softmax(logits, dim=-1)[:, ai_idx].detach().cpu().tolist()
            win_probs.extend(float(p) for p in probs)

    grouped: Dict[int, List[float]] = {i: [] for i in range(len(texts))}
    for owner, prob in zip(window_owners, win_probs):
        grouped[owner].append(prob)

    return [_aggregate_window_probs(grouped[i]) for i in range(len(texts))]


def assess_paragraphs_ai_risk(paragraphs: List[str]) -> Dict[int, float]:
    """批量对有效正文段落执行第二路 RoBERTa 语义分类，返回 {段落索引: 0.0~1.0}。"""
    if not paragraphs:
        return {}
    if not _ensure_loaded():
        return {}

    model_source = _ROBERTA_SINGLETON["model_source"]
    result: Dict[int, float] = {}
    pending: "OrderedDict[str, List[int]]" = OrderedDict()
    pending_text: Dict[str, str] = {}

    for i, p in enumerate(paragraphs):
        ck = _cache_key(model_source, p)
        cached = _cache_get(ck)
        if cached is not None:
            result[i] = cached
        else:
            pending.setdefault(ck, []).append(i)
            pending_text[ck] = p

    if pending:
        keys = list(pending.keys())
        try:
            probs = _infer_texts([pending_text[k] for k in keys])
        except Exception as e:
            logger.warning("RoBERTa 批量语义分类推理失败: %s", e)
            return result
        for ck, prob in zip(keys, probs):
            val = max(0.0, min(1.0, float(prob)))
            _cache_put(ck, val)
            for idx in pending[ck]:
                result[idx] = val

    return result
