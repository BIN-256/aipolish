"""配置加载：读取 .env 与默认值。

与原项目 .env 兼容，同时新增文档处理相关开关。
"""
import os
from pathlib import Path
from typing import Dict

BASE_DIR = Path(__file__).resolve().parent

try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except Exception:  # dotenv 未安装时静默降级
    pass


def _get(key: str, default: str = "") -> str:
    val = os.getenv(key, "").strip()
    return val if val else default


def _get_int(key: str, default: int) -> int:
    raw = _get(key, "")
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(key: str, default: float) -> float:
    raw = _get(key, "")
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def resolve_model_configs(
    polish_model: str,
    polish_api_key: str,
    polish_base_url: str,
    enhance_model: str,
    enhance_api_key: str,
    enhance_base_url: str,
) -> Dict[str, str]:
    """单组 Key 自动复用时，同步复用对应服务商的 BASE_URL 与 MODEL，避免跨服务商 401。"""
    if not polish_api_key and enhance_api_key:
        polish_api_key = enhance_api_key
        polish_base_url = enhance_base_url
        polish_model = enhance_model
    elif not enhance_api_key and polish_api_key:
        enhance_api_key = polish_api_key
        enhance_base_url = polish_base_url
        enhance_model = polish_model
    return {
        "POLISH_MODEL": polish_model,
        "POLISH_API_KEY": polish_api_key,
        "POLISH_BASE_URL": polish_base_url,
        "ENHANCE_MODEL": enhance_model,
        "ENHANCE_API_KEY": enhance_api_key,
        "ENHANCE_BASE_URL": enhance_base_url,
    }


# ---------- LLM 模型配置 ----------
_resolved = resolve_model_configs(
    polish_model=_get("POLISH_MODEL", "deepseek-chat"),
    polish_api_key=_get("POLISH_API_KEY"),
    polish_base_url=_get("POLISH_BASE_URL", "https://api.deepseek.com"),
    enhance_model=_get("ENHANCE_MODEL", "deepseek-chat"),
    enhance_api_key=_get("ENHANCE_API_KEY"),
    enhance_base_url=_get("ENHANCE_BASE_URL", "https://api.deepseek.com"),
)

POLISH_MODEL = _resolved["POLISH_MODEL"]
POLISH_API_KEY = _resolved["POLISH_API_KEY"]
POLISH_BASE_URL = _resolved["POLISH_BASE_URL"]

ENHANCE_MODEL = _resolved["ENHANCE_MODEL"]
ENHANCE_API_KEY = _resolved["ENHANCE_API_KEY"]
ENHANCE_BASE_URL = _resolved["ENHANCE_BASE_URL"]

# 压缩/回译模型（多引擎回译降AI时使用）
COMPRESSION_MODEL = _get("COMPRESSION_MODEL", "deepseek-chat")
COMPRESSION_API_KEY = _get("COMPRESSION_API_KEY")
COMPRESSION_BASE_URL = _get("COMPRESSION_BASE_URL", "https://api.siliconflow.cn/v1")

# ---------- 处理配置 ----------
# 分段长度（字符数）
SEGMENT_SIZE = _get_int("SEGMENT_SIZE", 1200)
# 少于该长度的段跳过（避免改标题/短句）
SEGMENT_SKIP_THRESHOLD = _get_int("SEGMENT_SKIP_THRESHOLD", 15)

# 默认处理模式：full / academic / polish / enhance / back_translate / reduce_dup / reduce_ai
DEFAULT_MODE = _get("DEFAULT_MODE", "full")

# 本地规则引擎开关：无 API Key 时自动启用；也可强制 local_only
FORCE_LOCAL = _get("FORCE_LOCAL", "false").lower() == "true"

# 同义词替换概率（钳制在 [0.0, 1.0]）
SYNONYM_PROB = max(0.0, min(1.0, _get_float("SYNONYM_PROB", 0.6)))

# ---------- 第二路：RoBERTa 中文 AIGC 语义二分类检测头配置（~400MB） ----------
# auto: 检测到本地权重或缓存且已安装 torch/transformers 时自动启用（不在请求时阻塞下载）
# true: 强制启用（若本地缺失则按 ROBERTA_MODEL_ID 拉取）
# false: 关闭第二路，仅运行第一路+第三路
ENABLE_ROBERTA_DETECTOR = _get("ENABLE_ROBERTA_DETECTOR", "auto").lower()
ROBERTA_MODEL_ID = _get("ROBERTA_MODEL_ID", "yuchuantian/AIGC_detector_zhv2")
ROBERTA_MODEL_DIR = Path(_get("ROBERTA_MODEL_DIR", str(BASE_DIR / "models" / "roberta-aigc-zh")))
ROBERTA_DEVICE = _get("ROBERTA_DEVICE", "auto").lower()
ROBERTA_MAX_LENGTH = _get_int("ROBERTA_MAX_LENGTH", 512)
ROBERTA_STRIDE = _get_int("ROBERTA_STRIDE", 256)
ROBERTA_BATCH_SIZE = _get_int("ROBERTA_BATCH_SIZE", 16)
HF_ENDPOINT = _get("HF_ENDPOINT", "")

# ---------- 数据库 ----------
DATABASE_URL = _get("DATABASE_URL", f"sqlite:///{BASE_DIR / 'ai_polish.db'}")

# ---------- 提示词目录 ----------
PROMPTS_DIR = BASE_DIR / "prompts"
