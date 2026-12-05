# -*- coding: utf-8 -*-
"""三路融合商业级 AIGC 风险检测与可解释诊断引擎（v4.0 · 方案一 + 方案三融合架构）。

核心架构（三路解耦 + 协同融合，不依赖本地生成式小模型）：
- 第一路（方案一重构统计模型 + 可选 LLM 深度语义复核）：
  1. Noisy-OR 主导特征竞争机制：彻底打破原线性加权平均对「无显性套话纯 AI 正文段」的稀释效应；
  2. 反转 AI 提纲分点体与顿号三连并列极性：将「**模块名**：主要负责…」「A、B与C」由误奖人类标点反转为强 AI 提纲生成指纹；
  3. 突发度门控人类抵扣（Burstiness-Gated D_human）：普通数字/百分比/图表/引用仅在具备真实人类长短句波动时全额抵扣，封堵 AI 编造数据拿 -42% 免死金牌的漏洞；
  4. 全篇低方差一致性上浮（Document Homogeneity Boost）：取消 <16% 底噪七折压缩，当长文大面积缺乏高突发度人类段落或充斥提纲分点体时执行篇章级上浮校准。
- 第二路（方案三语义分类路 · 可选插件）：
  接收 `roberta_scorer`（加载在中文人类论文与主流国产大模型语料上微调的 `chinese-roberta-wwm-ext` 二分类检测头，约 400MB），直接输出语义层面的 AI 置信概率，与第一路执行高置信包络融合。
- 第三路（可解释诊断路）：
  保留并强化六维语言学特征（rhythm / perplexity / discourse / template / outline / human_discount），输出人类可读的逐段诊断病因与知网/维普/万方三平台差异化校准，直接前馈指导降 AI 改写。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Dict, List, Optional, Tuple

from .vocabulary_blacklist import (
    ABSTRACT_TAIL_NOUNS_ZH,
    AI_CLICHE_PATTERNS,
    AI_CONNECTOR_DENSITY_ZH,
    AI_EXPOSITORY_VERB_CHAINS_ZH,
    AI_HIGH_FREQ_WORDS,
    AI_MARKDOWN_BOLD_POINT_RE,
    AI_OUTLINE_POINT_RE,
    AI_STEALTH_SCHEMA_RULES,
    AI_STRONG_FINGERPRINT_ZH,
    AI_TEMPLATE_RULES,
    AI_TRIPLE_ENUM_ZH_RE,
    BODY_SECTION_HEADING_RE,
    CAPTION_LINE_RE,
    COVER_META_RE,
    EN_ABSTRACT_TAIL_RE,
    EN_CONNECTOR_WORDS,
    EN_FANCY_WORDS,
    EN_STRONG_FANCY_WORDS,
    FORMULA_LINE_RE,
    GENERIC_COPULA_VERBS_ZH,
    HUMAN_EMPIRICAL_PATTERNS,
    HUMAN_PRIMARY_ANCHOR_LABELS,
    REFERENCE_ITEM_RE,
    REFERENCE_SECTION_RE,
    SUBTITLE_LINE_RE,
    TITLE_HEADING_RE,
    TOC_LINE_RE,
)

try:
    import jieba
    _HAS_JIEBA = True
except Exception:  # pragma: no cover
    _HAS_JIEBA = False

TABLE_ROW_PREFIX = "【表格】"

# 中英文通用句界切分：覆盖中文句末标点、换行与英文句末标点（规避小数点与学术缩写）
_SENT_SPLIT_KEEP = re.compile(r"(?<=[。！？!?；;])|\n+|(?<=[^0-9\s]\.)(?=\s|$)")
_EN_ABBREV_END = re.compile(
    r"(?:^|[\s(\[])(?:Fig|Figs|Tab|Eq|Eqs|Ref|Refs|Sec|Vol|No|Dr|Prof|Mr|Ms|vs|al|etc|cf|approx|e\.g|i\.e|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec|[A-Z])\.$"
)
_CLAUSE_SPLIT = re.compile(r"[，,；;：:——]+|[。！？!?]+")
_WORD_FILTER = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9]+$")
_TITLE_HEAD_RE = TITLE_HEADING_RE
_SENTENCE_END_RE = re.compile(r"[。！？!?；;.]$")
_TRAILING_PUNCT_RE = re.compile(r"[。！？!?；;.”’\"')）\]】\s]+$")
_DOUBLE_DE_CHAIN_RE = re.compile(r"的[\u4e00-\u9fffA-Za-z0-9]{2,10}的[\u4e00-\u9fff]{2,8}")
_TRANSLATIONESE_RE = re.compile(
    r"(?:被广泛地?(?:应用于|认为是|视为)|在.{2,16}的帮助下|它(?:不仅)?(?:允许|使得|能够让)(?:我们|模型|系统)|作为一个(?:重要|关键|核心)的)"
)
_CONTRAST_MICRO_TURN_RE = re.compile(
    r"(?:[，,。；]\s*(?:但|不过|然而|却|只是|反之|相反)|(?:\bhowever\b|\bnevertheless\b|\byet\b|\bwhereas\b|\bin contrast\b))",
    re.IGNORECASE,
)

# 跨段句法起笔结构分类器（捕捉大模型连续多段使用同一句法框架起笔的宏观指纹）
_OPENING_FRAME_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("提纲分点框「标题：…」", AI_OUTLINE_POINT_RE),
    ("介词框「在…中/下」", re.compile(r"^在.{2,26}[中下内里][，,]")),
    ("依据框「基于/立足于/依托」", re.compile(r"^(?:基于|立足于?|依托|围绕|依据).{2,24}[，,]")),
    ("背景框「随着…」", re.compile(r"^随着.{2,24}[，,]")),
    ("目的框「为了/针对…」", re.compile(r"^(?:为了|针对|面向).{2,24}[，,]")),
    ("序列连接词起笔", re.compile(r"^(?:首先|其次|再次|最后|此外|与此同时|另外|进一步)[，,]")),
    ("英文介词短语起笔", re.compile(r"^(?:In|Under|With|Within|Across|Through|Despite)\s+[A-Za-z0-9\-\s]{3,35},")),
    ("英文不定式目的起笔", re.compile(r"^To\s+(?:address|mitigate|overcome|achieve|evaluate|verify|model)\s+", re.IGNORECASE)),
]

_ZH_STOP_STEMS = {
    "的", "了", "在", "是", "和", "与", "及", "或", "对", "将", "把", "被", "从", "向", "以", "为",
    "而", "且", "但", "却", "则", "即", "也", "都", "更", "最", "较", "很", "不", "无", "未", "有",
    "这", "那", "该", "其", "中", "上", "下", "内", "外", "前", "后", "间", "里", "之", "所", "等",
    "可以", "能够", "通过", "进行", "一个", "一种", "我们", "本文", "研究", "方法", "问题", "结果",
}
_EN_STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has", "had",
    "not", "but", "can", "may", "will", "into", "over", "under", "between", "across", "while", "when",
    "where", "which", "their", "there", "these", "those", "than", "then", "also", "more", "most", "such",
}


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _smoothstep(x: float, edge0: float, edge1: float) -> float:
    """C1 连续平滑递增映射 [edge0, edge1] -> [0.0, 1.0]，消除阶梯跳变。"""
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = _clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _noisy_or(channels: List[Tuple[float, float]]) -> float:
    """Noisy-OR 主导特征竞争融合：任一强 AI 信号即可推升风险，不被零套话维度线性稀释。"""
    prod = 1.0
    for weight, val in channels:
        prod *= 1.0 - _clip(weight * _clip(val), 0.0, 0.99)
    return _clip(1.0 - prod, 0.0, 0.99)


def split_bilingual_sentences(text: str) -> List[str]:
    """中英文通用分句（正确处理英文句号，不误切小数 3.14、Fig. 1、et al. 等学术缩写）。"""
    if not text or not text.strip():
        return []
    raw_parts = [p.strip() for p in _SENT_SPLIT_KEEP.split(text) if p and p.strip()]
    merged: List[str] = []
    for part in raw_parts:
        if merged and _EN_ABBREV_END.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _split_sentences(text: str) -> List[str]:
    return split_bilingual_sentences(text)


def _is_predominantly_zh(text: str) -> bool:
    zh = len(re.findall(r"[\u4e00-\u9fff]", text))
    en = len(re.findall(r"[A-Za-z]+", text))
    return zh >= en


def sentence_stats(text: str) -> Dict[str, float]:
    """句子长度统计：均值、标准差、变异系数（burstiness）及相邻句局部突发度。"""
    sents = _split_sentences(text)
    lengths = [len(s) for s in sents]
    if not lengths:
        return {
            "num_sentences": 0,
            "mean_len": 0.0,
            "std_len": 0.0,
            "burstiness": 0.0,
            "local_burstiness": 0.0,
        }
    n = len(lengths)
    mean = sum(lengths) / n
    variance = sum((l - mean) ** 2 for l in lengths) / n
    std = math.sqrt(variance)
    cv = (std / mean) if mean > 0 else 0.0

    if n >= 2:
        diffs = [
            abs(lengths[i + 1] - lengths[i]) / max(lengths[i + 1], lengths[i], 1)
            for i in range(n - 1)
        ]
        local_b = sum(diffs) / len(diffs)
    else:
        local_b = 0.0

    return {
        "num_sentences": n,
        "mean_len": round(mean, 2),
        "std_len": round(std, 2),
        "burstiness": round(cv, 3),
        "local_burstiness": round(local_b, 3),
    }


def _tokens(text: str) -> List[str]:
    """提取中文词（优先 jieba 分词）+ 英文单词作为 token。"""
    if _HAS_JIEBA:
        toks = [w.strip().lower() for w in jieba.cut(text) if w.strip() and _WORD_FILTER.match(w.strip())]
        if toks:
            return toks
    zh = re.findall(r"[\u4e00-\u9fff]", text)
    en = [w.lower() for w in re.findall(r"[A-Za-z]+", text)]
    return zh + en


def _mattr(toks: List[str], window: int = 50) -> float:
    """滑动窗口 TTR（MATTR），消除长文本导致的 TTR 系统性偏低问题。"""
    n = len(toks)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(toks)) / n
    counts = Counter(toks[:window])
    unique = len(counts)
    total = unique / window
    steps = n - window
    for i in range(steps):
        out_tok = toks[i]
        in_tok = toks[i + window]
        counts[out_tok] -= 1
        if counts[out_tok] == 0:
            del counts[out_tok]
            unique -= 1
        if in_tok not in counts or counts[in_tok] == 0:
            unique += 1
        counts[in_tok] += 1
        total += unique / window
    return total / (steps + 1)


def lexical_diversity(text: str) -> Dict[str, float]:
    """词汇丰富度：MATTR（消除长度偏差）与词级信息熵（entropy 代理）。"""
    toks = _tokens(text)
    if not toks:
        return {"num_tokens": 0, "ttr": 0.0, "entropy": 0.0}
    n = len(toks)
    counts = Counter(toks)
    ttr = _mattr(toks, window=50)
    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return {
        "num_tokens": n,
        "ttr": round(ttr, 4),
        "entropy": round(entropy, 4),
    }


def detect_ai_patterns(text: str) -> List[Dict[str, str]]:
    """命中强 AI 高频套话词、显性八股句式与隐蔽学术套路的清单。"""
    hits: List[Dict[str, str]] = []
    for w in AI_HIGH_FREQ_WORDS:
        if w in text:
            hits.append({"type": "高频词", "pattern": w})
    for label, pat, _ in AI_TEMPLATE_RULES:
        if re.search(pat, text, re.IGNORECASE):
            hits.append({"type": "八股句式", "pattern": pat, "label": label})
    for label, pat, _ in AI_STEALTH_SCHEMA_RULES:
        if re.search(pat, text, re.IGNORECASE):
            hits.append({"type": "隐蔽套路", "pattern": pat, "label": label})
    for w in EN_FANCY_WORDS:
        if re.search(rf"\b{re.escape(w)}\b", text, re.IGNORECASE):
            hits.append({"type": "英文Fancy词", "pattern": w})
    return hits


def is_reference_or_non_body(
    para: str,
    in_ref_section: bool = False,
    is_leading_pos: bool = False,
) -> Tuple[bool, str, bool]:
    """判断段落是否为标题、副标题、封面元数据、目录、题注、公式、表格或参考文献条目（商业检测均排除此类非正文内容）。

    返回 (should_exclude, exclude_reason, next_in_ref_section)。
    """
    s = (para or "").strip()
    if not s:
        return True, "空段", in_ref_section
    compact = re.sub(r"\s+", " ", s)
    if s.startswith(TABLE_ROW_PREFIX):
        return True, "数据表格", in_ref_section
    if TOC_LINE_RE.match(s):
        return True, "目录条目", in_ref_section
    if FORMULA_LINE_RE.match(s):
        return True, "独立公式", in_ref_section
    if REFERENCE_SECTION_RE.match(s):
        return True, "章节标题", True
    if len(compact) <= 65 and not _SENTENCE_END_RE.search(compact) and COVER_META_RE.match(compact):
        return True, "封面元数据", in_ref_section
    if len(compact) <= 55 and not _SENTENCE_END_RE.search(compact) and SUBTITLE_LINE_RE.match(compact):
        return True, "副标题", in_ref_section
    if len(s) <= 65 and not _SENTENCE_END_RE.search(s) and CAPTION_LINE_RE.match(s):
        return True, "图表题注", in_ref_section
    if len(s) <= 45 and not _SENTENCE_END_RE.search(s) and _TITLE_HEAD_RE.match(s):
        next_ref = False if (in_ref_section and BODY_SECTION_HEADING_RE.match(s)) else in_ref_section
        return True, "章节标题", next_ref
    if is_leading_pos and len(compact) <= 32 and not _SENTENCE_END_RE.search(compact) and "，" not in compact and "," not in compact:
        return True, "文章主标题", in_ref_section
    if len(s) <= 15:
        return True, "标题/短句", in_ref_section
    if in_ref_section or REFERENCE_ITEM_RE.match(s):
        return True, "参考文献条目", in_ref_section
    return False, "", in_ref_section


def risk_level_from_score(score: float) -> str:
    """对齐高校与期刊通行 AIGC 检测四级标准（0-20 轻度 / 20-40 中度 / 40-60 重度 / 60+ 高危）。"""
    if score >= 60.0:
        return "高危"
    if score >= 40.0:
        return "重度"
    if score >= 20.0:
        return "中度"
    return "轻度"


def paragraph_level_label(prob_pct: float) -> str:
    if prob_pct >= 70.0:
        return "重度疑似"
    if prob_pct >= 45.0:
        return "中度疑似"
    if prob_pct >= 25.0:
        return "轻度疑似"
    return "安全"


def _compute_perplexity_proxy(
    s: str,
    sents: List[str],
    clauses: List[str],
    toks: List[str],
    is_zh: bool,
) -> Tuple[float, Dict[str, float]]:
    """计算零样本低困惑度（Perplexity）与名物化收敛代理特征 S_perplexity。"""
    n_sents = len(sents)
    char_len = max(len(s), 1)

    # 1) 句尾抽象范畴名词同构收敛（兼容较长单句段，消除 AI 单句分点段漏检）
    tail_nom_hits = 0
    if n_sents >= 2:
        for st in sents:
            core = _TRAILING_PUNCT_RE.sub("", st.strip())
            if not core:
                continue
            if is_zh:
                if len(core) >= 8 and any(core.endswith(w) for w in ABSTRACT_TAIL_NOUNS_ZH):
                    tail_nom_hits += 1
            else:
                if len(core.split()) >= 8 and EN_ABSTRACT_TAIL_RE.search(core):
                    tail_nom_hits += 1
        tail_ratio = tail_nom_hits / n_sents
        tail_nom_risk = _smoothstep(tail_ratio, 0.42, 0.90)
    elif n_sents == 1 and char_len >= 34:
        core = _TRAILING_PUNCT_RE.sub("", sents[0].strip())
        if is_zh and any(core.endswith(w) for w in ABSTRACT_TAIL_NOUNS_ZH):
            tail_nom_risk = 0.45
        elif not is_zh and EN_ABSTRACT_TAIL_RE.search(core):
            tail_nom_risk = 0.42
        else:
            tail_nom_risk = 0.0
    else:
        tail_nom_risk = 0.0

    # 2) 长定语无标点修饰链堆叠
    if is_zh:
        if clauses:
            c_lens = [len(c) for c in clauses]
            mean_c = sum(c_lens) / len(c_lens)
            max_c = max(c_lens)
            span_risk = 0.60 * _smoothstep(mean_c, 15.0, 25.0) + 0.40 * _smoothstep(max_c, 23.0, 36.0)
        else:
            span_risk = _smoothstep(char_len, 26.0, 46.0)
        double_de_cnt = len(_DOUBLE_DE_CHAIN_RE.findall(s))
        de_chain_bonus = _smoothstep(double_de_cnt / max(char_len / 100.0, 0.8), 0.3, 2.2)
        mod_chain_risk = _clip(0.70 * span_risk + 0.30 * de_chain_bonus)
    else:
        if clauses:
            w_counts = [len(c.split()) for c in clauses if c.strip()]
            mean_w = (sum(w_counts) / len(w_counts)) if w_counts else 0.0
            max_w = max(w_counts) if w_counts else 0
            span_risk = 0.65 * _smoothstep(mean_w, 10.5, 20.5) + 0.35 * _smoothstep(max_w, 17.0, 29.0)
        else:
            span_risk = 0.2
        ing_tion_cnt = len(re.findall(r"\b[a-z]{5,}(?:ing|tion|sion|ity|ment)\b", s, re.IGNORECASE))
        total_w = max(len(s.split()), 1)
        nom_density = ing_tion_cnt / total_w
        mod_chain_risk = _clip(0.65 * span_risk + 0.35 * _smoothstep(nom_density, 0.14, 0.28))

    # 3) 局部实词词根复现与滑动窗口 MATTR
    mattr_val = _mattr(toks, window=32) if toks else 0.78
    mattr_risk = 1.0 - _smoothstep(mattr_val, 0.56, 0.84)

    if is_zh:
        content_toks = [t for t in toks if len(t) >= 2 and t not in _ZH_STOP_STEMS and not t.isdigit()]
        stems: List[str] = []
        for t in content_toks:
            if re.match(r"^[\u4e00-\u9fff]+$", t):
                stems.append(t[:2])
                if len(t) >= 4:
                    stems.append(t[-2:])
            else:
                stems.append(t)
    else:
        stems = [t[:6] for t in toks if len(t) >= 5 and t not in _EN_STOP_WORDS and t.isalpha()]

    stem_rep_only = 0.0
    if len(stems) >= 8:
        sc = Counter(stems)
        repeated = sum(c - 1 for c in sc.values() if c > 1)
        stem_rep_only = _smoothstep(repeated / len(stems), 0.10, 0.30)

    de_ratio = sum(s.count(ch) for ch in ("的", "了", "地")) / char_len
    particle_risk = _smoothstep(de_ratio, 0.068, 0.13) if is_zh else 0.0

    lexical_sub = _clip(0.42 * mattr_risk + 0.38 * stem_rep_only + 0.20 * particle_risk)
    s_perplexity = _clip(0.42 * tail_nom_risk + 0.36 * mod_chain_risk + 0.22 * lexical_sub)

    return s_perplexity, {
        "tail_nom_risk": round(tail_nom_risk, 3),
        "mod_chain_risk": round(mod_chain_risk, 3),
        "lexical_sub": round(lexical_sub, 3),
    }


def _detect_opening_frame(text: str) -> Optional[str]:
    """提取段落句首语法起笔框架，用于跨段落结构雷同检测。"""
    s = text.strip()
    for label, pat in _OPENING_FRAME_PATTERNS:
        if pat.search(s):
            return label
    if len(s) >= 6 and _is_predominantly_zh(s):
        return f"前缀:{s[:3]}"
    return None


def _fuse_signals(
    stat_p: float,
    roberta_p: Optional[float],
    llm_p: Optional[float],
    cnki_stat: float,
    vip_stat: float,
    wf_stat: float,
) -> Tuple[float, float, float, float]:
    """三路包络融合（防止任一强信号被另一弱检测路算术平均腰斩）。

    - 有 RoBERTa（第二路）+ LLM：0.48*RoBERTa + 0.27*LLM + 0.25*统计，加高置信上包络；
    - 仅 RoBERTa（第二路）+ 统计（第一路）：0.62*RoBERTa + 0.38*统计，加高置信上包络；
    - 仅 LLM + 统计（方案一双路）：0.55*LLM + 0.45*统计，高置信时向高风险侧靠拢避免同源低估稀释。
    """
    r_p = _clip(roberta_p, 0.0, 1.0) if roberta_p is not None else None
    l_p = _clip(llm_p, 0.0, 1.0) if llm_p is not None else None

    def _blend_one(base_s: float, r_scale: float = 1.0, l_scale: float = 1.0) -> float:
        rp = _clip(r_p * r_scale, 0.0, 0.99) if r_p is not None else None
        lp = _clip(l_p * l_scale, 0.0, 0.99) if l_p is not None else None
        if rp is not None and lp is not None:
            lin = 0.48 * rp + 0.27 * lp + 0.25 * base_s
            hi = max(rp, lp, base_s)
            if hi >= 0.68:
                return _clip(max(lin, 0.74 * hi + 0.26 * ((rp + lp + base_s - hi) / 2.0)), 0.0, 0.99)
            return _clip(lin, 0.0, 0.99)
        if rp is not None:
            lin = 0.62 * rp + 0.38 * base_s
            hi, lo = max(rp, base_s), min(rp, base_s)
            if hi >= 0.68:
                return _clip(max(lin, 0.78 * hi + 0.22 * lo), 0.0, 0.99)
            return _clip(lin, 0.0, 0.99)
        if lp is not None:
            lin = 0.45 * base_s + 0.55 * lp
            hi, lo = max(base_s, lp), min(base_s, lp)
            # 仅在任一路达到高置信（>=0.72）时启用上包络，避免 stat=0% + llm=55% 被过度抬升
            if hi >= 0.72:
                return _clip(max(lin, 0.76 * hi + 0.24 * lo), 0.0, 0.99)
            return _clip(lin, 0.0, 0.99)
        return _clip(base_s, 0.0, 0.99)

    final_p = _blend_one(stat_p, 1.0, 1.0)
    cnki_p = _blend_one(cnki_stat, 1.05, 1.06)
    vip_p = _blend_one(vip_stat, 1.02, 1.0)
    wf_p = _blend_one(wf_stat, 0.88, 0.86)
    return final_p, min(0.99, cnki_p), min(0.98, vip_p), min(0.95, wf_p)


def score_paragraph(
    text: str,
    llm_prob: Optional[float] = None,
    roberta_prob: Optional[float] = None,
) -> Dict:
    """对单个有效正文段落执行方案一 Noisy-OR 统计模型 + 可选 RoBERTa/LLM 融合 + 可解释诊断。"""
    s = text.strip()
    char_len = len(s)
    if char_len == 0:
        return {
            "ai_prob": 0.0,
            "cnki_prob": 0.0,
            "vip_prob": 0.0,
            "wanfang_prob": 0.0,
            "level": "安全",
            "reasons": [],
            "human_anchors": [],
            "high_freq_hits": [],
            "template_hits": [],
            "features": {},
        }

    is_zh = _is_predominantly_zh(s)
    sents = _split_sentences(s)
    stats = sentence_stats(s)
    toks = _tokens(s)
    scale = max(char_len / 100.0, 0.75)

    # ---------- 1. 多尺度句法与分句节奏均匀度 S_rhythm（维普核心敏感项） ----------
    n_sents = stats["num_sentences"]
    if n_sents >= 3:
        cv_unif = 1.0 - _smoothstep(stats["burstiness"], 0.14, 0.53)
        adj_unif = 1.0 - _smoothstep(stats["local_burstiness"], 0.13, 0.47)
    elif n_sents == 2:
        # 2 句段在数学上 CV 天然偏小（如 31 字与 47 字的 CV 仅 0.205），放宽阈值防止误伤短实证段
        cv_unif = 1.0 - _smoothstep(stats["burstiness"], 0.08, 0.42)
        adj_unif = 1.0 - _smoothstep(stats["local_burstiness"], 0.10, 0.42)
    else:
        cv_unif = 0.26
        adj_unif = 0.26

    clauses = [c.strip() for c in _CLAUSE_SPLIT.split(s) if len(c.strip()) >= 2]
    if len(clauses) >= 4:
        c_lens = [len(c) for c in clauses]
        c_mean = sum(c_lens) / len(c_lens)
        c_std = math.sqrt(sum((l - c_mean) ** 2 for l in c_lens) / len(c_lens))
        c_cv = (c_std / c_mean) if c_mean > 0 else 0.0
        clause_unif = 1.0 - _smoothstep(c_cv, 0.18, 0.56)
    else:
        clause_unif = 0.24

    cadence_unif = 0.22
    if n_sents >= 3:
        sent_clause_cnts = [
            max(1, len([c for c in _CLAUSE_SPLIT.split(st) if len(c.strip()) >= 2]))
            for st in sents
        ]
        sc_mean = sum(sent_clause_cnts) / n_sents
        sc_std = math.sqrt(sum((c - sc_mean) ** 2 for c in sent_clause_cnts) / n_sents)
        sc_iso = (1.0 - _smoothstep(sc_std, 0.0, 0.95)) if sc_mean >= 1.9 else 0.15
        min_slen = min(len(st) for st in sents)
        no_breather = _smoothstep(min_slen, 28.0, 46.0) if is_zh else _smoothstep(min_slen, 85.0, 145.0)
        cadence_unif = 0.50 * sc_iso + 0.50 * no_breather

    s_rhythm = _clip(0.36 * cv_unif + 0.28 * adj_unif + 0.18 * clause_unif + 0.18 * cadence_unif)

    # ---------- 2. 零样本低困惑度与名物化堆叠代理 S_perplexity ----------
    s_perplexity, ppl_detail = _compute_perplexity_proxy(s, sents, clauses, toks, is_zh)
    s_lexical = _clip(0.55 * s_perplexity + 0.45 * ppl_detail["lexical_sub"])

    # ---------- 3. 篇章逻辑惯性与连接词密度 S_discourse（知网核心敏感项） ----------
    strong_zh_hits = [w for w in AI_STRONG_FINGERPRINT_ZH if w in s]
    strong_en_hits = [w for w in EN_STRONG_FANCY_WORDS if re.search(rf"\b{re.escape(w)}\b", s, re.IGNORECASE)]
    strong_count = sum(s.count(w) for w in strong_zh_hits) + len(strong_en_hits)

    tier2_count = sum(s.count(w) for w in AI_CONNECTOR_DENSITY_ZH if w in s)
    tier2_count += sum(
        len(re.findall(rf"\b{re.escape(w)}\b", s, re.IGNORECASE))
        for w in EN_CONNECTOR_WORDS
    )
    copula_count = sum(s.count(w) for w in GENERIC_COPULA_VERBS_ZH if w in s)

    excess_tier2 = max(0.0, tier2_count - 1.5) / scale
    excess_copula = max(0.0, copula_count - 2.0) / scale
    strong_density = strong_count / scale

    raw_disc = 0.74 * strong_density + 0.26 * excess_tier2 + 0.18 * excess_copula
    s_discourse = _smoothstep(raw_disc, 0.04, 1.32)

    # ---------- 4. 显性八股句式 + 隐蔽学术论证骨架 S_template ----------
    explicit_templates: List[str] = []
    explicit_tpl_weight = 0.0
    for label, pat, w in AI_TEMPLATE_RULES:
        if re.search(pat, s, re.IGNORECASE):
            explicit_templates.append(label)
            explicit_tpl_weight += w

    stealth_schemas: List[str] = []
    stealth_weight = 0.0
    for label, pat, w in AI_STEALTH_SCHEMA_RULES:
        if re.search(pat, s, re.IGNORECASE):
            stealth_schemas.append(label)
            stealth_weight += w

    has_translationese = bool(_TRANSLATIONESE_RE.search(s))

    opening_bonus = 0.0
    if n_sents >= 3:
        heads = [st[:2] for st in sents if len(st) >= 4]
        if heads:
            most_common_cnt = Counter(heads).most_common(1)[0][1]
            if most_common_cnt >= 3 or (n_sents >= 4 and most_common_cnt / n_sents >= 0.6):
                opening_bonus = 0.35
                explicit_templates.append("句首起笔雷同")

    matched_templates = list(dict.fromkeys(explicit_templates + stealth_schemas))
    s_explicit_tpl = _smoothstep(explicit_tpl_weight + opening_bonus, 0.0, 1.40)
    s_stealth_tpl = _smoothstep(stealth_weight, 0.0, 1.45)
    s_template = _smoothstep(explicit_tpl_weight + 0.88 * stealth_weight + opening_bonus, 0.0, 1.45)

    # ---------- 4.5 方案一新增：AI 提纲分点体 & 顿号三连并列 & 教材解释词链 S_outline ----------
    outline_signals: List[str] = []
    outline_raw = 0.0
    has_outline_head = bool(AI_OUTLINE_POINT_RE.search(s))
    has_md_bold_head = bool(AI_MARKDOWN_BOLD_POINT_RE.search(s))
    if has_outline_head:
        outline_raw += 0.62
        outline_signals.append("提纲分点定义体")
    if has_md_bold_head:
        outline_raw += 0.45
        if "提纲分点定义体" not in outline_signals:
            outline_signals.append("Markdown加粗分点体")

    triple_enum_hits = AI_TRIPLE_ENUM_ZH_RE.findall(s)
    if triple_enum_hits:
        # 1 处三连顿号给温和信号，>=2 处或与提纲体共现时构成强 AI 排比列举信号
        outline_raw += min(len(triple_enum_hits), 3) * (0.32 if (has_outline_head or len(triple_enum_hits) >= 2) else 0.16)
        if len(triple_enum_hits) >= 2 or has_outline_head:
            outline_signals.append("顿号三连工整并列")

    expository_hits = [w for w in AI_EXPOSITORY_VERB_CHAINS_ZH if w in s]
    if len(expository_hits) >= 2 or (expository_hits and (has_outline_head or triple_enum_hits)):
        outline_raw += min(len(expository_hits), 4) * 0.22
        outline_signals.append("教材式泛化解释词链")

    s_outline = _smoothstep(outline_raw, 0.18, 1.25)

    # ---------- 5. 句内标点层次缺失与零转折平铺度 S_flat（不再把顿号、分点冒号误当人类加分项！） ----------
    # 剔除「、」与提纲分点首部冒号，保留真正体现人类思维插入与思辨转折的标点
    colon_cnt = s.count("：") + s.count(":")
    effective_colons = max(0, colon_cnt - (1 if (has_outline_head or has_md_bold_head) else 0))
    rich_punct = sum(s.count(p) for p in ("（", "）", "(", ")", "；", ";", "“", "”", "\"", "[", "？", "?")) + effective_colons
    contrast_turns = len(_CONTRAST_MICRO_TURN_RE.findall(s))
    rich_density = (rich_punct + 1.0 * contrast_turns) / scale
    s_flat = 1.0 - _smoothstep(rich_density, 0.22, 2.70)

    # ---------- 6. 方案一升级：突发度门控全学科人类实证抵扣 D_human（封堵 AI 编数据免死金牌） ----------
    anchor_labels: List[str] = []
    primary_anchor_weight = 0.0
    generic_anchor_weight = 0.0
    for label, pat, w in HUMAN_EMPIRICAL_PATTERNS:
        found = re.findall(pat, s)
        if found:
            anchor_labels.append(label)
            contrib = min(len(found), 4) * w
            if label in HUMAN_PRIMARY_ANCHOR_LABELS:
                primary_anchor_weight += contrib
            else:
                generic_anchor_weight += contrib

    # 突发度与非套路门控：3句及以上呈强句法工整，或命中提纲/套路/强套话时，常规数字/引用（AI 极易编造）抵扣大幅衰减
    is_structurally_ai = (
        (n_sents >= 3 and s_rhythm >= 0.56)
        or (s_template >= 0.35)
        or (s_outline >= 0.35)
        or (strong_count >= 1)
    )
    if is_structurally_ai:
        # AI 编数据场景：仅保留强一手锚点（统计检验/史料/反例）的部分权重，常规数字/引用封顶至 22%
        effective_anchor_w = 0.65 * primary_anchor_weight + 0.22 * generic_anchor_weight
        max_discount = 0.14 if (strong_count >= 2 or explicit_tpl_weight >= 1.2 or s_outline >= 0.55) else 0.22
    else:
        effective_anchor_w = primary_anchor_weight + generic_anchor_weight
        max_discount = 0.42

    anchor_density = effective_anchor_w / scale
    d_human = max_discount * _smoothstep(anchor_density, 0.14, 2.55)

    # 短段落置信度平滑：若明确命中 AI 提纲分点体，不因字数 35~55 字而折损检出率
    alpha = _clip(char_len / 55.0, 0.35, 1.0)
    if s_outline >= 0.40 and char_len >= 24:
        alpha = max(alpha, 0.86)

    # ---------- 方案一核心：Noisy-OR 主导特征竞争模型（替代线性加权稀释） ----------
    # 扣除低位自然基线噪声，保证纯人类自然段接近 0，同时单/双维度异常的纯 AI 正文段直冲高风险区
    rhythm_excess = _smoothstep(s_rhythm, 0.30, 0.90)
    ppl_excess = _smoothstep(s_perplexity, 0.16, 0.78)
    flat_excess = _smoothstep(s_flat, 0.45, 0.96)

    stat_raw = _noisy_or([
        (0.50, rhythm_excess),
        (0.56, ppl_excess),
        (0.68, s_outline),
        (0.80, s_discourse),
        (0.84, s_template),
        (0.18, flat_excess),
    ])
    # 无任何一手实证锚点的纯抽象匀质长段落，附加知网式虚浮学术腔增幅
    ungrounded_boost = (
        0.08 * _smoothstep(s_perplexity, 0.42, 0.80) * _smoothstep(s_rhythm, 0.45, 0.85)
        if (primary_anchor_weight + generic_anchor_weight) == 0.0 and char_len >= 85
        else 0.0
    )
    stat_prob = _clip(alpha * _clip(stat_raw + ungrounded_boost, 0.0, 0.98) * (1.0 - d_human), 0.0, 0.98)

    # ---------- 三大商业平台差异化 Noisy-OR 估值 ----------
    # 1) 知网 CNKI：重语义闭环骨架、提纲同构、篇章惯性与无引证抽象堆砌
    cnki_raw = _noisy_or([
        (0.42, rhythm_excess),
        (0.58, ppl_excess),
        (0.72, s_outline),
        (0.84, s_discourse),
        (0.88, s_template),
        (0.16, flat_excess),
    ]) + 1.2 * ungrounded_boost
    cnki_stat = _clip(alpha * _clip(cnki_raw, 0.0, 0.99) * 1.05 * (1.0 - 0.88 * d_human), 0.0, 0.99)

    # 2) 维普 VIP 4.0：对句法突发度缺失与低困惑名物化词链极度敏感
    vip_raw = _noisy_or([
        (0.66, rhythm_excess),
        (0.64, ppl_excess),
        (0.62, s_outline),
        (0.72, s_discourse),
        (0.76, s_template),
        (0.18, flat_excess),
    ]) + 0.8 * ungrounded_boost
    vip_stat = _clip(alpha * _clip(vip_raw, 0.0, 0.98) * 1.03 * (1.0 - 0.92 * d_human), 0.0, 0.98)

    # 3) 万方“文察”：重显性八股模板、强套话、提纲分点与中英翻译腔
    wf_tpl = _clip(0.82 * s_explicit_tpl + 0.45 * s_stealth_tpl + (0.28 if has_translationese else 0.0))
    wf_disc = _smoothstep(strong_density + (0.55 if has_translationese else 0.0), 0.06, 1.38)
    wf_raw = _noisy_or([
        (0.32, rhythm_excess),
        (0.38, ppl_excess),
        (0.56, s_outline),
        (0.76, wf_disc),
        (0.80, wf_tpl),
        (0.12, flat_excess),
    ])
    wf_stat = _clip(alpha * _clip(wf_raw, 0.0, 0.95) * 0.88 * (1.0 - d_human), 0.0, 0.95)

    # ---------- 三路融合（方案一统计路 + 方案三 RoBERTa 语义分类路 + 可选 LLM 语义复核） ----------
    final_prob, cnki_prob, vip_prob, wanfang_prob = _fuse_signals(
        stat_prob, roberta_prob, llm_prob, cnki_stat, vip_stat, wf_stat
    )
    ai_pct = round(final_prob * 100.0, 1)

    # ---------- 第三路：可解释诊断路（指导后续人工或大模型精准降 AI） ----------
    reasons: List[str] = []
    if strong_zh_hits or strong_en_hits:
        sample_words = (strong_zh_hits + strong_en_hits)[:3]
        reasons.append(f"含典型AI套话（{'、'.join(sample_words)}）")
    if explicit_templates:
        reasons.append(f"命中八股句式模板（{'、'.join(dict.fromkeys(explicit_templates))}）")
    if stealth_schemas:
        reasons.append(f"命中大模型论证套路（{'、'.join(dict.fromkeys(stealth_schemas[:3]))}）")
    if outline_signals:
        reasons.append(f"呈AI提纲分点/列举结构（{'、'.join(dict.fromkeys(outline_signals[:3]))}）")
    if excess_tier2 > 0.55 or excess_copula > 0.75:
        reasons.append("逻辑过渡词或泛化虚化动词密度偏高")
    if ppl_detail["tail_nom_risk"] >= 0.45:
        reasons.append("多句句尾收敛于抽象双音节范畴词（低困惑度名物化指纹）")
    elif ppl_detail["mod_chain_risk"] >= 0.52:
        reasons.append("长定语无标点修饰链密集（低困惑度平滑句法）")
    if n_sents >= 2 and s_rhythm >= 0.56:
        reasons.append("句长与分句节奏过于工整均匀（突发度偏低）")
    if s_lexical >= 0.52 and "词链" not in "".join(reasons):
        reasons.append("局部词根复现密集或词汇可预测性偏高")
    if anchor_labels and d_human >= 0.08:
        reasons.append(f"含人类实证/史料锚点已抵扣风险（{'、'.join(anchor_labels[:2])}）")
    if roberta_prob is not None:
        reasons.append(f"RoBERTa语义分类置信度（{round(_clip(roberta_prob) * 100)}%）")
    if llm_prob is not None:
        reasons.append(f"已融合大模型语义复核（{round(_clip(llm_prob) * 100)}%）")

    out = {
        "ai_prob": ai_pct,
        "cnki_prob": round(cnki_prob * 100.0, 1),
        "vip_prob": round(vip_prob * 100.0, 1),
        "wanfang_prob": round(wanfang_prob * 100.0, 1),
        "level": paragraph_level_label(ai_pct),
        "reasons": reasons,
        "human_anchors": anchor_labels,
        "high_freq_hits": strong_zh_hits + strong_en_hits,
        "template_hits": list(dict.fromkeys(matched_templates + outline_signals)),
        "features": {
            "rhythm": round(s_rhythm, 3),
            "perplexity": round(s_perplexity, 3),
            "discourse": round(s_discourse, 3),
            "template": round(s_template, 3),
            "outline": round(s_outline, 3),
            "lexical": round(s_lexical, 3),
            "flat": round(s_flat, 3),
            "human_discount": round(d_human, 3),
        },
    }
    if roberta_prob is not None:
        out["roberta_prob"] = round(_clip(roberta_prob) * 100.0, 1)
    if llm_prob is not None:
        out["llm_prob"] = round(_clip(llm_prob) * 100.0, 1)
    return out


def _commercial_char_weight(prob_pct: float) -> float:
    """商业平台疑似字符贡献度校准（方案一修复：彻底移除 <16% 的 0.72 折减压缩）。

    - <25%：保持 1:1 真实线性映射，杜绝将 16% 压缩成 11.5%；
    - 25%~65%：平滑向商业疑似段落占比过渡；
    - >=65%：高危段按商业标红口径收敛至 99%。
    """
    p = _clip(prob_pct / 100.0, 0.0, 1.0)
    if p < 0.25:
        return p * 100.0
    if p <= 0.65:
        t = (p - 0.25) / 0.40
        mapped = 0.25 + t * (0.72 - 0.25)
        return mapped * 100.0
    t = (p - 0.65) / 0.35
    mapped = 0.72 + t * (0.99 - 0.72)
    return min(99.0, mapped * 100.0)


def analyze_paragraphs(
    paragraphs: List[str],
    llm_scorer: Optional[Callable[[List[str]], Dict[int, float]]] = None,
    roberta_scorer: Optional[Callable[[List[str]], Dict[int, float]]] = None,
) -> Dict:
    """三路融合段落级扫描与全文有效字数加权汇总。

    - 第一路：方案一重构统计模型 + 可选 LLM 深度语义复核（llm_scorer）
    - 第二路：方案三 chinese-roberta-wwm-ext 二分类语义检测头（roberta_scorer）
    - 第三路：六维可解释诊断路（reasons + features，指导降 AI 改写）
    """
    cleaned = [p.strip() for p in paragraphs if p and p.strip()]
    if not cleaned:
        return {
            "score": 0.0,
            "level": "轻度",
            "platform_estimates": {"cnki": 0.0, "vip": 0.0, "wanfang": 0.0},
            "burstiness": 0.0,
            "entropy": 0.0,
            "ttr": 0.0,
            "num_sentences": 0,
            "num_tokens": 0,
            "total_chars": 0,
            "effective_chars": 0,
            "suspect_paragraph_count": 0,
            "high_freq_hits": [],
            "cliche_hits": [],
            "notes": ["未检测到有效正文内容"],
            "deep_detect_used": False,
            "deep_detect_missing_count": 0,
            "roberta_used": False,
            "roberta_missing_count": 0,
            "fusion_architecture": "本地六维可解释统计",
            "paragraphs": [],
        }

    # 第一遍：识别标题、目录、题注、公式、表格、参考文献等非检测区域
    meta_flags: List[Tuple[bool, str]] = []
    in_ref = False
    active_indices: List[int] = []
    active_texts: List[str] = []

    for idx, p in enumerate(cleaned):
        excluded, reason, in_ref = is_reference_or_non_body(p, in_ref, is_leading_pos=(idx < 3))
        meta_flags.append((excluded, reason))
        if not excluded:
            active_indices.append(idx)
            active_texts.append(p)

    if not active_texts and cleaned:
        for idx, p in enumerate(cleaned):
            if not p.startswith(TABLE_ROW_PREFIX):
                meta_flags[idx] = (False, "")
                active_indices.append(idx)
                active_texts.append(p)

    # 第二路（语义分类路）：批量调用 chinese-roberta-wwm-ext 二分类检测头
    roberta_scores_by_active: Dict[int, float] = {}
    roberta_used = False
    roberta_missing_cnt = 0
    if roberta_scorer is not None and active_texts:
        try:
            roberta_scores_by_active = roberta_scorer(active_texts) or {}
            roberta_used = bool(roberta_scores_by_active)
            roberta_missing_cnt = max(0, len(active_texts) - len(roberta_scores_by_active))
        except Exception:
            roberta_scores_by_active = {}
            roberta_missing_cnt = len(active_texts)

    # 第一路增强（可选）：批量调用大模型上下文语义复核
    llm_scores_by_active: Dict[int, float] = {}
    deep_used = False
    deep_missing_cnt = 0
    if llm_scorer is not None and active_texts:
        try:
            llm_scores_by_active = llm_scorer(active_texts) or {}
            deep_used = bool(llm_scores_by_active)
            deep_missing_cnt = max(0, len(active_texts) - len(llm_scores_by_active))
        except Exception:
            llm_scores_by_active = {}
            deep_missing_cnt = len(active_texts)

    # 先计算所有有效段落的单段原始结果
    active_raw_results: List[Dict] = []
    for pos, p_txt in enumerate(active_texts):
        llm_p = llm_scores_by_active.get(pos)
        rob_p = roberta_scores_by_active.get(pos)
        active_raw_results.append(score_paragraph(p_txt, llm_prob=llm_p, roberta_prob=rob_p))

    # ---------- 跨段落宏观篇章特征（方案一：全篇低方差一致性上浮 + 起笔框架克隆） ----------
    cross_opening_penalty = 0.0
    cloned_frame_label = ""
    if len(active_texts) >= 3:
        frames = [f for f in (_detect_opening_frame(t) for t in active_texts) if f]
        if frames:
            top_frame, top_cnt = Counter(frames).most_common(1)[0]
            if top_cnt >= 3 and top_cnt / len(active_texts) >= 0.45:
                cross_opening_penalty = 5.5
                cloned_frame_label = top_frame

    macro_uniform_penalty = 0.0
    if len(active_texts) >= 4:
        p_lens = [len(t) for t in active_texts]
        p_mean = sum(p_lens) / len(p_lens)
        p_cv = (math.sqrt(sum((l - p_mean) ** 2 for l in p_lens) / len(p_lens)) / p_mean) if p_mean > 0 else 1.0
        s_cnts = [max(1, len(_split_sentences(t))) for t in active_texts]
        sc_mean = sum(s_cnts) / len(s_cnts)
        sc_std = math.sqrt(sum((c - sc_mean) ** 2 for c in s_cnts) / len(s_cnts))
        if p_mean >= 75 and p_cv < 0.20 and sc_std <= 0.65:
            macro_uniform_penalty = 4.5

    # 方案一新增：全篇低方差一致性上浮（Document Homogeneity Boost）
    # 当长文（>=4段）大面积缺乏人类高突发度自然段、或大面积呈现 AI 提纲分点扩写特征时，整体上浮校准
    doc_homogeneity_boost = 0.0
    outline_cluster_boost = 0.0
    if len(active_raw_results) >= 4:
        n_act = len(active_raw_results)
        ai_like_cnt = sum(
            1 for r in active_raw_results
            if (
                r["features"].get("rhythm", 0.0) >= 0.46
                or r["features"].get("outline", 0.0) >= 0.30
                or r["features"].get("perplexity", 0.0) >= 0.38
                or r["features"].get("template", 0.0) >= 0.35
                or r.get("roberta_prob", 0.0) >= 50.0
            )
        )
        human_outlier_cnt = sum(
            1 for r in active_raw_results
            if (
                r["features"].get("rhythm", 1.0) < 0.25
                and r["features"].get("template", 1.0) < 0.15
                and r["features"].get("outline", 1.0) < 0.15
                and r["features"].get("discourse", 1.0) < 0.15
                and r.get("roberta_prob", 0.0) < 40.0
            )
        )
        outline_cnt = sum(1 for r in active_raw_results if r["features"].get("outline", 0.0) >= 0.35)

        ai_like_ratio = ai_like_cnt / n_act
        human_outlier_ratio = human_outlier_cnt / n_act
        outline_ratio = outline_cnt / n_act

        if ai_like_ratio >= 0.62 and human_outlier_ratio <= 0.20:
            doc_homogeneity_boost = 11.5 * _smoothstep(ai_like_ratio, 0.58, 0.92) * (1.0 - _smoothstep(human_outlier_ratio, 0.0, 0.25))
        if outline_ratio >= 0.30:
            outline_cluster_boost = 7.5 * _smoothstep(outline_ratio, 0.25, 0.70)

    active_pos_map = {orig_idx: pos for pos, orig_idx in enumerate(active_indices)}

    para_reports: List[Dict] = []
    weighted_sum = 0.0
    cnki_sum = 0.0
    vip_sum = 0.0
    wanfang_sum = 0.0
    effective_chars = 0
    suspect_para_cnt = 0
    all_freq_hits: List[str] = []
    all_tpl_hits: List[str] = []

    for idx, p in enumerate(cleaned):
        excluded, ex_reason = meta_flags[idx]
        if excluded:
            para_reports.append({
                "index": idx + 1,
                "text": p,
                "chars": len(p),
                "excluded": True,
                "exclude_reason": ex_reason,
                "ai_prob": 0.0,
                "cnki_prob": 0.0,
                "vip_prob": 0.0,
                "wanfang_prob": 0.0,
                "level": "已排除",
                "reasons": [f"非正文检测区（{ex_reason}），不计入疑似率"],
            })
            continue

        pos = active_pos_map[idx]
        res = active_raw_results[pos]
        p_len = len(p)

        # 句群滑动窗口耦合：短中段落受紧邻高危段语境牵引
        window_shift = 0.0
        if len(active_raw_results) >= 2 and p_len < 240 and res["features"].get("human_discount", 0.0) < 0.20:
            neighbors = []
            if pos > 0:
                neighbors.append(active_raw_results[pos - 1]["ai_prob"])
            if pos + 1 < len(active_raw_results):
                neighbors.append(active_raw_results[pos + 1]["ai_prob"])
            if neighbors:
                nb_mean = sum(neighbors) / len(neighbors)
                window_shift = 0.14 * (nb_mean - res["ai_prob"])

        # 仅对未表现出强人类突发特征的段落施加篇章均质上浮，防止误伤偶发纯手工实证段
        para_is_strongly_human = (
            res["features"].get("rhythm", 1.0) < 0.22
            and res["features"].get("human_discount", 0.0) >= 0.20
            and res["features"].get("outline", 0.0) < 0.15
        )
        homo_add = 0.0 if para_is_strongly_human else (doc_homogeneity_boost + outline_cluster_boost)
        macro_pen = cross_opening_penalty + macro_uniform_penalty + homo_add

        ai_p = _clip((res["ai_prob"] + window_shift + macro_pen) / 100.0, 0.0, 0.99) * 100.0
        cnki_p = _clip((res["cnki_prob"] + window_shift + macro_pen * 1.15) / 100.0, 0.0, 0.99) * 100.0
        vip_p = _clip((res["vip_prob"] + window_shift + macro_pen * 1.05) / 100.0, 0.0, 0.98) * 100.0
        wf_p = _clip((res["wanfang_prob"] + window_shift * 0.65 + macro_pen * 0.72) / 100.0, 0.0, 0.95) * 100.0

        if ai_p >= 25.0:
            suspect_para_cnt += 1
        effective_chars += p_len

        if len(active_raw_results) >= 3:
            weighted_sum += _commercial_char_weight(ai_p) * p_len
            cnki_sum += _commercial_char_weight(cnki_p) * p_len
            vip_sum += _commercial_char_weight(vip_p) * p_len
            wanfang_sum += _commercial_char_weight(wf_p) * p_len
        else:
            weighted_sum += ai_p * p_len
            cnki_sum += cnki_p * p_len
            vip_sum += vip_p * p_len
            wanfang_sum += wf_p * p_len

        all_freq_hits.extend(res["high_freq_hits"])
        all_tpl_hits.extend(res["template_hits"])

        reasons = list(res["reasons"])
        if cross_opening_penalty > 0:
            reasons.append(f"多段落起笔句法框架雷同（{cloned_frame_label}）")
        if macro_uniform_penalty > 0:
            reasons.append("多段落字数与句数高度均质（提纲扩写特征）")
        if homo_add >= 5.0:
            reasons.append("全篇风格高度均质/提纲分点密集，触发篇章一致性上浮")

        entry = {
            "index": idx + 1,
            "text": p,
            "chars": p_len,
            "excluded": False,
            "exclude_reason": "",
            "ai_prob": round(ai_p, 1),
            "cnki_prob": round(cnki_p, 1),
            "vip_prob": round(vip_p, 1),
            "wanfang_prob": round(wf_p, 1),
            "level": paragraph_level_label(ai_p),
            "reasons": reasons or ["行文自然，未见明显AI生成指纹"],
            "features": res["features"],
        }
        if "roberta_prob" in res:
            entry["roberta_prob"] = res["roberta_prob"]
        if "llm_prob" in res:
            entry["llm_prob"] = res["llm_prob"]
        para_reports.append(entry)

    body_full = "\n".join(active_texts)
    global_stats = sentence_stats(body_full)
    global_div = lexical_diversity(body_full)

    if effective_chars > 0:
        score = round(weighted_sum / effective_chars, 1)
        cnki_est = round(cnki_sum / effective_chars, 1)
        vip_est = round(vip_sum / effective_chars, 1)
        wanfang_est = round(wanfang_sum / effective_chars, 1)
    else:
        score = cnki_est = vip_est = wanfang_est = 0.0

    level = risk_level_from_score(score)
    uniq_freq = list(dict.fromkeys(all_freq_hits))
    uniq_tpl = list(dict.fromkeys(all_tpl_hits))

    if roberta_used and deep_used:
        fusion_arch = "三路全开（RoBERTa语义分类 + 方案一统计/LLM复核 + 六维可解释诊断）"
    elif roberta_used:
        fusion_arch = "三路融合（RoBERTa语义分类 + 方案一统计 + 六维可解释诊断）"
    elif deep_used:
        fusion_arch = "双路融合（方案一统计 + LLM上下文语义复核 + 六维可解释诊断）"
    else:
        fusion_arch = "本地融合（方案一 Noisy-OR 统计 + 六维可解释诊断）"

    notes: List[str] = []
    if score < 20.0:
        notes.append("整体人类写作特征良好（处于多数高校 <20% 安全线内），无需强行大改")
    elif score < 40.0:
        notes.append(f"存在 {suspect_para_cnt} 个疑似段落，建议优先针对中/重度标色段落做降AI微调")
    else:
        notes.append(f"检出 {suspect_para_cnt} 个疑似段落，整体 AI 论证骨架、提纲结构或句法均质特征明显，建议使用「学术优化」或「仅降AI」重构")
    if uniq_freq:
        notes.append(f"检出强 AI 套话词：{'、'.join(uniq_freq[:5])}")
    if uniq_tpl:
        notes.append(f"检出句式/论证/提纲套路：{'、'.join(uniq_tpl[:4])}")
    if doc_homogeneity_boost >= 5.0 or outline_cluster_boost >= 3.0:
        notes.append("篇章级预警：全篇段落风格过于均质或大面积呈提纲分点扩写特征，已执行一致性上浮校准")
    if vip_est >= cnki_est + 4.0 and vip_est >= 30.0:
        notes.append("平台差异提示：维普估值明显偏高，主因是句长与分句节奏过于工整，需重点做长短句拆分（提升突发度）")
    elif cnki_est >= vip_est + 4.0 and cnki_est >= 30.0:
        notes.append("平台差异提示：知网估值偏高，主因是存在论证套路、提纲分点或高频过渡词惯性，需打破模板并补充具象细节")
    if roberta_used:
        notes.append("第二路已启用：已融合 chinese-roberta-wwm-ext 二分类语义检测头概率")
        if roberta_missing_cnt > 0:
            notes.append(f"注：RoBERTa 检测有 {roberta_missing_cnt} 段未返回，已自动回退第一路统计分")
    if deep_used:
        notes.append("已结合大模型上下文深度语义复核校准")
        if deep_missing_cnt > 0:
            notes.append(f"注：有 {deep_missing_cnt} 段大模型深度复核超时或未返回，已自动回退本地统计分")
    elif llm_scorer is not None and active_texts:
        notes.append(f"注：本次大模型深度语义复核全部 {deep_missing_cnt} 段未返回，已回退本地统计分")

    if score >= 20.0 and suspect_para_cnt < len(active_texts):
        safe_cnt = len(active_texts) - suspect_para_cnt
        if safe_cnt > 0:
            notes.append(f"另有 {safe_cnt} 个正文段落处于安全区（<25%），建议勾选「跳过低风险安全段」仅精准优化疑似段")

    return {
        "score": score,
        "level": level,
        "platform_estimates": {
            "cnki": cnki_est,
            "vip": vip_est,
            "wanfang": wanfang_est,
        },
        "burstiness": global_stats["burstiness"],
        "entropy": global_div["entropy"],
        "ttr": global_div["ttr"],
        "num_sentences": global_stats["num_sentences"],
        "num_tokens": global_div["num_tokens"],
        "total_chars": sum(len(p) for p in cleaned),
        "effective_chars": effective_chars,
        "suspect_paragraph_count": suspect_para_cnt,
        "high_freq_hits": uniq_freq,
        "cliche_hits": uniq_tpl,
        "notes": notes,
        "deep_detect_used": deep_used,
        "deep_detect_missing_count": deep_missing_cnt,
        "roberta_used": roberta_used,
        "roberta_missing_count": roberta_missing_cnt,
        "fusion_architecture": fusion_arch,
        "paragraphs": para_reports,
    }


def ai_risk_report(text: str) -> Dict:
    """整篇文本综合降AI检测报告（按自然段切分后调用段落级加权引擎）。"""
    paras = [p.strip() for p in re.split(r"(?:\r?\n)+", text or "") if p.strip()]
    return analyze_paragraphs(paras)
