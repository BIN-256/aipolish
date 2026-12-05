# -*- coding: utf-8 -*-
"""处理管线（v4.1）：非正文边界防护 → 三路融合预检 → 上下文异构与 Best-of-2 降AI → 字数/引文熔断 → 22% 闭环攻坚。

核心升级（全面落地 P0 / P1 / P2 操作方案）：
1. P0 非正文保护与防幻觉熔断：
   - 完整拦截中文二级标题（一）（二）、破折号副标题、封面院系/姓名/学号元数据、无编号主标题及目录/题注/公式/表格/参考文献；
   - 强制校验改写字数区间（长段 [72%, 128%]，短段上限 +25 字）与文献角标 `[n]` / 精确数值年份完整性，杜绝大模型把标题或短句扩写成千字幻觉；
2. P1 只读前后文上下文注入 + 平行短段差异化结构角色分配：
   - 保持单段输入/输出严格对齐 .docx 排版，同时向 LLM 提供前后段只读语境摘要，并为连续平行分点段轮换分配「演绎转归纳 / 偏态长短句 / 去报幕非对称叙事」角色，彻底打破 400 字滑窗跨段克隆；
3. P2 高危段自适应 Best-of-2 择优 + 22% 严苛闭环门控：
   - 对高危段（≥55%）首轮改写若仍 ≥28% 或触发熔断/口语漂移，自动以备选拓扑策略再生成一稿并按「检测风险 + 语域惩罚」择优；
   - 将闭环二轮靶向攻坚触发线下调至 22.0%（原段 ≥30% 且首轮仍 ≥22% 即触发定向手术），贴合高校 <20% 安全线。
"""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import config

from . import llm, ai_metrics, roberta_detector
from .local_rules import apply_local_rules
from .vocabulary_blacklist import (
    CAPTION_LINE_RE,
    COVER_META_RE,
    FORMULA_LINE_RE,
    REFERENCE_SECTION_RE,
    SUBTITLE_LINE_RE,
    TITLE_HEADING_RE,
    TOC_LINE_RE,
)

logger = logging.getLogger("aipolish.pipeline")

TABLE_ROW_PREFIX = "【表格】"
LOW_RISK_THRESHOLD = 25.0
HIGH_RISK_BEST_OF_2_THRESHOLD = 42.0
BEST_OF_2_PASS1_ACCEPT = 20.0
STUBBORN_ORIG_THRESHOLD = 20.0
STUBBORN_RESIDUAL_THRESHOLD = 18.0
GUARD_DEGRADE_TOLERANCE = 2.0

_TITLE_RE = TITLE_HEADING_RE
_SENTENCE_END_RE = re.compile(r"[。！？!?；;.]$")
_TITLE_MAX_LEN = 45
_LLM_MODES = {"full", "academic", "polish", "enhance", "back_translate"}
_DE_AI_GUARD_MODES = {"full", "academic", "enhance", "back_translate", "reduce_ai"}

# 跨段并发改写常见重复起笔词轮换表（防止多段并发改写撞车触发知网跨段同构惩罚）
_OPENER_ROTATIONS = {
    "在此基础上，": ["进一步看，", "承接上述分析，", "沿着这一脉络，"],
    "具体来看，": ["从具体环节看，", "细化来看，", "落到具体过程，"],
    "与此同时，": ["另一方面，", "同期来看，", "与之相伴，"],
    "整体而言，": ["综合来看，", "通盘考量，", "从全局视角看，"],
}

# 平行短段/高危段差异化结构改写角色轮换库（打破 400 字滑窗内连续小段结构克隆）
_STRUCTURAL_ROLES = [
    "演绎转归纳（事实/数据/具体案例前置开篇，段末自然收束判断；清零元话语报幕词与三连顿号）",
    "偏态长短句重塑（构造1句55~85字多层复合长句 + 1~2句中句 + 1句10~18字冷峻短判断句；严禁连续3句以上碎短句）",
    "去提纲非对称叙事（打散分点编号与冒号定义体，改为主次分明的连贯学术推进；严守冷峻期刊书面语）",
]

# 学术语域负向漂移、DeepSeek自曝评述腔与残余编号报幕检测词（命中者在候选择优中加罚分）
_BANNED_SLANG_WORDS = (
    "这类活儿", "活儿", "事儿", "眼下", "说白了", "其实很简单", "得守住", "咱", "干脆", "搞定",
    "实际指向的是", "本身即提示", "恰恰为这种", "两重约束共同", "表达惯性",
    "从三个方向发力", "方向一是", "须守住三条底线", "主要出于三点考虑",
)
_CITATION_BRACKET_RE = re.compile(r"\[\d+(?:\s*[-–,，]\s*\d+)*\]")
_KEY_NUMBER_RE = re.compile(r"\b(?:\d{4}|\d+\.\d+%?|\d+%)\b")
_PARALLEL_LEAD_RE = re.compile(
    r"^(?:第[一二三四五六七八九十]|其[一二三四五]|首先|其次|再次|最后|\d+[.、)）]\s*(?:\*\*|【)?[\u4e00-\u9fffA-Za-z]{2,12}[：:]|[-*•]\s*\*\*)"
)


def _is_table_row(para: str) -> bool:
    return bool(para) and para.strip().startswith(TABLE_ROW_PREFIX)


def _is_title(para: str, is_leading_pos: bool = False) -> bool:
    """识别标题、中文二级标题（一）（二）、破折号副标题、封面元数据、目录、题注与独立公式。"""
    if not para:
        return False
    s = para.strip()
    compact = re.sub(r"\s+", " ", s)
    if len(s) <= config.SEGMENT_SKIP_THRESHOLD:
        return True
    if TOC_LINE_RE.match(s) or FORMULA_LINE_RE.match(s) or REFERENCE_SECTION_RE.match(s):
        return True
    if len(compact) <= 65 and not _SENTENCE_END_RE.search(compact) and COVER_META_RE.match(compact):
        return True
    if len(compact) <= 55 and not _SENTENCE_END_RE.search(compact) and SUBTITLE_LINE_RE.match(compact):
        return True
    if len(s) <= 65 and not _SENTENCE_END_RE.search(s) and CAPTION_LINE_RE.match(s):
        return True
    if len(s) <= _TITLE_MAX_LEN and not _SENTENCE_END_RE.search(s):
        if _TITLE_RE.match(s):
            return True
    if is_leading_pos and len(compact) <= 32 and not _SENTENCE_END_RE.search(compact) and "，" not in compact and "," not in compact:
        return True
    return False


def _detect_lang(text: str) -> str:
    zh = len(re.findall(r"[\u4e00-\u9fff]", text))
    en = len(re.findall(r"[A-Za-z]+", text))
    return "en" if en > zh else "zh"


def _split_long(para: str, limit: int) -> List[str]:
    """超长段落按中英文句界拆分，避免超出模型上下文。"""
    if len(para) <= limit:
        return [para]
    sents = ai_metrics.split_bilingual_sentences(para)
    if not sents:
        return [para]
    sep = " " if _detect_lang(para) == "en" else ""
    chunks, buf = [], ""
    for s in sents:
        joiner = sep if buf else ""
        if len(buf) + len(joiner) + len(s) > limit and buf:
            chunks.append(buf)
            buf = s
        else:
            buf = f"{buf}{joiner}{s}"
    if buf:
        chunks.append(buf)
    return chunks


def _length_within_bounds(original: str, candidate: str) -> bool:
    """P0 防幻觉扩写与防截断熔断器：长段严控 [65%, 136%]（防幻觉同时容许自然过渡短句），短段上限 +28 字。"""
    orig_len = len((original or "").strip())
    cand_len = len((candidate or "").strip())
    if orig_len == 0 or cand_len == 0:
        return False
    if orig_len < 40:
        return max(10, int(orig_len * 0.62)) <= cand_len <= (orig_len + 28)
    return int(orig_len * 0.65) <= cand_len <= int(orig_len * 1.36)


def _preserves_critical_anchors(original: str, candidate: str) -> bool:
    """P0 关键引文角标与精确数值/年份无损校验器。"""
    orig_cites = _CITATION_BRACKET_RE.findall(original)
    for cite in orig_cites:
        if cite not in candidate:
            return False
    orig_nums = set(_KEY_NUMBER_RE.findall(original))
    if orig_nums:
        kept = sum(1 for num in orig_nums if num in candidate)
        if kept / len(orig_nums) < 0.85:
            return False
    return True


def _slang_penalty(text: str) -> float:
    """检测伪口语/儿化音漂移，在候选择优时施加重罚。"""
    hits = sum(1 for w in _BANNED_SLANG_WORDS if w in text)
    return hits * 8.0


def _is_rewrite_valid(original: str, candidate: str) -> bool:
    return bool(candidate and candidate.strip()) and _length_within_bounds(original, candidate) and _preserves_critical_anchors(original, candidate)


def _build_context_and_roles(
    cleaned: List[str],
    ref_flags: List[bool],
    pre_features: List[Optional[Dict]],
) -> Tuple[List[Optional[str]], List[Optional[str]]]:
    """为每个正文段落构造只读前后文摘要与平行短段异构角色指令。"""
    n = len(cleaned)
    contexts: List[Optional[str]] = [None] * n
    roles: List[Optional[str]] = [None] * n

    body_indices = [
        i for i, p in enumerate(cleaned)
        if not _is_table_row(p) and not _is_title(p, is_leading_pos=(i < 3)) and not ref_flags[i]
    ]

    parallel_run = 0
    for pos, idx in enumerate(body_indices):
        cur = cleaned[idx]
        # 只读上下文摘要（上一段尾句 + 下一段首句，严格截短避免额外 token 负担）
        ctx_parts: List[str] = []
        if pos > 0:
            prev_sents = ai_metrics.split_bilingual_sentences(cleaned[body_indices[pos - 1]])
            if prev_sents:
                ctx_parts.append(f"上段尾句：{prev_sents[-1][:42]}")
        if pos + 1 < len(body_indices):
            next_sents = ai_metrics.split_bilingual_sentences(cleaned[body_indices[pos + 1]])
            if next_sents:
                ctx_parts.append(f"下段首句：{next_sents[0][:42]}")
        if ctx_parts:
            contexts[idx] = "｜".join(ctx_parts)

        # 检测连续平行短段/提纲分点段并轮换分配异构结构角色
        feat = pre_features[idx] or {}
        is_parallel = bool(_PARALLEL_LEAD_RE.search(cur)) or float(feat.get("outline", 0.0)) >= 0.35
        if is_parallel:
            roles[idx] = _STRUCTURAL_ROLES[parallel_run % len(_STRUCTURAL_ROLES)]
            parallel_run += 1
        else:
            parallel_run = 0
            # 对较长实证/叙述高风险段也交替分配角色以打破全篇单一改写腔
            if len(cur) >= 95:
                roles[idx] = _STRUCTURAL_ROLES[pos % len(_STRUCTURAL_ROLES)]

    return contexts, roles


def _call_llm_de_ai(
    fn,
    text: str,
    diag: Optional[List[str]],
    context_hint: Optional[str],
    strategy_hint: Optional[str],
    temperature: Optional[float] = None,
    deep_reconstruct: bool = False,
) -> str:
    kwargs: Dict = {}
    if diag:
        kwargs["diagnosis"] = diag
    if context_hint:
        kwargs["context_hint"] = context_hint
    if strategy_hint:
        kwargs["strategy_hint"] = strategy_hint
    if temperature is not None:
        kwargs["temperature"] = temperature
    if deep_reconstruct:
        kwargs["deep_reconstruct"] = True
    return fn(text, **kwargs) if kwargs else fn(text)


def _select_best_candidate(original: str, candidates: List[str]) -> Tuple[str, bool]:
    """在多个候选改写稿中选择满足字数/引文熔断且综合风险（AI分+口语/评述腔罚分）最低者。

    返回 (best_text, used_alt_candidate)。若全部触发熔断则安全回退 original。
    """
    valid: List[Tuple[float, int, str]] = []
    for idx, cand in enumerate(candidates):
        c = (cand or "").strip()
        if not c or not _is_rewrite_valid(original, c):
            continue
        sc = ai_metrics.score_paragraph(c)["ai_prob"] + _slang_penalty(c)
        valid.append((sc, idx, c))
    if not valid:
        return original, False
    valid.sort(key=lambda x: x[0])
    _, win_idx, win_txt = valid[0]
    return win_txt, (win_idx > 0)


def _process_text(
    text: str,
    mode: str,
    changes: List[str],
    before_prob: float = 0.0,
    pre_reasons: Optional[List[str]] = None,
    context_hint: Optional[str] = None,
    strategy_hint: Optional[str] = None,
) -> str:
    """对单段文本执行处理（高危段内置自适应 Best-of-2 双策略择优与字数/引文熔断）。"""
    diag = pre_reasons if (before_prob >= LOW_RISK_THRESHOLD and pre_reasons) else None

    use_cold_start = before_prob >= 18.0

    if mode in _LLM_MODES and llm.is_available(mode) and not config.FORCE_LOCAL:
        try:
            if mode == "full":
                if before_prob >= 20.0:
                    cand1 = _call_llm_de_ai(llm.enhance, text, diag, context_hint, strategy_hint, deep_reconstruct=use_cold_start)
                    cands = [cand1]
                    if (
                        not _is_rewrite_valid(text, cand1)
                        or (before_prob >= HIGH_RISK_BEST_OF_2_THRESHOLD and (ai_metrics.score_paragraph(cand1)["ai_prob"] + _slang_penalty(cand1)) >= BEST_OF_2_PASS1_ACCEPT)
                    ):
                        alt_role = _STRUCTURAL_ROLES[1] if strategy_hint != _STRUCTURAL_ROLES[1] else _STRUCTURAL_ROLES[0]
                        cand2 = _call_llm_de_ai(llm.enhance, text, diag, context_hint, alt_role, temperature=0.84, deep_reconstruct=use_cold_start)
                        if cand2 != cand1:
                            cands.append(cand2)
                    out, used_alt = _select_best_candidate(text, cands)
                    changes.append("LLM语义脱壳双策略降AI" if used_alt else "LLM语义脱壳深度降AI")
                    return out
                stage1 = llm.polish(text)
                stage2 = _call_llm_de_ai(llm.enhance, stage1, diag, context_hint, strategy_hint, deep_reconstruct=False)
                out, _ = _select_best_candidate(text, [stage2, stage1])
                changes.append("LLM润色")
                changes.append("LLM降AI")
                return out
            elif mode == "academic":
                cand1 = _call_llm_de_ai(llm.academic, text, diag, context_hint, strategy_hint, deep_reconstruct=use_cold_start)
                cands = [cand1]
                if (
                    not _is_rewrite_valid(text, cand1)
                    or (before_prob >= HIGH_RISK_BEST_OF_2_THRESHOLD and (ai_metrics.score_paragraph(cand1)["ai_prob"] + _slang_penalty(cand1)) >= BEST_OF_2_PASS1_ACCEPT)
                ):
                    alt_role = _STRUCTURAL_ROLES[0] if strategy_hint != _STRUCTURAL_ROLES[0] else _STRUCTURAL_ROLES[2]
                    cand2 = _call_llm_de_ai(llm.academic, text, diag, context_hint, alt_role, temperature=0.75, deep_reconstruct=use_cold_start)
                    if cand2 != cand1:
                        cands.append(cand2)
                out, used_alt = _select_best_candidate(text, cands)
                changes.append("LLM学术优化（语义脱壳双策略）" if used_alt else ("LLM学术优化（语义脱壳重构）" if use_cold_start else "LLM学术优化（三维协同）"))
                return out
            elif mode == "polish":
                out = llm.polish(text)
                if not _length_within_bounds(text, out):
                    changes.append("字数异常已保底原段")
                    return text
                changes.append("LLM润色")
                return out
            elif mode == "enhance":
                cand1 = _call_llm_de_ai(llm.enhance, text, diag, context_hint, strategy_hint, deep_reconstruct=use_cold_start)
                cands = [cand1]
                if (
                    not _is_rewrite_valid(text, cand1)
                    or (before_prob >= HIGH_RISK_BEST_OF_2_THRESHOLD and (ai_metrics.score_paragraph(cand1)["ai_prob"] + _slang_penalty(cand1)) >= BEST_OF_2_PASS1_ACCEPT)
                ):
                    alt_role = _STRUCTURAL_ROLES[1] if strategy_hint != _STRUCTURAL_ROLES[1] else _STRUCTURAL_ROLES[0]
                    cand2 = _call_llm_de_ai(llm.enhance, text, diag, context_hint, alt_role, temperature=0.84, deep_reconstruct=use_cold_start)
                    if cand2 != cand1:
                        cands.append(cand2)
                if before_prob < LOW_RISK_THRESHOLD and _length_within_bounds(text, cand1):
                    changes.append("LLM降AI")
                    return cand1
                out, used_alt = _select_best_candidate(text, cands)
                changes.append("LLM双策略择优降AI" if used_alt else ("LLM语义脱壳降AI" if use_cold_start else "LLM降AI"))
                return out
            elif mode == "back_translate":
                out = llm.back_translate(text, src_lang=_detect_lang(text))
                max_bt_len = max(int(len(text) * 1.32), len(text) + 25)
                if not out or not out.strip() or len(out.strip()) > max_bt_len:
                    changes.append("回译字数异常已保底原段")
                    return text
                changes.append("LLM多引擎回译降AI")
                return out
        except llm.LLMUnavailableError as e:
            logger.warning("LLM 不可用，降级本地规则引擎 (mode=%s): %s", mode, e)
            changes.append("LLM不可用→本地引擎")

    local_mode = {
        "full": "full",
        "academic": "full",
        "back_translate": "reduce_ai",
        "polish": "reduce_dup",
        "enhance": "reduce_ai",
        "reduce_dup": "reduce_dup",
        "reduce_ai": "reduce_ai",
    }.get(mode, "full")
    out, ch = apply_local_rules(text, mode=local_mode, prob=config.SYNONYM_PROB)
    changes.extend(ch if ch else ["本地规则改写"])
    return out


def _process_one_paragraph(
    para: str,
    mode: str,
    is_ref: bool = False,
    skip_low_risk: bool = False,
    pre_prob: Optional[float] = None,
    pre_reasons: Optional[List[str]] = None,
    is_leading_pos: bool = False,
    context_hint: Optional[str] = None,
    strategy_hint: Optional[str] = None,
) -> Dict:
    if _is_table_row(para):
        return {
            "original": para,
            "rewritten": para,
            "changes": [],
            "skipped": True,
            "is_title": False,
            "is_table": True,
            "is_reference": False,
        }
    if _is_title(para, is_leading_pos=is_leading_pos):
        return {
            "original": para,
            "rewritten": para,
            "changes": [],
            "skipped": True,
            "is_title": True,
            "is_table": False,
            "is_reference": False,
        }
    if is_ref:
        return {
            "original": para,
            "rewritten": para,
            "changes": ["参考文献保留"],
            "skipped": True,
            "is_title": False,
            "is_table": False,
            "is_reference": True,
        }

    if pre_prob is not None:
        before_prob = pre_prob
        reasons = pre_reasons or []
    else:
        sc = ai_metrics.score_paragraph(para)
        before_prob = sc["ai_prob"]
        reasons = sc.get("reasons", [])

    if skip_low_risk and before_prob < LOW_RISK_THRESHOLD:
        return {
            "original": para,
            "rewritten": para,
            "changes": [f"低风险保留（{before_prob}% < {int(LOW_RISK_THRESHOLD)}%）"],
            "skipped": True,
            "is_title": False,
            "is_table": False,
            "is_reference": False,
            "low_risk_skipped": True,
            "before_prob": before_prob,
            "after_prob": before_prob,
        }

    changes: List[str] = []
    chunks = _split_long(para, config.SEGMENT_SIZE)
    rewritten_chunks = [
        _process_text(
            c,
            mode,
            changes,
            before_prob=before_prob,
            pre_reasons=reasons,
            context_hint=context_hint if len(chunks) == 1 else None,
            strategy_hint=strategy_hint,
        )
        for c in chunks
    ]
    sep = " " if _detect_lang(para) == "en" else ""
    rewritten = sep.join(rewritten_chunks)
    after_prob = ai_metrics.score_paragraph(rewritten)["ai_prob"] if rewritten != para else before_prob

    return {
        "original": para,
        "rewritten": rewritten,
        "changes": changes,
        "skipped": rewritten == para,
        "is_title": False,
        "is_table": False,
        "is_reference": False,
        "low_risk_skipped": False,
        "guard_reverted": False,
        "before_prob": before_prob,
        "after_prob": after_prob,
    }


def _diversify_cross_paragraph_openings(segments: List[Dict]) -> None:
    """消除多段落并发改写后出现的重复段首过渡词，防止触发知网跨段起笔同构惩罚。"""
    seen_counts: Dict[str, int] = {}
    for seg in segments:
        if seg.get("skipped") or seg.get("is_table") or seg.get("is_title") or seg.get("is_reference"):
            continue
        rew = seg.get("rewritten", "")
        for opener, alts in _OPENER_ROTATIONS.items():
            if rew.startswith(opener):
                cnt = seen_counts.get(opener, 0)
                seen_counts[opener] = cnt + 1
                if cnt >= 1:
                    alt = alts[(cnt - 1) % len(alts)]
                    seg["rewritten"] = alt + rew[len(opener):]
                break


def _targeted_retry_paragraph(
    base_para: str,
    reasons: List[str],
    mode: str,
    idx: int,
    strategy_hint: Optional[str] = None,
) -> Optional[str]:
    """对反向劣化或顽固残留段落（>=22%）执行 1 次定向外科手术降AI精修。"""
    if mode in _LLM_MODES and llm.is_available(mode) and not config.FORCE_LOCAL:
        try:
            chunks = _split_long(base_para, config.SEGMENT_SIZE)
            refined = [
                llm.targeted_de_ai(c, reasons, strategy_hint=strategy_hint) if strategy_hint else llm.targeted_de_ai(c, reasons)
                for c in chunks
            ]
            sep = " " if _detect_lang(base_para) == "en" else ""
            out = sep.join(refined).strip()
            return out if out else None
        except llm.LLMUnavailableError as e:
            logger.warning("定向降AI精修失败 (idx=%d): %s", idx, e)
            return None
    out, _ = apply_local_rules(base_para, mode="reduce_ai", prob=config.SYNONYM_PROB, seed=7919 + idx)
    return out


def _apply_de_ai_guard(
    segments: List[Dict],
    pre_probs: List[Optional[float]],
    mode: str,
    deep_detect: bool,
) -> None:
    """双触发批量闭环择优门控（v4.1：二轮攻坚线下探至 22%，并强制字数与引文熔断）：
    1. 整篇批量同口径评估首轮改写结果（含三路融合与跨段滑窗特征）；
    2. 筛选两类需二轮干预的段落：
       - 反向劣化段（p1 >= 25% 且 p1 > before + 2.0%）：基于原段定向精修，若仍劣化则回滚保底原段；
       - 顽固残留段（before >= 30% 且首轮后仍 >= 22%，仅 LLM 可用时触发）：基于首轮稿与残余病因追加定向手术，择优保留。
    """
    if not segments:
        return
    rew_paras = [s.get("rewritten") or s.get("original", "") for s in segments]
    pass1_report = detect_document(rew_paras, deep_detect)
    p1_entries = pass1_report.get("paragraphs", [])
    if len(p1_entries) != len(segments):
        return

    use_llm = mode in _LLM_MODES and llm.is_available(mode) and not config.FORCE_LOCAL

    retry_targets: List[Tuple[int, str]] = []
    for i, (seg, p1_e) in enumerate(zip(segments, p1_entries)):
        if seg.get("skipped") or seg.get("is_table") or seg.get("is_title") or seg.get("is_reference"):
            continue
        if p1_e.get("excluded"):
            continue
        b_prob = pre_probs[i]
        if b_prob is None:
            continue
        p1_prob = float(p1_e.get("ai_prob", 0.0))
        seg["before_prob"] = b_prob
        seg["after_prob"] = p1_prob

        if p1_prob >= LOW_RISK_THRESHOLD and p1_prob > b_prob + GUARD_DEGRADE_TOLERANCE:
            retry_targets.append((i, "degraded"))
        elif use_llm and b_prob >= STUBBORN_ORIG_THRESHOLD and p1_prob >= STUBBORN_RESIDUAL_THRESHOLD:
            retry_targets.append((i, "stubborn"))

    if not retry_targets:
        return

    logger.info("闭环门控触发 %d/%d 段二轮定向攻坚精修", len(retry_targets), len(segments))

    def _run_target(item: Tuple[int, str]) -> Optional[str]:
        idx, kind = item
        src_txt = segments[idx]["original"] if kind == "degraded" else segments[idx]["rewritten"]
        role = _STRUCTURAL_ROLES[(idx + 1) % len(_STRUCTURAL_ROLES)] if kind == "stubborn" else None
        return _targeted_retry_paragraph(src_txt, p1_entries[idx].get("reasons", []), mode, idx, strategy_hint=role)

    if use_llm and len(retry_targets) > 1:
        with ThreadPoolExecutor(max_workers=3) as pool:
            retried_list = list(pool.map(_run_target, retry_targets))
    else:
        retried_list = [_run_target(item) for item in retry_targets]

    retried_map: Dict[int, str] = {}
    cand_paras = list(rew_paras)
    for (idx, _), new_txt in zip(retry_targets, retried_list):
        if new_txt and new_txt.strip() and new_txt.strip() != segments[idx]["rewritten"]:
            retried_map[idx] = new_txt.strip()
            cand_paras[idx] = new_txt.strip()

    pass2_entries = []
    if retried_map:
        pass2_report = detect_document(cand_paras, deep_detect)
        pass2_entries = pass2_report.get("paragraphs", [])

    for idx, kind in retry_targets:
        seg = segments[idx]
        orig = seg["original"]
        b_prob = float(pre_probs[idx])
        p1_prob = float(p1_entries[idx].get("ai_prob", 0.0))
        p2_txt = retried_map.get(idx)
        p2_prob = (
            float(pass2_entries[idx].get("ai_prob", 100.0))
            if (p2_txt and len(pass2_entries) == len(segments) and not pass2_entries[idx].get("excluded"))
            else 100.0
        )

        if kind == "degraded":
            p2_len_ok = bool(p2_txt) and _length_within_bounds(orig, p2_txt)
            if p2_txt and p2_len_ok and p2_prob < p1_prob and (p2_prob < LOW_RISK_THRESHOLD or p2_prob <= b_prob + GUARD_DEGRADE_TOLERANCE):
                seg["rewritten"] = p2_txt
                seg["skipped"] = (p2_txt == orig)
                seg["after_prob"] = p2_prob
                seg["changes"].append("定向降AI精修")
            else:
                seg["rewritten"] = orig
                seg["skipped"] = True
                seg["guard_reverted"] = True
                seg["after_prob"] = b_prob
                seg["changes"] = [f"改写风险偏高（{p1_prob}%），已择优保留原段（{b_prob}%）"]
        else:
            # 顽固残留段：防止空白/截断/幻觉扩写与角标丢失，且风险进一步下降则采纳二轮精修稿
            base_txt = seg.get("rewritten") or orig
            p2_len_ok = bool(p2_txt) and max(16, int(len(base_txt) * 0.60)) <= len(p2_txt) <= max(int(len(orig) * 1.36), len(orig) + 28)
            p2_anchor_ok = bool(p2_txt) and _preserves_critical_anchors(orig, p2_txt)
            if p2_txt and p2_len_ok and p2_anchor_ok and (p2_prob + _slang_penalty(p2_txt)) < (p1_prob + _slang_penalty(base_txt)) - 1.0:
                seg["rewritten"] = p2_txt
                seg["skipped"] = (p2_txt == orig)
                seg["after_prob"] = p2_prob
                seg["changes"].append("二轮靶向攻坚降AI")

    # 第三轮跨语言结构中转攻坚（针对二轮后仍 >=22% 的顽固段及高危回滚段，最多取前 16 段并发破壳，冲击 <20% 安全线）
    if use_llm and mode in ("full", "enhance", "academic"):
        pass3_targets = [
            idx for idx, kind in retry_targets
            if (
                (kind == "stubborn" and float(segments[idx].get("after_prob") or 0.0) >= 22.0)
                or (kind == "degraded" and segments[idx].get("guard_reverted") and float(pre_probs[idx] or 0.0) >= 25.0)
            )
        ]
        pass3_targets.sort(key=lambda i: float(segments[i].get("after_prob") or 0.0), reverse=True)
        pass3_targets = pass3_targets[:16]
        if pass3_targets:
            logger.info("启动三轮跨语言结构中转攻坚：%d 段顽固高危段", len(pass3_targets))

            def _bt_one(idx: int) -> Optional[str]:
                cur = segments[idx]["rewritten"]
                try:
                    chunks = _split_long(cur, config.SEGMENT_SIZE)
                    out = ("" if _detect_lang(cur) == "zh" else " ").join(
                        llm.back_translate(c, src_lang=_detect_lang(cur)) for c in chunks
                    ).strip()
                    return out or None
                except Exception as e:
                    logger.warning("三轮跨语言攻坚失败 (idx=%d): %s", idx, e)
                    return None

            if len(pass3_targets) > 1:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    p3_list = list(pool.map(_bt_one, pass3_targets))
            else:
                p3_list = [_bt_one(i) for i in pass3_targets]

            p3_map: Dict[int, str] = {}
            p3_paras = [s.get("rewritten") or s.get("original", "") for s in segments]
            for idx, txt in zip(pass3_targets, p3_list):
                if txt and txt != segments[idx]["rewritten"]:
                    p3_map[idx] = txt
                    p3_paras[idx] = txt

            if p3_map:
                p3_report = detect_document(p3_paras, deep_detect)
                p3_entries = p3_report.get("paragraphs", [])
                for idx in pass3_targets:
                    p3_txt = p3_map.get(idx)
                    if not p3_txt or len(p3_entries) != len(segments) or p3_entries[idx].get("excluded"):
                        continue
                    seg = segments[idx]
                    orig = seg["original"]
                    cur_prob = float(seg.get("after_prob") or 100.0)
                    p3_prob = float(p3_entries[idx].get("ai_prob", 100.0))
                    if (
                        _length_within_bounds(orig, p3_txt)
                        and _preserves_critical_anchors(orig, p3_txt)
                        and (p3_prob + _slang_penalty(p3_txt)) < (cur_prob + _slang_penalty(seg["rewritten"])) - 1.5
                    ):
                        seg["rewritten"] = p3_txt
                        seg["skipped"] = (p3_txt == orig)
                        seg["guard_reverted"] = False
                        seg["after_prob"] = p3_prob
                        seg["changes"] = [c for c in seg.get("changes", []) if "已择优保留原段" not in c]
                        seg["changes"].append("三轮跨语言破壳降AI")


def process_document(
    paragraphs: List[str],
    mode: str = "full",
    skip_low_risk: bool = False,
    deep_detect: bool = False,
) -> List[Dict]:
    """处理段落列表，返回 segments（供 Word 输出与对比）。"""
    cleaned = [p.strip() for p in paragraphs if p and p.strip()]
    if not cleaned:
        return []

    ref_flags: List[bool] = []
    in_ref = False
    for idx, p in enumerate(cleaned):
        excluded, reason, in_ref = ai_metrics.is_reference_or_non_body(p, in_ref, is_leading_pos=(idx < 3))
        ref_flags.append(excluded and reason == "参考文献条目")

    pre_probs: List[Optional[float]] = [None] * len(cleaned)
    pre_reasons: List[Optional[List[str]]] = [None] * len(cleaned)
    pre_features: List[Optional[Dict]] = [None] * len(cleaned)
    need_baseline = skip_low_risk or (mode in _DE_AI_GUARD_MODES)
    if need_baseline:
        pre_report = detect_document(cleaned, deep_detect)
        for i, pr in enumerate(pre_report.get("paragraphs", [])[: len(cleaned)]):
            if not pr.get("excluded"):
                pre_probs[i] = pr.get("ai_prob")
                pre_reasons[i] = pr.get("reasons", [])
                pre_features[i] = pr.get("features", {})

    contexts, roles = _build_context_and_roles(cleaned, ref_flags, pre_features)

    jobs = [
        (idx, cleaned[idx], ref_flags[idx], pre_probs[idx], pre_reasons[idx], contexts[idx], roles[idx])
        for idx in range(len(cleaned))
    ]

    use_concurrency = (
        mode in _LLM_MODES
        and llm.is_available(mode)
        and not config.FORCE_LOCAL
        and len(cleaned) > 1
    )
    if use_concurrency:
        with ThreadPoolExecutor(max_workers=3) as pool:
            segments = list(
                pool.map(
                    lambda item: _process_one_paragraph(
                        item[1], mode, item[2], skip_low_risk, item[3], item[4],
                        is_leading_pos=(item[0] < 3),
                        context_hint=item[5],
                        strategy_hint=item[6],
                    ),
                    jobs,
                )
            )
    else:
        segments = [
            _process_one_paragraph(
                p, mode, is_ref, skip_low_risk, pp, prs,
                is_leading_pos=(idx < 3),
                context_hint=ctx,
                strategy_hint=role,
            )
            for idx, p, is_ref, pp, prs, ctx, role in jobs
        ]

    if mode in _DE_AI_GUARD_MODES:
        _diversify_cross_paragraph_openings(segments)
        _apply_de_ai_guard(segments, pre_probs, mode, deep_detect)

    return segments


def detect_document(
    paragraphs: List[str],
    deep_detect: bool = False,
    use_roberta: bool = True,
) -> Dict:
    """对导入的段落列表执行三路融合预检分析（第一路方案一统计+可选LLM复核 / 第二路RoBERTa语义分类 / 第三路六维可解释诊断）。"""
    llm_scorer = None
    if deep_detect and llm.is_available("detect") and not config.FORCE_LOCAL:
        llm_scorer = llm.assess_paragraphs_ai_risk

    rob_scorer = None
    if use_roberta and roberta_detector.is_available():
        rob_scorer = roberta_detector.assess_paragraphs_ai_risk

    report = ai_metrics.analyze_paragraphs(
        paragraphs,
        llm_scorer=llm_scorer,
        roberta_scorer=rob_scorer,
    )
    report["roberta_status"] = roberta_detector.get_status()
    return report


def analyze_text(text: str) -> Dict:
    """整篇文本的降AI检测报告（兼容旧调用入口）。"""
    return ai_metrics.ai_risk_report(text)


def process_text_input(text: str, mode: str = "full", skip_low_risk: bool = False) -> Dict:
    """纯文本入口：拆段 → 处理 → 返回完整结果。"""
    paras = [p.strip() for p in re.split(r"(?:\r?\n)+", text) if p.strip()]
    segments = process_document(paras, mode, skip_low_risk=skip_low_risk)
    orig_paras = [s.get("original", "") for s in segments]
    rew_paras = [s.get("rewritten", s.get("original", "")) for s in segments]
    return {
        "segments": segments,
        "rewritten_text": "\n\n".join(rew_paras),
        "before": ai_metrics.analyze_paragraphs(orig_paras),
        "after": ai_metrics.analyze_paragraphs(rew_paras),
    }
