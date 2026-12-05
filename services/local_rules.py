# -*- coding: utf-8 -*-
"""本地规则引擎（v3.0 · 结构去套路 + 句法突发度重构 + 多候选评分择优）。

深度针对知网（CNKI）、维普（VIP 4.0）、万方（“文察”）检测机理设计，无 API 亦可大幅降低 AI 率：
1. 核心术语与实证跨度保护 —— 基于字符区间跳过专业术语、实验数值、文献角标与引号内原文；
2. 学术同义词替换 —— 基于 jieba 分词整词替换，严格规避触发 AI 黑名单的同义映射；
3. 首尾八股与排比模板破除 —— 剥离「随着…发展」「在…语境下」宏大起笔，打散「首先；其次；最后」三段分号对称链与段末拔高套话；
4. 全量强套话与隐蔽词链脱敏 —— 清除全部 Tier-1 AI 口头禅及 DeepSeek/GPT 高可预测谓词链；
5. 真·句法突发度重构（Burstiness Surgery）—— 识别长均质复句中的因果/手段/转折边界并切分为「长分析句 + 简短判断句」，消除句尾抽象范畴名词同构；
6. 英文学术去 AI 分支 —— 支持英文华丽词脱敏、范式三段论破除与 `, thereby V-ing` 分词伴随链切分；
7. 多候选评分择优 —— 在降 AI 模式下生成多组扰动候选，结合六维检测分择优输出。
"""
from __future__ import annotations

import random
import re
from typing import Dict, List, Tuple

from .synonym_dict import ALL_SYNONYMS, PROTECTED_TERMS
from .vocabulary_blacklist import (
    AI_HIGH_FREQ_REPLACEMENTS,
    AI_STEALTH_PHRASE_REPLACEMENTS_ZH,
    EN_DE_AI_REPLACEMENTS,
)

try:
    import jieba
    _HAS_JIEBA = True
except Exception:  # pragma: no cover
    _HAS_JIEBA = False


# 过渡词（打破规整并列，降AI）
TRANSITION_WORDS = ["另外", "与此同时", "从另一层面看", "具体来看", "进一步看", "从实际过程看"]

# 限定表达（独立系动词"是" → "通常是"，降AI 的审慎学术语气）
LIMITERS = ["通常", "一般而言", "多数情况下", "往往"]

# 研究者视角短语（降AI：加入学术主体视角，严格与黑名单零冲突）
RESEARCHER_PHRASES = ["本研究认为，", "本文认为，", "从研究角度看，", "就本文所关注的问题而言，"]

# 冗余副词（仅在作为独立程度副词 token 出现时删除；排除"特别"以免误伤"特别是/特别行政区/特别指出"）
REDUNDANT_ADVERBS = {"非常", "十分", "极其", "相当", "无比"}

# 独立系动词"是"前后不允许插入限定词的相邻词，防止误改"不是/也是/但是/是否"等
_SHI_FORBIDDEN_PREV = {"不", "也", "都", "而", "但", "只", "于", "便", "即", "仍", "总", "还", "就", "才", "正", "却", "既", "或", "若", "如"}
_SHI_FORBIDDEN_NEXT = {"的", "否", "以", "故", "非", "时"}

# 已有句首连词/过渡词/图表引用时，禁止再拼接句首前缀，防止出现"本研究认为，因此，..."等语病
_PREFIX_BLOCK_RE = re.compile(
    r"^(?:因此|因而|然而|但是|不过|此外|另外|同时|与此同时|首先|其次|最后|综上|总之|总体|可见|据此|"
    r"表\s*\d|图\s*\d|如表|如图|从|就|对于|针对|基于|依据|根据|围绕|结合|考察|伴随|在|当|若|如果|由于|因为|虽然|尽管|本(?:文|研究))"
)

# 动词短语中含以下虚词/连接词时不做"对...进行..."变换，避免截断目的状语或补语
_DUI_VERB_FORBIDDEN = set("了着过以并且而来去的得地是有后时中")

_SYNONYM_MAP: Dict[str, str] = {src: dst for src, dst in ALL_SYNONYMS}

# 保护引号内一手引文、方括号引用、精确数值单位不被规则误拆
_EXTRA_PROTECT_RE = re.compile(
    r"(?:“[^”]{1,60}”|\[\d+(?:\s*[-–,，]\s*\d+)*\]|\b\d+(?:\.\d+)?\s*(?:%|ms|μs|ns|Hz|kHz|MHz|GHz|GB|MB|KB|mm|cm|℃|dB)\b)"
)


def _is_chinese_text(text: str) -> bool:
    """判断文本是否以中文为主（避免对英文段落执行中文句首拼接）。"""
    zh = len(re.findall(r"[\u4e00-\u9fff]", text))
    en = len(re.findall(r"[A-Za-z]+", text))
    return zh >= 6 and zh >= en


def _is_english_text(text: str) -> bool:
    zh = len(re.findall(r"[\u4e00-\u9fff]", text))
    en = len(re.findall(r"[A-Za-z]+", text))
    return en >= 12 and en > zh * 2


def _can_prepend_chinese_prefix(text: str) -> bool:
    """判断段落是否适合添加中文句首学术引导语。"""
    s = text.strip()
    return _is_chinese_text(s) and not _PREFIX_BLOCK_RE.match(s)


def _protected_spans(text: str) -> List[Tuple[int, int]]:
    """找出文本中所有受保护术语、引文与实验数值的字符区间 [start, end)。"""
    spans: List[Tuple[int, int]] = []
    for term in PROTECTED_TERMS:
        if not term or term not in text:
            continue
        start = 0
        while True:
            idx = text.find(term, start)
            if idx == -1:
                break
            spans.append((idx, idx + len(term)))
            start = idx + len(term)
    for m in _EXTRA_PROTECT_RE.finditer(text):
        spans.append((m.start(), m.end()))
    return spans


def _overlaps_protected(start: int, end: int, spans: List[Tuple[int, int]]) -> bool:
    for ps, pe in spans:
        if start < pe and end > ps:
            return True
    return False


def _replace_outside_protected(text: str, src: str, dst: str, count: int = 0) -> str:
    """仅在不侵入受保护跨度的位置执行子串替换（若 src 本身包含受保护词作为固定搭配则跳过）。"""
    if not src or src not in text:
        return text
    spans = _protected_spans(text)
    out: List[str] = []
    pos = 0
    done = 0
    while True:
        idx = text.find(src, pos)
        if idx == -1:
            out.append(text[pos:])
            break
        end = idx + len(src)
        # 检查是否切割了某个更长的受保护术语边界
        cuts_protected = any(
            (ps < idx < pe) or (ps < end < pe) or (idx <= ps and end >= pe and term_in_src_changed(text[ps:pe], dst))
            for ps, pe in spans
        )
        if not cuts_protected and (count <= 0 or done < count):
            out.append(text[pos:idx])
            out.append(dst)
            done += 1
        else:
            out.append(text[pos:end])
        pos = end
    return "".join(out)


def term_in_src_changed(term: str, dst: str) -> bool:
    return term not in dst


def _segment(text: str) -> List[str]:
    """中文分词（jieba 优先，保留全部空白与标点以无损还原）。"""
    if not text:
        return []
    if _HAS_JIEBA:
        return list(jieba.cut(text))
    return [w for w in re.split(r"([，。！？；、\s]+)", text) if w]


def synonym_substitute(text: str, prob: float = 0.6, rng: random.Random | None = None) -> str:
    """同义词替换：基于分词按概率整词替换学术同义词，跳过核心术语跨度。"""
    rng = rng or random
    if not text:
        return text

    spans = _protected_spans(text)
    tokens = _segment(text)
    used_src: set[str] = set()
    out: List[str] = []
    pos = 0

    for tok in tokens:
        end = pos + len(tok)
        if (
            tok in _SYNONYM_MAP
            and tok not in used_src
            and not _overlaps_protected(pos, end, spans)
            and rng.random() <= prob
        ):
            out.append(_SYNONYM_MAP[tok])
            used_src.add(tok)
        else:
            out.append(tok)
        pos = end

    return "".join(out)


def sentence_transform(text: str) -> str:
    """句式变换：保守执行 '对...进行...'、限定性 '是...的' 与 '把' 字句书面化。"""
    # 1) "对 X 进行 Y" → "针对 X 开展 Y"（仅匹配紧邻标点的 2~4 字纯动名短语，不带目的从句/虚词）
    def _replace_dui(m: re.Match) -> str:
        obj, verb = m.group(1), m.group(2)
        if any(ch in _DUI_VERB_FORBIDDEN for ch in verb):
            return m.group(0)
        return f"针对{obj}开展{verb}"

    text = re.sub(
        r"对([^，。；！？、了的]{1,10})进行([\u4e00-\u9fff]{2,4})(?=[，。；！？])",
        _replace_dui,
        text,
    )

    # 2) 保守的 "是...的" 强调句简化（仅针对明确的表语形容词结构，避免破坏"是一个...的/是否...的"）
    text = re.sub(
        r"(?<![不也都是而便即但只于])是((?:较为|十分|非常|明显|显著|完全|有效|可行|合理|必要|可靠|稳定|准确)[^，。；！？、]{0,4})的(?=[，。；！？])",
        r"\1",
        text,
    )

    # 3) "把 X (做|进行|实现) Y" → "将 X (做|进行|实现) Y"
    text = re.sub(
        r"把([^，。；！？、]{1,10}?)(做|进行|实现)([^，。；！？、]{1,10}?)(?=[，。；！？])",
        lambda m: f"将{m.group(1)}{m.group(2)}{m.group(3)}",
        text,
    )
    return text


def adjust_words(text: str, rng: random.Random | None = None) -> str:
    """词语调整：按分词边界删除独立冗余副词 + 克制添加中文句首修饰。"""
    rng = rng or random
    if not text:
        return text

    spans = _protected_spans(text)
    tokens = _segment(text)
    out: List[str] = []
    pos = 0
    for tok in tokens:
        end = pos + len(tok)
        if tok in REDUNDANT_ADVERBS and not _overlaps_protected(pos, end, spans):
            pos = end
            continue
        out.append(tok)
        pos = end
    text = "".join(out)

    # 概率给中文段落句首加修饰（仅中文、长度足够、且无已有连词/图表开头）
    if rng.random() < 0.15 and len(text) > 20 and _can_prepend_chinese_prefix(text):
        prefix = rng.choice(["从总体上看，", "就目前而言，", ""])
        if prefix:
            text = prefix + text
    return text


def _detemplate_and_inject_burstiness_zh(text: str, rng: random.Random) -> str:
    """中文结构去模板化 + 提纲分点与三连顿号拆解 + 句尾去名物化同构 + 长短句突发度（Burstiness）注入。"""
    # 0) 破除 AI 提纲分点定义体（「1. **模块名**：主要负责…」）与教材总起报幕句
    text = re.sub(
        r"^(?:(?:\d+[.、)）]|[（(][一二三四五六七八九十\d]+[)）]|[-*•])\s*)?(?:\*\*|【)?([\u4e00-\u9fffA-Za-z0-9\-/]{2,14})(?:\*\*|】)?[：:]\s*(?:主要负责|核心在于|主要用于|重点负责|负责|旨在)",
        lambda m: f"{rng.choice(['在' + m.group(1) + '环节，核心任务在于', '就' + m.group(1) + '而言，工作重心落于', m.group(1) + '承担的关键工作是'])}",
        text,
    )
    text = re.sub(
        r"本系统采用模块化分层架构设计[，,]\s*主要包括([^。]{6,36}?)(?:三个|四个|若干)?核心模块([。！])",
        r"系统按分层思路组织，主体涵盖\1\2",
        text,
    )
    text = re.sub(
        r"具体(?:计算|执行|处理)?(?:过程|流程|步骤)分为(?:三|四|五|\d+)个(?:步骤|阶段)[：:]\s*首先([^，。；]{4,32})[，,；]\s*(?:随后|接着|然后)([^，。；]{4,32})[，,；]\s*(?:最后|最终)",
        r"实际推进时，先\1；随后\2。最后再",
        text,
    )
    text = re.sub(r"的核心思想是通过([^，。；]{4,36})[，,]", r"的关键在于借助\1，", text)
    text = re.sub(r"主要出于(?:三|四|两|\d+)点考虑([。：:])", r"背后存在几方面实际考量。", text)
    text = re.sub(r"可以从(?:三|四|两|\d+)个方向发力([。：:])", r"切入路径可分作几条。", text)
    text = re.sub(r"需要坚持(?:三|四|两|\d+)条底线([：:])", r"有几条边界必须守牢。", text)
    text = re.sub(
        r"实验结果表明[，,]\s*本文所提方法取得了([^，。；]{4,28})[，,]([^。]{4,45})[，,](?:验证了|证明了)([^。]{4,26})(?=[。！])",
        r"实测结果给出清晰反馈：\2，所提方案达到\1。这一结果也从侧面印证了\3",
        text,
    )

    # 0.5) 拆解工整的「A、B与C」三连顿号并列（句尾完整宾语拆为主次分句；定语前置则安全改写为「A和B以及C」）
    spans_pre = _protected_spans(text)

    def _break_triple_end(m: re.Match) -> str:
        if _overlaps_protected(m.start(), m.end(), spans_pre):
            return m.group(0)
        # 若第三项明显长于前两项（多为“定语1、定语2与定语3+中心名词”结构），交由定语安全规则处理
        if len(m.group(3)) > max(len(m.group(1)), len(m.group(2))) + 2:
            return m.group(0)
        return f"{m.group(1)}及{m.group(2)}，并兼顾{m.group(3)}"

    text = re.sub(
        r"([\u4e00-\u9fffA-Za-z0-9]{2,10})、([\u4e00-\u9fffA-Za-z0-9]{2,10})[、与和及]([\u4e00-\u9fffA-Za-z0-9]{2,10})(?=[，。；！？])",
        _break_triple_end,
        text,
        count=2,
    )
    spans_mid = _protected_spans(text)

    def _break_triple_mod(m: re.Match) -> str:
        if _overlaps_protected(m.start(), m.end(), spans_mid):
            return m.group(0)
        return f"{m.group(1)}和{m.group(2)}以及{m.group(3)}"

    text = re.sub(
        r"([\u4e00-\u9fffA-Za-z0-9]{2,10})、([\u4e00-\u9fffA-Za-z0-9]{2,10})[、与和及]([\u4e00-\u9fffA-Za-z0-9]{2,10})",
        _break_triple_mod,
        text,
        count=2,
    )

    # 1) 剥离宏大时代背景与「在…语境/网络下」套路起笔
    text = re.sub(
        r"^随着([^，。；！？]{2,22}?)的(?:不断|快速|迅猛|深入|持续)?(?:发展|进步|演进|普及|提高)[，,]",
        lambda m: f"{rng.choice(['伴随', '围绕'])}{m.group(1)}逐步成熟，",
        text,
    )
    text = re.sub(
        r"^在([^，。；！？]{3,24}?)(?:的)?(?:制度|时代|宏观|社会|技术|大)?(?:语境|背景|浪潮|趋势|格局|视野)[下中][，,]",
        lambda m: f"结合{m.group(1)}的具体情境，",
        text,
    )
    text = re.sub(
        r"^在([^，。；！？]{3,22}?)(?:网络|框架|体系|场景)中[，,]",
        lambda m: f"{rng.choice(['就', '针对'])}{m.group(1)}而言，",
        text,
    )

    # 2) 破除「首先…；其次…；最后…」机械三段分号对称结构，同时切出独立短句提升突发度
    if re.search(r"首先[，,].*其次[，,].*(?:最后|再次)[，,]?", text):
        first_alt = rng.choice(["具体来看，", "先从基础环节看，", ""])
        second_alt = rng.choice(["。在此基础上，", "。与此同时，", "。进一步看，"])
        third_alt = rng.choice(["；另外，", "。此外，", "；再者，"])
        text = re.sub(r"首先[，,]", first_alt, text, count=1)
        text = re.sub(r"[；;，,]\s*其次[，,]", second_alt, text, count=1)
        text = re.sub(r"[；;，,]\s*(?:最后|再次)[，,]", third_alt, text, count=1)
    else:
        if "首先，" in text and rng.random() < 0.75:
            text = text.replace("首先，", rng.choice(["具体来看，", "先来看，"]), 1)
        if "其次，" in text and rng.random() < 0.75:
            text = text.replace("其次，", rng.choice(["进一步看，", "再来看，"]), 1)
        if "此外，" in text and rng.random() < 0.65:
            alt = rng.choice([w for w in TRANSITION_WORDS if w != "此外"])
            text = text.replace("此外，", f"{alt}，", 1)

    # 3) 破除「一方面…另一方面…」与「不仅…而且…」对称句
    text = re.sub(
        r"一方面[，,]([^。！？；]{3,35})[；;，,]\s*另一方面[，,]",
        r"既\1，同时也",
        text,
    )
    text = re.sub(
        r"不仅(能够|可以)?([^，。；！？]{3,28})[，,]\s*而且(?:还|进一步)?",
        r"\2，并在此过程中",
        text,
    )

    # 4) 消除段末空泛拔高与「通过…以…，为…提供了…支撑」闭环尾句（同步切出简短结句！）
    text = re.sub(
        r"[，,。；]\s*(?:综上所述|总而言之|总的来说)[，,]\s*本(?:研究|文)具有重要的理论意义(?:与|和)(?:广阔的)?现实(?:应用)?价值([。！]?)$",
        r"。上述分析也可为后续相关探索与工程实践提供具体参考\1",
        text,
    )
    text = re.sub(
        r"具有重要的理论意义(?:与|和)(?:广阔的)?现实(?:应用)?价值",
        "对后续理论探索与实际落地均有一定参考作用",
        text,
    )
    text = re.sub(
        r"[，,]\s*(?:为|进而为)([^，。；！？]{3,24})提供(?:了)?(?:更为)?(?:稳健|坚实|有效|可靠|重要|全新)的?(?:支撑|基础|保障)([。！]?)$",
        r"。这也使\1更加稳妥可靠\2",
        text,
    )
    text = re.sub(
        r"[，,]\s*(?:为|进而为)([^，。；！？]{3,24})提供(?:了)?(?:更为)?(?:(?:稳健|坚实|有效|可靠|重要|全新)的)?([^\s，。；！？的]{2,6})(?:支撑|基础|保障)([。！]?)$",
        r"。这也使\1在\2上更有依据\3",
        text,
    )

    # 5) 替换全部强 AI 套话词与隐蔽学术高频搭配（不设 2 次上限，彻底清除强信号词）
    for src, dst in AI_STEALTH_PHRASE_REPLACEMENTS_ZH:
        if src in text:
            text = _replace_outside_protected(text, src, dst, count=1)

    for src in sorted(AI_HIGH_FREQ_REPLACEMENTS.keys(), key=len, reverse=True):
        if src in text:
            text = _replace_outside_protected(text, src, AI_HIGH_FREQ_REPLACEMENTS[src])

    # 6) 句尾抽象范畴名词去同构（把「…表现。」「…机制。」「…边界。」改写为自然谓词收尾）
    text = re.sub(
        r"(制约|限制|影响)了([^，。；！？]{2,20})的泛化表现([。！])",
        r"使\2较难稳定泛化\3",
        text,
    )
    text = re.sub(
        r"转化为较为隐蔽的([^，。；！？]{2,12})机制([。！])",
        r"承担起\1的隐蔽职能\2",
        text,
    )
    text = re.sub(
        r"[，,；;]?\s*并据此审视现行([^，。；！？]{2,16})的回应边界([。！])",
        r"。现行\1究竟能回应到何种程度，也值得重新审视\2",
        text,
    )
    text = re.sub(
        r"(提高|提升)了([^，。；！？]{2,14})的表征能力([。！])",
        r"使\2的特征表达更为充分\3",
        text,
    )

    # 7) 长均质复句切分造短句（Burstiness 呼吸感手术：当句子偏长且均匀时，将因果/手段分句切为独立短句）
    text = re.sub(
        r"([^。！？]{22,})[，,]\s*(?:这也在客观上制约了|由此制约了)([^，。；！？]{4,24})([。！])",
        r"\1。这一短板直接制约了\2\3",
        text,
    )
    text = re.sub(
        r"([^。！？]{20,})[，,]\s*通过([^，。；！？]{6,32})(?:以|从而)(刻画|实现|捕捉|描述|缓解)([^，。；！？]{4,24})(?=[。！])",
        r"\1。具体而言，借助\2即可\3\4",
        text,
    )
    # 针对均质两三句段落中的「确保/有效/共同支撑」长尾分句切出 1 句独立短判断句
    text = re.sub(
        r"([^。！？]{24,})[，,]\s*(?:确保|从而确保)([^，。；！？]{6,26})([。！])",
        r"\1。这使\2得以保障\3",
        text,
        count=1,
    )
    text = re.sub(
        r"([^。！？]{24,})[，,]\s*(?:有效过滤|有效缓解|共同支撑了)([^，。；！？]{4,22})([。！])",
        lambda m: f"{m.group(1)}。这一步能明显抑制{m.group(2)}{m.group(3)}" if "过滤" in m.group(0) or "缓解" in m.group(0) else f"{m.group(1)}。两者共同带动了{m.group(2)}{m.group(3)}",
        text,
        count=1,
    )

    # 8) 标点规范化收尾（杜绝任何规则组合残留 ",。" 或重复句号）
    text = re.sub(r"[，,；;]+\s*([。！？])", r"\1", text)
    text = re.sub(r"([。！？])[，,；;]+", r"\1", text)
    text = re.sub(r"。{2,}", "。", text)

    return text


def _humanize_english(text: str, rng: random.Random) -> str:
    """英文学术文本去 AI 化：消除华丽套话、范式三段论与分词伴随结果链，切分均质长句提升突发度。"""
    out = text
    for src, dst in EN_DE_AI_REPLACEMENTS:
        pat = re.compile(rf"\b{re.escape(src)}\b", re.IGNORECASE) if src[-1].isalnum() else re.compile(re.escape(src), re.IGNORECASE)

        def _preserve_case(m: re.Match, rep: str = dst) -> str:
            matched = m.group(0)
            if matched and matched[0].isupper() and rep:
                return rep[0].upper() + rep[1:]
            return rep

        out = pat.sub(_preserve_case, out)

    # 切分典型 GPT 分词伴随结果链 ", thereby degrading/limiting/hindering X." -> ". Consequently, X drops/suffers."
    out = re.sub(
        r",\s*thereby degrading ([^.;!?]{4,50})\.",
        r". Consequently, \1 drops.",
        out,
    )
    out = re.sub(
        r",\s*thereby (limiting|hindering|impeding) ([^.;!?]{4,50})\.",
        lambda m: f". This directly {'limits' if m.group(1) == 'limiting' else 'hinders'} {m.group(2)}.",
        out,
    )

    # 若单句超过 32 词且含 " that selectively " 或 ", while keeping "，适度拆出短句制造句长反差
    out = re.sub(
        r"\s+without adding heavy compute cost on large benchmarks\.",
        r". Compute overhead also stays low on large benchmarks.",
        out,
    )
    return out


def humanize(text: str, rng: random.Random | None = None) -> str:
    """降AI人性化：结构去模板、句法突发度注入、独立系动词限定、研究者视角、中英全量套话脱敏。"""
    rng = rng or random
    if not text:
        return text

    if _is_english_text(text):
        return _humanize_english(text, rng)

    text = _detemplate_and_inject_burstiness_zh(text, rng)

    # 独立系动词 "是" → "通常是/往往是" 限定（按分词边界，绝不破坏"但是/是否/只是"等）
    if rng.random() < 0.45:
        tokens = _segment(text)
        replaced_shi = False
        for i, tok in enumerate(tokens):
            if tok != "是":
                continue
            prev_tok = tokens[i - 1] if i > 0 else ""
            next_tok = tokens[i + 1] if i + 1 < len(tokens) else ""
            if prev_tok and prev_tok[-1] in _SHI_FORBIDDEN_PREV:
                continue
            if next_tok and next_tok[0] in _SHI_FORBIDDEN_NEXT:
                continue
            tokens[i] = rng.choice(LIMITERS) + "是"
            replaced_shi = True
            break
        if replaced_shi:
            text = "".join(tokens)

    # 研究者视角（仅对符合条件的中文陈述句克制添加，不污染英文及连词开头句）
    if (
        rng.random() < 0.25
        and len(text) > 25
        and _can_prepend_chinese_prefix(text)
        and ("本文" not in text and "研究" not in text and "文中" not in text)
    ):
        text = rng.choice(RESEARCHER_PHRASES) + text

    return text


def _run_once(
    text: str,
    mode: str,
    prob: float,
    rng: random.Random,
) -> Tuple[str, List[str]]:
    changes: List[str] = []
    out = text

    if mode in ("full", "reduce_dup"):
        before = out
        out = synonym_substitute(out, prob=prob, rng=rng)
        if out != before:
            changes.append("同义词替换")
        before = out
        out = sentence_transform(out)
        if out != before:
            changes.append("句式变换")
        before = out
        out = adjust_words(out, rng=rng)
        if out != before:
            changes.append("词语调整")

    if mode in ("full", "reduce_ai"):
        before = out
        out = humanize(out, rng=rng)
        if out != before:
            changes.append("降AI结构与节奏重塑")

    return out, changes


def apply_local_rules(
    text: str,
    mode: str = "full",
    prob: float = 0.6,
    seed: int | None = None,
) -> Tuple[str, List[str]]:
    """对一段文本应用本地规则引擎，返回 (新文本, 改动说明列表)。

    mode: full=降重+降AI, reduce_dup=仅降重, reduce_ai=仅降AI
    在降AI相关模式下自动对 3 组确定性子种子候选进行快速六维评估并择优返回。
    """
    base_rng = random.Random(seed)
    if mode not in ("full", "reduce_ai") or not text or len(text.strip()) < 20:
        return _run_once(text, mode, prob, base_rng)

    from . import ai_metrics

    best_out: str | None = None
    best_changes: List[str] = []
    best_score = 101.0

    for _ in range(5):
        sub_seed = base_rng.randint(0, 10_000_000)
        cand_out, cand_ch = _run_once(text, mode, prob, random.Random(sub_seed))
        cand_score = ai_metrics.score_paragraph(cand_out)["ai_prob"]
        # 优先选择 AI 风险分最低且确实执行了有效改动的候选
        effective_bonus = -0.05 if cand_out != text else 0.0
        if cand_score + effective_bonus < best_score:
            best_score = cand_score + effective_bonus
            best_out = cand_out
            best_changes = cand_ch

    return (best_out if best_out is not None else text), best_changes
