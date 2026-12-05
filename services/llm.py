# -*- coding: utf-8 -*-
"""LLM 调用客户端（OpenAI 兼容协议）。

复用原项目的两阶段架构：
- polish：第一阶段论文润色（prompts/polish.txt）
- enhance：第二阶段原创性增强/降AI（prompts/enhance.txt + de_ai_modes.txt）
并新增：
- academic：学术优化（吸收 thesis-optimizer 三维协同策略 + de_ai_modes.txt）
- back_translate：多引擎回译降AI（吸收 text-humanizer 思路）
- assess_paragraphs_ai_risk：可选批量段落级 AIGC 语义复核（SQLite 持久化缓存 + 锚点校准）
- targeted_de_ai：对闭环检测中出现反向劣化的少量段落执行单次定向降AI精修

调用失败（无 Key / 网络异常 / 重试耗尽）时抛出 LLMUnavailableError，由 pipeline 降级到本地引擎。
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import config

try:
    import requests
    _HAS_REQUESTS = True
except Exception:  # pragma: no cover
    requests = None
    _HAS_REQUESTS = False

logger = logging.getLogger("aipolish.llm")

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# 升级检测提示词时递增版本号，旧缓存自动失效
DETECT_PROMPT_VERSION = "v4.2"

_DETECT_SYSTEM_PROMPT = """你是一位严格对标中国知网（CNKI）、维普（VIP 4.0）与万方（“文察”）底层判别标准的学术 AIGC 取证专家。
请对用户提供的同一篇文章中的连续编号段落逐段评估其「疑似 AI 生成概率」（0~100 的整数）。

【核心反偏见准则——必须克服「通顺合理=人类原创」的同源审美盲区】
现代大模型（DeepSeek / Qwen / Kimi / GLM / GPT-4o）直接生成的学术正文通常逻辑严密、表达流畅、无语病，且经常自带具体数字、百分比、文献角标或专业术语，并不一定出现「综上所述」等低级套话。**绝对不要仅仅因为段落“内容具体、有数字、讲道理或无低级套话”就给出低分！**

请重点审查以下四大高危大模型生成指纹：
1. **教科书式提纲扩写与元话语报幕**：如「模块名：主要负责对…执行 A、B 与 C」「主要出于三点考虑。其一…其二…」「需要坚持三条底线：一是…二是…」「在顶层设计上…」；
2. **大模型标志性宏大评述腔与抽象代词总结**：如「这一需求实际指向的是…」「这一框架本身即提示我们…」「恰恰为这种…提供了现实…」「落到…上便意味着…」「这两重约束共同…」「不必停留于…而可以…」「有效捕捉」「呈现出…态势」及单句超 100 字不断句的逗号长串；
3. **句法高度工整与顿号三连并列**：句长均匀、机械排比、高频 `A、B 与 C` 三元工整列举；
4. **跨段风格均质性**：同一批次多个段落均呈现统一的提纲式“标准答案”腔调。

【平直朴素学者书面语客观降分校准】
对于党政理论、思政、法学、文史等本身要求正式书面语的论文，**绝不要求出现口语**。只要该段已经彻底去除了提纲报幕（主要出于三点考虑/一是二是）、编号排比、上述大模型评述腔与三连顿号，改用**平直、朴素、直接陈述具体史实/数据/做法**的句子，且句长有自然断句与长短错落，就应如实回落至 `12~32` 的低疑似区间。

四档校准标尺：
- 0~24（明确人类原创或深度去 AI 朴素直叙）：句子断句自然、长短错落，措辞平直朴素不端架子，直接讲具体史实/数据/做法，无报幕排比与大模型评述腔；
- 25~44（轻度疑似 / 局部润色痕迹）：主体较为朴素自然，仅局部略显平滑或残留轻微工整句法；
- 45~69（中度疑似）：带有较明显的大模型评述腔、教科书解释感、提纲分点结构或均质句长；
- 70~98（高度疑似直接生成）：强 AI 指纹——报幕三段论、宏大背景起笔、机械编号排比、密集提纲定义体或通篇高度同质的 DeepSeek/GPT 生成腔。

只输出合法 JSON，格式严格为：
{"scores":[{"i":0,"p":16},{"i":1,"p":74}]}
不要输出任何额外解释或代码块说明。"""

_FACT_EXTRACT_PROMPT_ZH = """你是学术信息彻底脱壳器。将输入中文段落拆解为纯客观「核心事实碎片」，**必须彻底剥离一切序号、排比框架与 AI 套话外壳**：
1. **绝对禁止保留以下结构标签**：严禁在输出中出现「第一/第二/第三」「其一/其二/其三」「一是/二是/三是」「方向一/二」「其次/再次」「主要出于三点考虑」「可以从三个方向发力」「需要坚持三条底线」「三组关系」「三个转变」「在顶层设计上」「全方位」「显著提升」等报幕词或编号词；
2. 每行以 `- ` 开头，只用最朴素的白话短语写实质内容（谁、何时、何地、做了什么、具体数据、结论边界）；若原文含 `全方位三维建模`，脱壳为 `整栋建筑的完整三维建模`；
3. **100% 完整保留**原文全部年份、精确数字、百分比、人名地名、政策/文件全称、引号内专有词与文献角标（如 `[1]`、`[2]`）；不增编新事实，不输出解释。"""

_FACT_EXTRACT_PROMPT_EN = """You are an academic fact extractor. Distill the input English paragraph into minimal bulleted factual atoms (`- ...`), completely stripping all enumerations (`first/second/third`), parallel skeletons, transitions, and LLM rhetoric:
1. Keep 100% of technical terms, proper nouns, numbers, metrics, equations, and citations (e.g. `[1]`, `Fig. 1`);
2. Do not add any new facts or explanations. Output only the bullet list."""

_COLD_RECONSTRUCT_PROMPT_ZH = """你是一位文风朴素克制、像真人手写初稿一样的高校写作者。请**完全忘掉原 AI 句式，仅根据下方事实碎片**，用自然流畅、不端架子的正式中文书面语写出**一段**论文正文（绝不编造新事实或新数据）：

1. **彻底瓦解一切并列列举感（降到 20% 以下的核心！）**：
   - **绝对禁止**任何形式的编号排比或对称定义句：严禁「第一/第二/第三」「其一/其二」「一是/二是」「方向一」「其次」「须守住三条底线」「可从三个方向发力」「A，即…。B，即…。C，即…。」；
   - **非对称融汇写法**：面对多个要点时，先用 1 句具体展开最核心的事实或做法，中间自然插一句 **8~16 字的克制过渡短句**（每次须紧扣本段语境自拟，严禁多段套用同一固定句式），再换一种完全不同的句法把其余要点融汇成复合句，绝不排比铺陈！
2. **清零 DeepSeek/大模型自曝评述腔与伪口语**：
   - 严禁：「这一…实际指向的是」「这一…本身即提示」「落到…上便意味着」「恰恰为这种…提供了现实」「这两重约束共同」「不必停留于…而可以…」「自觉抵制…的表达惯性」「从…的基本立场出发」「须依托」「全方位」「显著提升」「有效捕捉」「呈现出…态势」「综上所述」「值得注意的是」；
   - 严禁市井儿化口语：「活儿、事儿、眼下、咱、说白了、其实很简单、不妨、得守住」。
3. **自然断句 + 拆解三连顿号**：
   - 每 40~70 字就应自然收束打句号（`。`），严禁整段 110+ 字不断句；打散 `A、B 与 C` 工整三连顿号，改为主次分明的不对称表达。
4. **100% 保真与字数控制**：
   - 清单中所有年份、精确数字、文件全称、引号专名与 `[n]` 角标必须 **100% 写入**，总字数贴近【目标字数】（允许 ±15%），只输出单段纯文本。

【真人手稿语感示范（仅体会“去并列、插过渡短句、朴素直叙”的节奏，严禁照抄内容）】
事实碎片：
- 讲长征故事须以权威史料为依据，不能戏说虚构
- 对革命先烈与文物要保持敬畏，拒绝娱乐化庸俗化
- 传播内容要守住正确价值导向
真人成段：
讲述长征故事时，最基本的要求是一切回归权威史料，既不能随意戏说，更容不得凭空虚构。但这只是底线之一。面对革命先烈与留存至今的革命文物，叙述者必须保持应有的敬畏，主动远离娱乐化与庸俗化的包装手法；与此同时，整套叙事还得始终立稳正确的价值导向，不能在追逐传播热度的过程中偏离初衷。"""

_COLD_RECONSTRUCT_PROMPT_EN = """You are an experienced academic author writing for a peer-reviewed journal. Draft ONE cohesive, natural academic paragraph **solely from the factual atoms below** (do not invent any new facts or numbers):
1. Avoid all LLM clichés (`delve`, `leverage`, `pivotal`, `robust`, `multifaceted`, `furthermore`, `moreover`, `emerged as a powerful paradigm`, `thereby V-ing`, `while maintaining`);
2. Lead with concrete facts, measurements, or specific mechanisms rather than a broad textbook framing; vary sentence lengths naturally (mix one longer 25-35 word analytical sentence with a concise 8-13 word observation);
3. Retain 100% of technical terms, numbers, metrics, and citations (`[1]`, `Fig. 1`), staying within ±15% of the target length. Output ONLY the single paragraph."""

_TARGETED_DE_AI_PROMPT = """你是中文/英文学术文本定向降 AI 外科手术专家（深度对标知网 CNKI、维普 VIP 4.0、万方“文察”及 RoBERTa 语义分类通过标准）。
以下段落经检测仍存在明显的 AI 统计或语义拓扑指纹，请针对给出的【具体诊断问题】与【结构改写角色】执行精准重构，严格遵守：
1. 打破 1:1 逐句对译（跨句拓扑重排）：含数据、年份、史实或技术细节时，优先采用「演绎转归纳（事实前置、判断后置）」；彻底清零「主要出于三点考虑 / 可着力之处有三 / 主要包括以下三个模块 / 需要坚持三条底线」等元话语报幕句与 `**模块名**：主要负责…` 提纲体；瓦解 `A、B 与 C` 顿号三连工整并列；
2. 偏态长短句配比（攻克维普突发度）：3~5 句段应构造「1 句 55~85 字多层复合长句 + 1~2 句 25~40 字中句 + 1 句 10~18 字简短判断句」；严禁把整段切碎成连续 3 句以上低于 14 字的口号式碎句；
3. 提升局部困惑度并守住期刊书面语：打破全段每句以「…态势/表现/支撑/机制/边界」抽象名词收尾，换用学科具象实词；严禁混入「活儿、事儿、眼下、咱、说白了、其实很简单、不妨、得守住」等市井口语与儿化音；
4. 数据引文零损失与字数严控：100% 保留原文全部专业术语、年份、数值、公式、图表编号与引用角标（如 `[1]`），总字数严格控制在原文 88%~115% 之间，绝不把短句凭空扩写成长文；
5. 只输出精修后的单段纯文本正文，不要任何解释、标题、提示词复述或代码块。"""


class LLMUnavailableError(Exception):
    """LLM 不可用（无 Key / 网络异常），应降级到本地引擎。"""


def _load_prompt(name: str) -> str:
    p = config.PROMPTS_DIR / name
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    return ""


def _with_de_ai_checklist(base_prompt: str) -> str:
    """将 prompts/de_ai_modes.txt 附入降AI相关系统提示词作为对照清单。"""
    checklist = _load_prompt("de_ai_modes.txt")
    if not checklist:
        return base_prompt
    return f"{base_prompt}\n\n---\n## 附：AI 写作模式自查清单\n{checklist}"


def _chat(
    model: str,
    api_key: str,
    base_url: str,
    system_prompt: str,
    user_content: str,
    temperature: float = 0.7,
    timeout: int = 180,
    max_retries: int = 2,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0,
    top_p: Optional[float] = None,
) -> str:
    if not api_key:
        raise LLMUnavailableError("缺少 API Key")
    if not _HAS_REQUESTS:
        raise LLMUnavailableError("未安装 requests 库")

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload: Dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "stream": False,
    }
    if frequency_penalty:
        payload["frequency_penalty"] = frequency_penalty
    if presence_penalty:
        payload["presence_penalty"] = presence_penalty
    if top_p is not None:
        payload["top_p"] = top_p

    last_err: Optional[str] = None
    dropped_penalties = False
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
        except requests.RequestException as e:
            last_err = f"网络异常: {e}"
            if attempt < max_retries:
                wait = 1.5 * (2 ** attempt)
                logger.warning("LLM 请求异常，%.1fs 后重试 (%d/%d): %s", wait, attempt + 1, max_retries, e)
                time.sleep(wait)
                continue
            raise LLMUnavailableError(last_err)

        if resp.status_code == 200:
            try:
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
            except (ValueError, KeyError, IndexError, TypeError):
                raise LLMUnavailableError(f"响应格式异常: {resp.text[:300]}")
            content = re.sub(r"^```[a-zA-Z]*\n?", "", content.strip())
            content = re.sub(r"\n?```$", "", content)
            return content.strip()

        # 部分第三方兼容代理不支持 frequency_penalty/presence_penalty，遇 400 自动剥离后重试一次
        if resp.status_code == 400 and not dropped_penalties and any(k in payload for k in ("frequency_penalty", "presence_penalty", "top_p")):
            payload.pop("frequency_penalty", None)
            payload.pop("presence_penalty", None)
            payload.pop("top_p", None)
            dropped_penalties = True
            logger.info("接口不支持采样惩罚参数，已自动降级为标准参数重试")
            continue

        last_err = f"API 返回 {resp.status_code}: {resp.text[:300]}"
        if resp.status_code in _RETRYABLE_STATUS and attempt < max_retries:
            wait = 1.5 * (2 ** attempt)
            logger.warning("LLM 返回 %d，%.1fs 后重试 (%d/%d)", resp.status_code, wait, attempt + 1, max_retries)
            time.sleep(wait)
            continue
        raise LLMUnavailableError(last_err)

    raise LLMUnavailableError(last_err or "LLM 调用失败")


def _format_user_with_diagnosis(
    text: str,
    diagnosis: Optional[List[str]] = None,
    context_hint: Optional[str] = None,
    strategy_hint: Optional[str] = None,
) -> str:
    headers: List[str] = []
    if context_hint:
        headers.append(f"【上下文参考（只读，严禁复述或合并，注意错开起笔与句式）】{context_hint}")
    if strategy_hint:
        headers.append(f"【本段结构改写角色】{strategy_hint}")
    if diagnosis:
        clean_diag = [d for d in diagnosis if d and "已抵扣" not in d and "未见明显" not in d]
        if clean_diag:
            headers.append(f"【本段预检诊断提示】{'；'.join(clean_diag)}")
    if not headers:
        return text
    return "\n".join(headers) + f"\n\n【待改写正文（严控字数在原文 88%~115% 内，仅输出改写后正文）】\n{text}"


def _is_en_dominant(text: str) -> bool:
    zh = len(re.findall(r"[\u4e00-\u9fff]", text))
    en = len(re.findall(r"[A-Za-z]+", text))
    return en > zh


def _pick_enhance_endpoint():
    if config.ENHANCE_API_KEY:
        return config.ENHANCE_MODEL, config.ENHANCE_API_KEY, config.ENHANCE_BASE_URL
    if config.POLISH_API_KEY:
        return config.POLISH_MODEL, config.POLISH_API_KEY, config.POLISH_BASE_URL
    return config.COMPRESSION_MODEL, config.COMPRESSION_API_KEY, config.COMPRESSION_BASE_URL


def semantic_reconstruct(
    text: str,
    diagnosis: Optional[List[str]] = None,
    context_hint: Optional[str] = None,
    strategy_hint: Optional[str] = None,
    temperature: float = 0.95,
    frequency_penalty: float = 0.32,
    presence_penalty: float = 0.25,
) -> str:
    """两步「语义脱壳冷启动重构」：彻底打破 Transformer 注意力对 AI 原句的直接拷贝！

    步骤 1（脱壳）：低温度提取纯客观事实原子清单，剥离原文全部句式、排比与过渡套话；
    步骤 2（冷启动）：阶段 2 绝不接触原 AI 段落，仅凭事实原子 + 目标字数 + 高熵采样（temperature + penalty）
                     以真实学者口吻重新成段，从根源消除原句拓扑与低困惑度词链。
    """
    model, key, base = _pick_enhance_endpoint()
    is_en = _is_en_dominant(text)

    # Stage 1: 提取纯客观事实与论点原子（temperature=0.15 确保数字/年份/角标零遗漏）
    extract_sys = _FACT_EXTRACT_PROMPT_EN if is_en else _FACT_EXTRACT_PROMPT_ZH
    facts = _chat(model, key, base, extract_sys, text, temperature=0.15)
    if not facts or len(facts.strip()) < 10:
        raise LLMUnavailableError("事实原子提取为空")

    # Stage 2: 仅根据事实原子清单冷启动学者成段（彻底阻断原句注意力拷贝）
    draft_sys = _COLD_RECONSTRUCT_PROMPT_EN if is_en else _COLD_RECONSTRUCT_PROMPT_ZH
    target_len = len(text.strip())
    parts: List[str] = []
    if is_en:
        parts.append(f"[Target Length] Around {len(text.split())} words (strictly ±15%).")
    else:
        parts.append(f"【目标字数】约 {target_len} 字（严格控制在 {int(target_len * 0.88)}~{int(target_len * 1.12)} 字之间，输出单段）。")
    if context_hint:
        parts.append(f"【前后段语境参考（只读，严禁复述）】{context_hint}")
    if strategy_hint:
        parts.append(f"【本段叙述角度】{strategy_hint}")
    if diagnosis:
        clean_diag = [d for d in diagnosis if d and "已抵扣" not in d and "未见明显" not in d and "语义复核" not in d]
        if clean_diag:
            parts.append(f"【须规避的原段毛病】{'；'.join(clean_diag[:3])}")
    parts.append(f"【事实与论点原子清单（全部年份、数字与 [n] 角标必须 100% 写入）】\n{facts}")

    user_msg = "\n\n".join(parts)
    return _chat(
        model, key, base,
        draft_sys,
        user_msg,
        temperature=temperature,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty,
        top_p=0.92,
    )


def polish(text: str) -> str:
    """第一阶段：论文润色。"""
    prompt = _load_prompt("polish.txt")
    return _chat(
        config.POLISH_MODEL, config.POLISH_API_KEY, config.POLISH_BASE_URL,
        prompt, text, temperature=0.55,
    )


def enhance(
    text: str,
    diagnosis: Optional[List[str]] = None,
    context_hint: Optional[str] = None,
    strategy_hint: Optional[str] = None,
    temperature: float = 0.72,
    deep_reconstruct: bool = False,
) -> str:
    """第二阶段：原创性增强（高风险段启用两步语义脱壳冷启动重构，彻底打破注意力拷贝）。"""
    if deep_reconstruct and len(text.strip()) >= 36:
        return semantic_reconstruct(
            text,
            diagnosis=diagnosis,
            context_hint=context_hint,
            strategy_hint=strategy_hint,
            temperature=max(0.90, temperature + 0.18),
            frequency_penalty=0.32,
            presence_penalty=0.25,
        )
    prompt = _with_de_ai_checklist(_load_prompt("enhance.txt"))
    user_msg = _format_user_with_diagnosis(text, diagnosis=diagnosis, context_hint=context_hint, strategy_hint=strategy_hint)
    return _chat(
        config.ENHANCE_MODEL, config.ENHANCE_API_KEY, config.ENHANCE_BASE_URL,
        prompt, user_msg, temperature=max(0.80, temperature), frequency_penalty=0.22, presence_penalty=0.18,
    )


def academic(
    text: str,
    diagnosis: Optional[List[str]] = None,
    context_hint: Optional[str] = None,
    strategy_hint: Optional[str] = None,
    temperature: float = 0.58,
    deep_reconstruct: bool = False,
) -> str:
    """学术优化（三维协同：高风险段自动启用语义脱壳冷启动重构 + 低风险段轻量精修）。"""
    if deep_reconstruct and len(text.strip()) >= 36:
        return semantic_reconstruct(
            text,
            diagnosis=diagnosis,
            context_hint=context_hint,
            strategy_hint=strategy_hint,
            temperature=max(0.92, temperature + 0.30),
            frequency_penalty=0.30,
            presence_penalty=0.22,
        )
    prompt = _with_de_ai_checklist(_load_prompt("academic.txt"))
    user_msg = _format_user_with_diagnosis(text, diagnosis=diagnosis, context_hint=context_hint, strategy_hint=strategy_hint)
    return _chat(
        config.ENHANCE_MODEL, config.ENHANCE_API_KEY, config.ENHANCE_BASE_URL,
        prompt, user_msg, temperature=max(0.75, temperature), frequency_penalty=0.20, presence_penalty=0.15,
    )


def targeted_de_ai(
    text: str,
    diagnosis: List[str],
    strategy_hint: Optional[str] = None,
    temperature: float = 1.02,
) -> str:
    """对闭环检测中出现反向劣化或顽固残留段落执行高熵非对称手稿级脱壳重构。"""
    if len(text.strip()) >= 32:
        deep_hint = (
            strategy_hint
            or "彻底消灭一切并列编号与对称定义句（如方向一/其次/三条底线/即…即…）；采用「先具象展开一点 + 插入1句8~16字过渡短句 + 换句式融汇其余要点」的非对称手稿写法"
        )
        return semantic_reconstruct(
            text,
            diagnosis=diagnosis,
            strategy_hint=deep_hint,
            temperature=max(1.0, temperature),
            frequency_penalty=0.42,
            presence_penalty=0.32,
        )
    diag_str = "；".join(diagnosis) if diagnosis else "句长过于均匀或残留 AI 顺滑表达与抽象名词收尾同构"
    parts = [f"【本段检测出的主要问题】{diag_str}"]
    if strategy_hint:
        parts.append(f"【本段结构改写角色】{strategy_hint}")
    parts.append(f"【待精修正文（严控字数在原文 88%~115% 内，完整保留年份、数值与文献角标）】\n{text}")
    user_msg = "\n\n".join(parts)
    model, key, base = _pick_enhance_endpoint()
    return _chat(
        model, key, base, _TARGETED_DE_AI_PROMPT, user_msg,
        temperature=temperature, frequency_penalty=0.30, presence_penalty=0.22,
    )


def back_translate(text: str, src_lang: str = "zh") -> str:
    """多引擎回译降AI：中→英→中（内置反翻译腔与长短句突发度约束），打破原生 AI 句式结构。"""
    if config.COMPRESSION_API_KEY:
        model, key, base = config.COMPRESSION_MODEL, config.COMPRESSION_API_KEY, config.COMPRESSION_BASE_URL
    elif config.ENHANCE_API_KEY:
        model, key, base = config.ENHANCE_MODEL, config.ENHANCE_API_KEY, config.ENHANCE_BASE_URL
    else:
        model, key, base = config.POLISH_MODEL, config.POLISH_API_KEY, config.POLISH_BASE_URL

    if src_lang == "zh":
        en = _chat(
            model, key, base,
            "你是学术直译引擎。将以下中文准确翻译为平实直接的学术英文，严格保留专业术语、引用角标、数据与公式，"
            "禁用 delve/leverage/pivotal/holistic 等华丽词，不要扩写解释。只输出英文。",
            text, temperature=0.3,
        )
        zh = _chat(
            model, key, base,
            "你是文风朴素平实的中文高校写作者。将以下英文自然转写为平直、清楚、不端架子的中文学术段落："
            "1) 100% 保留专业术语、年份、数值、引号专名与 [n] 引用角标，不增删事实；"
            "2) 严禁翻译腔（禁用冗余“一个/一种”、避免滥用“被”字句及物称代词“它”）；"
            "3) 严禁「这一…实际指向的是」「恰恰提供了现实」「综上所述」「全方位」「显著提升」等 AI 评述套话，每 45~75 字自然断句，长短句自然错落。只输出中文单段。",
            en, temperature=0.82, frequency_penalty=0.28, presence_penalty=0.22,
        )
        return zh
    else:
        zh = _chat(
            model, key, base,
            "你是学术翻译引擎。将以下英文准确转译为自然简练的中文学术表述，保留专业术语、引用与数据，只输出中文。",
            text, temperature=0.45,
        )
        en = _chat(
            model, key, base,
            "你是国际期刊英文学术编辑。将以下中文重述为克制、精准、句长有起伏的英文学术段落："
            "严格保留专业术语与数据，禁用 delve/leverage/pivotal/robust/multifaceted/thereby V-ing 等 AI 套话，至少包含一个简短句与长句形成节奏对比。只输出英文。",
            zh, temperature=0.6,
        )
        return en


# ---------- 线程安全 SQLite 持久化检测缓存（重启服务后依然严格复现，零重复 Token） ----------
_DETECT_CACHE_MAX = 10000
_DETECT_CACHE_LOCK = threading.Lock()
_DETECT_CACHE_DB: Path = config.BASE_DIR / "outputs" / "detect_cache.sqlite3"
_DETECT_DB_READY: Optional[Path] = None


def _get_cache_conn() -> sqlite3.Connection:
    global _DETECT_DB_READY
    db_path = _DETECT_CACHE_DB
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    if _DETECT_DB_READY != db_path:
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
        _DETECT_DB_READY = db_path
    return conn


def _detect_cache_key(base_url: str, model: str, text: str) -> str:
    raw = f"{base_url.rstrip('/')}\x00{model}\x00{DETECT_PROMPT_VERSION}\x00{text.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _detect_cache_get(key: str) -> Optional[float]:
    with _DETECT_CACHE_LOCK:
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = _get_cache_conn()
            row = conn.execute("SELECT prob FROM detect_cache WHERE k = ?", (key,)).fetchone()
            if row is not None:
                return float(row[0])
        except sqlite3.Error as e:
            logger.debug("读取检测缓存失败: %s", e)
        finally:
            if conn is not None:
                conn.close()
    return None


def _detect_cache_put(key: str, value: float) -> None:
    now = time.time()
    with _DETECT_CACHE_LOCK:
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = _get_cache_conn()
            conn.execute(
                "INSERT OR REPLACE INTO detect_cache (k, prob, updated_at) VALUES (?, ?, ?)",
                (key, float(value), now),
            )
            cnt = conn.execute("SELECT COUNT(*) FROM detect_cache").fetchone()[0]
            if cnt > _DETECT_CACHE_MAX:
                overflow = cnt - _DETECT_CACHE_MAX
                conn.execute(
                    "DELETE FROM detect_cache WHERE k IN (SELECT k FROM detect_cache ORDER BY updated_at ASC LIMIT ?)",
                    (overflow,),
                )
            conn.commit()
        except sqlite3.Error as e:
            logger.debug("写入检测缓存失败: %s", e)
        finally:
            if conn is not None:
                conn.close()


def clear_detect_cache() -> None:
    """清空深度语义复核持久化缓存（测试或手动重置时使用）。"""
    with _DETECT_CACHE_LOCK:
        conn: Optional[sqlite3.Connection] = None
        try:
            if _DETECT_CACHE_DB.exists():
                conn = _get_cache_conn()
                conn.execute("DELETE FROM detect_cache")
                conn.commit()
        except sqlite3.Error as e:
            logger.debug("清空检测缓存失败: %s", e)
        finally:
            if conn is not None:
                conn.close()


def _parse_detect_scores(raw: str, n: int) -> Dict[int, float]:
    """解析模型返回的评分 JSON；JSON 不规范时回退正则逐条提取。"""
    out: Dict[int, float] = {}
    try:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        parsed = json.loads(m.group(0) if m else raw)
        items = parsed.get("scores", []) if isinstance(parsed, dict) else parsed
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and "i" in item and "p" in item:
                    idx = int(item["i"])
                    if 0 <= idx < n:
                        out[idx] = max(0.0, min(1.0, float(item["p"]) / 100.0))
    except Exception:
        pass
    if not out:
        for i_str, p_str in re.findall(r'"i"\s*:\s*(\d+)\s*,\s*"p"\s*:\s*(\d+(?:\.\d+)?)', raw or ""):
            idx = int(i_str)
            if 0 <= idx < n:
                out[idx] = max(0.0, min(1.0, float(p_str) / 100.0))
    return out


def _score_detect_batch(model: str, key: str, base: str, texts: List[str]) -> Dict[int, float]:
    """对一批段落评分（temperature=0 保证稳定）；缺失或解析失败的段落自动补发一次。"""
    got: Dict[int, float] = {}
    todo = list(range(len(texts)))
    for attempt in range(2):
        if not todo:
            break
        header = "以下编号段落取自同一篇文章，请结合上下文整体风格逐段评估疑似 AI 生成概率（0~100）：\n\n"
        user_msg = header + "\n\n".join(f"[{local}] {texts[j][:900]}" for local, j in enumerate(todo))
        try:
            raw = _chat(
                model, key, base,
                _DETECT_SYSTEM_PROMPT,
                user_msg,
                temperature=0.0,
                timeout=90,
                max_retries=1,
            )
            parsed = _parse_detect_scores(raw, len(todo))
        except Exception as e:
            logger.warning("LLM 深度语义预检批次失败 (attempt=%d): %s", attempt + 1, e)
            parsed = {}
        for local, prob in parsed.items():
            got[todo[local]] = prob
        todo = [j for j in todo if j not in got]
    if todo:
        logger.warning("LLM 深度语义预检有 %d 段未获得评分，已回退本地统计分", len(todo))
    return got


def assess_paragraphs_ai_risk(paragraphs: List[str], batch_size: int = 10) -> Dict[int, float]:
    """批量对有效正文段落执行 LLM 深度语义 AIGC 风险评估，返回 {段落索引: 0.0~1.0}。

    - 同一服务商 + 模型 + 提示词版本 + 段落文本命中 SQLite 持久化缓存时直接复用，重启后依然一致；
    - temperature=0 并对缺失段落自动补发，不传非通用参数确保第三方兼容接口不报 400。
    """
    if not paragraphs:
        return {}
    if config.ENHANCE_API_KEY:
        model, key, base = config.ENHANCE_MODEL, config.ENHANCE_API_KEY, config.ENHANCE_BASE_URL
    elif config.POLISH_API_KEY:
        model, key, base = config.POLISH_MODEL, config.POLISH_API_KEY, config.POLISH_BASE_URL
    elif config.COMPRESSION_API_KEY:
        model, key, base = config.COMPRESSION_MODEL, config.COMPRESSION_API_KEY, config.COMPRESSION_BASE_URL
    else:
        return {}

    result: Dict[int, float] = {}
    pending: "OrderedDict[str, List[int]]" = OrderedDict()
    pending_text: Dict[str, str] = {}
    for i, p in enumerate(paragraphs):
        ck = _detect_cache_key(base, model, p)
        cached = _detect_cache_get(ck)
        if cached is not None:
            result[i] = cached
        else:
            pending.setdefault(ck, []).append(i)
            pending_text[ck] = p

    keys = list(pending.keys())
    for start in range(0, len(keys), batch_size):
        batch_keys = keys[start:start + batch_size]
        scores = _score_detect_batch(model, key, base, [pending_text[k] for k in batch_keys])
        for local, prob in scores.items():
            ck = batch_keys[local]
            _detect_cache_put(ck, prob)
            for i in pending[ck]:
                result[i] = prob

    return result


def is_available(mode: Optional[str] = None) -> bool:
    """判断指定模式（或默认主阶段）是否存在可用的 API Key。"""
    if mode in ("back_translate", "detect"):
        return bool(config.COMPRESSION_API_KEY or config.ENHANCE_API_KEY or config.POLISH_API_KEY)
    return bool(config.POLISH_API_KEY or config.ENHANCE_API_KEY)
