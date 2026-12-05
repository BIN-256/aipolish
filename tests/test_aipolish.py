# -*- coding: utf-8 -*-
"""AI 学术写作助手核心功能与商业级 AIGC 预检回归测试。"""
from __future__ import annotations

import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import config
from services import ai_metrics, llm, local_rules, pipeline, roberta_detector, synonym_dict, vocabulary_blacklist

try:
    from docx import Document
    from services import document_io
    _HAS_DOCX = True
except Exception:
    Document = None
    document_io = None
    _HAS_DOCX = False

try:
    from fastapi.testclient import TestClient
    import app as app_module
    _HAS_FASTAPI = True
except Exception:
    TestClient = None
    app_module = None
    _HAS_FASTAPI = False


class TestPromptsAndConfig(unittest.TestCase):
    def test_prompts_preserve_bilingual_protocols_and_no_legacy_artifacts(self):
        """polish.txt / enhance.txt 应保留原双语协议且无无关项目硬编码残留。"""
        polish = (config.PROMPTS_DIR / "polish.txt").read_text(encoding="utf-8")
        enhance = (config.PROMPTS_DIR / "enhance.txt").read_text(encoding="utf-8")
        de_ai = (config.PROMPTS_DIR / "de_ai_modes.txt").read_text(encoding="utf-8")

        self.assertIn("协议 A", polish)
        self.assertIn("协议 B", polish)
        self.assertIn("回译", polish)
        self.assertIn("策略 A", enhance)
        self.assertIn("策略 B", enhance)
        self.assertIn("回译", enhance)

        for bad in ("Ceph", "RGW", "Boto3", ".folder_marker", "/accounts/api/token/refresh/", "更具“啰嗦”", "不要考虑语法", "“立即” → “马上”"):
            self.assertNotIn(bad, polish)
            self.assertNotIn(bad, enhance)
        self.assertNotIn("vocabulary_blacklist", de_ai)

    def test_config_single_key_inherits_base_url_and_model(self):
        """只填一组第三方平台 Key（如 SiliconFlow）时，另一组应同步复用 BASE_URL 与 MODEL。"""
        res = config.resolve_model_configs(
            polish_model="deepseek-chat",
            polish_api_key="",
            polish_base_url="https://api.deepseek.com",
            enhance_model="deepseek-ai/DeepSeek-V3",
            enhance_api_key="sk-siliconflow-test",
            enhance_base_url="https://api.siliconflow.cn/v1",
        )
        self.assertEqual(res["POLISH_API_KEY"], "sk-siliconflow-test")
        self.assertEqual(res["POLISH_BASE_URL"], "https://api.siliconflow.cn/v1")
        self.assertEqual(res["POLISH_MODEL"], "deepseek-ai/DeepSeek-V3")

    def test_config_empty_env_vars_do_not_crash(self):
        """环境变量留空时应安全回退默认值，不抛 ValueError。"""
        with mock.patch.dict(os.environ, {"SEGMENT_SIZE": "", "SYNONYM_PROB": "   ", "POLISH_MODEL": ""}):
            self.assertEqual(config._get("POLISH_MODEL", "deepseek-chat"), "deepseek-chat")
            self.assertEqual(config._get_int("SEGMENT_SIZE", 1200), 1200)
            self.assertEqual(config._get_float("SYNONYM_PROB", 0.6), 0.6)

    def test_llm_is_available_per_mode(self):
        """仅配置 COMPRESSION_API_KEY 时，仅 back_translate / detect 判定 LLM 可用，主模式不误判。"""
        with mock.patch.object(config, "POLISH_API_KEY", ""), \
             mock.patch.object(config, "ENHANCE_API_KEY", ""), \
             mock.patch.object(config, "COMPRESSION_API_KEY", "sk-comp-only"):
            self.assertFalse(llm.is_available("full"))
            self.assertFalse(llm.is_available("polish"))
            self.assertFalse(llm.is_available("enhance"))
            self.assertTrue(llm.is_available("back_translate"))
            self.assertTrue(llm.is_available("detect"))


class TestLocalRulesAndDictionaries(unittest.TestCase):
    def test_no_corruption_of_shi_compound_words(self):
        text = "但是该方法是否有效，只是初步结论，于是我们不是盲目推广，而是进一步验证。"
        for seed in range(30):
            out = local_rules.humanize(text, rng=local_rules.random.Random(seed))
            for word in ("但是", "是否", "只是", "于是", "不是", "而是"):
                self.assertIn(word, out, f"seed={seed} 破坏了词汇 {word}: {out}")

    def test_no_corruption_of_adverb_substrings(self):
        text = "非常规实验条件下，该指标相当于基准值的两倍，并在特别行政区开展调研。"
        out = local_rules.adjust_words(text, rng=local_rules.random.Random(0))
        self.assertIn("非常规", out)
        self.assertIn("相当于", out)
        self.assertIn("特别行政区", out)

    def test_no_chinese_prefix_on_english_or_connector_sentences(self):
        en_text = "This paper proposes a lightweight spatiotemporal graph network for urban traffic forecasting."
        zh_conn = "因此，所提架构在低资源场景下依然能够保持较低的推理延迟与较高的预测精度。"
        for seed in range(40):
            out_en = local_rules.apply_local_rules(en_text, mode="full", seed=seed)[0]
            self.assertFalse(re.search(r"[\u4e00-\u9fff]", out_en), f"英文段被混入中文: {out_en}")
            out_zh = local_rules.apply_local_rules(zh_conn, mode="full", seed=seed)[0]
            self.assertNotIn("认为，因此", out_zh)
            self.assertNotIn("而言，因此", out_zh)
            self.assertNotIn("上看，因此", out_zh)

    def test_protected_terms_preserved(self):
        text = "本研究采用深度学习与Transformer框架在PyTorch中完成特征提取和分类实验，准确率提升显著。"
        out = local_rules.synonym_substitute(text, prob=1.0, rng=local_rules.random.Random(42))
        for term in ("深度学习", "Transformer", "PyTorch", "特征提取", "分类", "实验", "准确率"):
            self.assertIn(term, out, f"核心术语被破坏: {term} -> {out}")

    def test_academic_synonyms_preserve_collocations(self):
        text = "为了这一目标，该系统采用Python实现，并在实验结果中验证了其关键作用与优势。"
        out = local_rules.synonym_substitute(text, prob=1.0, rng=local_rules.random.Random(1))
        self.assertNotIn("实验结论", out)
        self.assertNotIn("为了能够这一目标", out)
        self.assertNotIn("Python达成", out)
        self.assertNotIn("关键功能", out)

    def test_ai_blacklist_replacements_do_not_retrigger_metrics(self):
        for src, dst in vocabulary_blacklist.AI_HIGH_FREQ_REPLACEMENTS.items():
            for bad in vocabulary_blacklist.AI_HIGH_FREQ_WORDS:
                self.assertNotIn(bad, dst, f"替换值 '{src}->{dst}' 仍包含黑名单词 '{bad}'")
            for pat in vocabulary_blacklist.AI_CLICHE_PATTERNS:
                self.assertIsNone(re.search(pat, dst), f"替换值 '{src}->{dst}' 仍命中八股正则 '{pat}'")

    def test_ai_blacklist_replacement_works(self):
        text = "总的来说，该模型在实际部署中至关重要，能够显著提升整体识别精度。"
        changed = False
        for seed in range(20):
            out = local_rules.humanize(text, rng=local_rules.random.Random(seed))
            if "总的来说" not in out or "至关重要" not in out or "显著提升" not in out:
                changed = True
                break
        self.assertTrue(changed, "AI 高频词未被替换")

    def test_no_self_contradiction_with_blacklist(self):
        for phrase in local_rules.RESEARCHER_PHRASES:
            for bad in vocabulary_blacklist.AI_HIGH_FREQ_WORDS:
                self.assertNotIn(bad, phrase, f"规则与黑名单自相矛盾: {phrase} 包含 {bad}")

    def test_sentence_transform_safe_on_purpose_clauses(self):
        purpose = "对图像进行预处理以消除噪声。"
        self.assertEqual(local_rules.sentence_transform(purpose), purpose)

        clean = "对实验数据进行统计分析。"
        self.assertEqual(local_rules.sentence_transform(clean), "针对实验数据开展统计分析。")

        keep = "这是一个具有重要参考价值的目标，需要检验其是否符合规范的要求。"
        out = local_rules.sentence_transform(keep)
        self.assertIn("这是一个具有重要参考价值的目标", out)
        self.assertIn("是否符合规范的要求", out)


class TestCommercialAIMetrics(unittest.TestCase):
    def test_no_literal_ellipsis_in_high_freq_words(self):
        for w in vocabulary_blacklist.AI_HIGH_FREQ_WORDS:
            self.assertNotIn("...", w, f"AI_HIGH_FREQ_WORDS 包含无效字面量省略号: {w}")

    def test_cliche_patterns_match_real_text(self):
        text = "随着人工智能的快速发展，在数字化转型的今天，该算法起到了重要作用。"
        hits = ai_metrics.detect_ai_patterns(text)
        cliches = [h for h in hits if h["type"] == "八股句式"]
        self.assertGreaterEqual(len(cliches), 2)

    def test_english_sentence_splitting_and_burstiness(self):
        en_para = (
            "Fig. 1 shows an accuracy of 95.3% (Smith et al. 2024). "
            "It converges rapidly. "
            "Furthermore, we conduct comprehensive ablation studies across three public benchmarks to verify generalization."
        )
        sents = ai_metrics.split_bilingual_sentences(en_para)
        self.assertEqual(len(sents), 3, f"英文分句数量异常: {sents}")
        stats = ai_metrics.sentence_stats(en_para)
        self.assertEqual(stats["num_sentences"], 3)
        self.assertGreater(stats["burstiness"], 0.2)

    def test_long_text_mattr_does_not_collapse(self):
        para = (
            "本研究针对城市交通流预测问题构建了时空图卷积网络。"
            "模型结合道路拓扑结构与历史拥堵特征，通过门控循环单元捕获时间演化规律。"
            "在公开数据集上的对比实验表明，该方法在高峰时段的均方根误差低于传统基线。"
        )
        short_div = ai_metrics.lexical_diversity(para)
        long_div = ai_metrics.lexical_diversity(para * 10)
        self.assertGreater(long_div["ttr"], 0.45)
        self.assertAlmostEqual(short_div["ttr"], long_div["ttr"], delta=0.25)

    def test_human_empirical_paragraph_vs_ai_cliche_paragraph(self):
        """严谨人类实证段应显著低于 20%（轻度），典型 AI 八股段应高于 60%（高危），且知网预估 > 万方预估。"""
        human_para = (
            "实验在单张 RTX 4090 GPU 上训练 120 个轮次，初始学习率设为 0.001（采用余弦退火调整）。"
            "如表 2 与图 3(a) 所示，引入跨尺度门控后，KITTI 验证集上的 mAP 由 86.4% 提高到 91.2%（p < 0.01），"
            "单帧推理延迟仅增加 1.8 ms [14]。不过在极端夜间低照度样本里，远距小目标仍偶有漏检。"
        )
        ai_para = (
            "随着人工智能技术的迅猛发展，深度学习在计算机视觉领域扮演着至关重要的角色。"
            "首先，多层次特征提取能够全方位捕捉图像的局部与全局语义信息；"
            "其次，注意力机制与主干网络的深度融合进一步显著提升了模型的表征能力；"
            "最后，多维度协同优化策略为复杂场景理解注入了强劲动力。"
            "综上所述，本研究具有重要的理论意义与广阔的现实应用价值。"
        )
        rep_h = ai_metrics.analyze_paragraphs([human_para])
        rep_a = ai_metrics.analyze_paragraphs([ai_para])

        self.assertLess(rep_h["score"], 20.0, f"人类实证段被误判偏高: {rep_h}")
        self.assertEqual(rep_h["level"], "轻度")

        self.assertGreaterEqual(rep_a["score"], 60.0, f"典型 AI 段检出偏低: {rep_a}")
        self.assertEqual(rep_a["level"], "高危")
        self.assertGreater(
            rep_a["platform_estimates"]["cnki"],
            rep_a["platform_estimates"]["wanfang"],
        )

    def test_normal_academic_polishing_does_not_inflate_low_risk_text(self):
        """偶发出现 '在此基础上'、'针对…开展…分析'、'深入' 不应导致人类低风险文本暴涨 10+ 分。"""
        raw_human = (
            "实验采集了 360 组桥梁振动加速度样本（采样率 200 Hz）[8]。"
            "对比图 4 可知，当环境温差超过 15 ℃ 时，一阶固有频率漂移约 2.4%，但阻尼比变化较小。"
        )
        polished_human = (
            "实验共采集 360 组桥梁振动加速度样本（采样率设为 200 Hz）[8]。"
            "在此基础上，针对实测频谱数据开展深入统计分析；对比图 4 可知，当环境温差超过 15 ℃ 时，一阶固有频率漂移约 2.4%，但阻尼比波动依然较小。"
        )
        s_before = ai_metrics.analyze_paragraphs([raw_human])["score"]
        s_after = ai_metrics.analyze_paragraphs([polished_human])["score"]
        self.assertLess(s_before, 20.0)
        self.assertLess(s_after, 20.0)
        self.assertLess(s_after - s_before, 4.0, f"常规学术润色引发异常涨分: {s_before} -> {s_after}")

    def test_reference_section_and_items_excluded_from_score(self):
        """参考文献章节标题及文献条目应自动排除，不计入有效正文字数与疑似率。"""
        paras = [
            "实验在公开数据集上取得了 92.5% 的准确率（p < 0.05），详见表 1 [1-2]。然而在强噪声干扰下仍需改进。",
            "参考文献",
            "[1] Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need[C]//Advances in Neural Information Processing Systems. 2017: 5998-6008.",
            "[2] 张三, 李四. 基于深度学习的复杂场景目标检测综述[J]. 计算机学报, 2023, 46(5): 1012-1028. DOI:10.11897/SP.J.1016.",
        ]
        rep = ai_metrics.analyze_paragraphs(paras)
        self.assertEqual(len(rep["paragraphs"]), 4)
        self.assertFalse(rep["paragraphs"][0]["excluded"])
        self.assertTrue(rep["paragraphs"][1]["excluded"])
        self.assertTrue(rep["paragraphs"][2]["excluded"])
        self.assertTrue(rep["paragraphs"][3]["excluded"])
        self.assertEqual(rep["effective_chars"], len(paras[0]))

    def test_llm_deep_detect_fusion(self):
        """启用 LLM 深度语义复核回调时，应与本地统计分加权融合并标记 deep_detect_used=True。"""
        para = "该研究围绕系统架构展开了多层次分析，通过模块间协同机制改善整体运行表现。"
        rep_stat = ai_metrics.analyze_paragraphs([para])
        rep_deep = ai_metrics.analyze_paragraphs([para], llm_scorer=lambda _: {0: 0.90})
        self.assertTrue(rep_deep["deep_detect_used"])
        self.assertGreater(rep_deep["score"], rep_stat["score"] + 15.0)

    def test_v3_stealth_llm_detection_vs_human_humanities(self):
        """v3.0 应精准识别零显性套话的 DeepSeek/GPT-4o 隐蔽学术段落，同时不误伤人文社科一手史料与自然论述。"""
        deepseek_stem = (
            "在复杂城市交通网络中，节点间的动态空间依赖关系往往随时间推移呈现出较强的非平稳演化态势。"
            "传统基于静态邻接矩阵的图卷积网络难以有效捕捉突发交通事件引发的局部拥堵传播效应，进而限制了模型在中长期预测任务中的泛化表现。"
            "针对上述问题，本文提出了一种融合多尺度时间门控与自适应拓扑学习的时空表征架构，通过动态更新节点关联权重以刻画路网状态的时变耦合规律，为高精度交通流预测提供了更为稳健的建模支撑。"
        )
        gpt4o_en = (
            "Graph neural networks have emerged as a powerful paradigm for modeling relational dependencies across irregular domains. "
            "However, conventional message-passing architectures remain susceptible to over-smoothing when stacking multiple propagation layers, thereby degrading node-level discriminative capacity. "
            "To address this limitation, we introduce an adaptive residual gating mechanism that selectively preserves high-frequency structural signals while maintaining computational efficiency across large-scale benchmarks."
        )
        human_archival = (
            "翻开清代徽州文书，最先跳出来的往往不是宏大的宗族规训，而是几文钱的田赋尾欠。"
            "乾隆二十三年休宁县的一纸阄书里，兄弟三人为了屋后半亩竹园的界址争执不下，最后请来族长画押，却在契尾留了一句颇耐人寻味的批注：“日后倘有生枝，惟原中是问。”"
            "这种带着烟火气的民间契约实践，恰恰戳破了以往学界对宗族法“铁板一块”的刻板想象。"
        )
        r_ds = ai_metrics.analyze_paragraphs([deepseek_stem])
        r_en = ai_metrics.analyze_paragraphs([gpt4o_en])
        r_hu = ai_metrics.analyze_paragraphs([human_archival])

        self.assertGreaterEqual(r_ds["score"], 60.0, f"隐蔽 DeepSeek 理工段漏检: {r_ds}")
        self.assertGreaterEqual(r_en["score"], 60.0, f"隐蔽 GPT-4o 英文段漏检: {r_en}")
        self.assertLess(r_hu["score"], 15.0, f"人类史料叙事段误报: {r_hu}")

    def test_v3_non_body_exclusions_toc_caption_formula_numbered_refs(self):
        """目录点线行、图表题注、独立公式与带章节编号的参考文献标题应全部自动排除。"""
        paras = [
            "1.2 时空图网络架构设计 .................... 14",
            "图 3-1 不同信噪比下模型预测误差箱线图",
            "$$\\mathcal{L}_{total} = \\mathcal{L}_{pred} + \\lambda \\mathcal{L}_{reg}$$",
            "实验在公开数据集上取得了 92.5% 的准确率（p < 0.05），详见表 1 [1]。不过极端样本仍有小幅偏差。",
            "五、参考文献",
            "[1] Vaswani A, et al. Attention is all you need[C]//NeurIPS. 2017: 5998-6008.",
        ]
        rep = ai_metrics.analyze_paragraphs(paras)
        excl_flags = [p["excluded"] for p in rep["paragraphs"]]
        self.assertEqual(excl_flags, [True, True, True, False, True, True])

    def test_v3_cross_paragraph_syntactic_opening_cloning(self):
        """连续多段使用相同句法框架（如『在…中，』）但字面词头不同，应检出跨段句法起笔雷同。"""
        p1 = "在城市交通调度中，路网流量在早晚高峰之间存在明显差异，局部路口常出现短时排队。"
        p2 = "在电力负荷预测中，气温骤变往往引起居民用电曲线剧烈抬升，给调峰带来不小压力。"
        p3 = "在仓储物流拣选中，订单波峰集中到达容易造成通道拥堵，影响分拣台整体周转效率。"
        single_score = ai_metrics.score_paragraph(p1)["ai_prob"]
        multi_rep = ai_metrics.analyze_paragraphs([p1, p2, p3])
        self.assertTrue(
            any("起笔句法框架雷同" in r for r in multi_rep["paragraphs"][0]["reasons"]),
            f"未检出跨段句法框架克隆: {multi_rep['paragraphs'][0]['reasons']}",
        )
        self.assertGreater(multi_rep["paragraphs"][0]["ai_prob"], single_score + 3.0)

    def test_v3_local_de_ai_reduces_stealth_zh_and_en_significantly(self):
        """离线本地降AI引擎（v3.0）应能显著降低隐蔽中英文 AI 段与重度套话段的风险，且不残留标点病句。"""
        cases = [
            (
                "在复杂城市交通网络中，节点间的动态空间依赖关系往往随时间推移呈现出较强的非平稳演化态势。"
                "传统基于静态邻接矩阵的图卷积网络难以有效捕捉突发交通事件引发的局部拥堵传播效应，进而限制了模型在中长期预测任务中的泛化表现。"
                "针对上述问题，本文提出了一种融合多尺度时间门控与自适应拓扑学习的时空表征架构，通过动态更新节点关联权重以刻画路网状态的时变耦合规律，为高精度交通流预测提供了更为稳健的建模支撑。"
            ),
            (
                "Graph neural networks have emerged as a powerful paradigm for modeling relational dependencies across irregular domains. "
                "However, conventional message-passing architectures remain susceptible to over-smoothing when stacking multiple propagation layers, thereby degrading node-level discriminative capacity. "
                "To address this limitation, we introduce an adaptive residual gating mechanism that selectively preserves high-frequency structural signals while maintaining computational efficiency across large-scale benchmarks."
            ),
        ]
        for orig in cases:
            before = ai_metrics.score_paragraph(orig)["ai_prob"]
            rew, changes = local_rules.apply_local_rules(orig, mode="reduce_ai", seed=42)
            after = ai_metrics.score_paragraph(rew)["ai_prob"]
            self.assertTrue(changes)
            self.assertLess(after, before - 35.0, f"降幅不足: {before}% -> {after}% | {rew}")
            self.assertNotIn("，。", rew)
            self.assertNotIn("。。", rew)


class TestPipelineAndLLM(unittest.TestCase):
    def test_is_title_does_not_skip_long_numbered_body_paragraph(self):
        self.assertTrue(pipeline._is_title("第一章 绪论"))
        self.assertTrue(pipeline._is_title("1.2 相关研究现状"))
        long_body = "1. 实验结果表明，在不同噪声水平下所提方法均保持了较高的鲁棒性与预测精度，且计算开销维持在可控范围内。"
        self.assertFalse(pipeline._is_title(long_body))
        conclusion_body = "结论部分进一步验证了多尺度特征融合模块在复杂场景中的有效性，并对后续研究方向进行了展望。"
        self.assertFalse(pipeline._is_title(conclusion_body))

    def test_english_long_paragraph_splits_correctly(self):
        sent = "This experiment evaluates latency across multiple hardware platforms under varying batch sizes."
        long_en = " ".join([sent] * 20)
        chunks = pipeline._split_long(long_en, limit=400)
        self.assertGreater(len(chunks), 3)
        for c in chunks:
            self.assertLessEqual(len(c), 400)

    def test_table_and_reference_rows_are_skipped_without_rewriting(self):
        ref_line = "[1] He K, Zhang X, Ren S, et al. Deep residual learning for image recognition[C]//CVPR. IEEE, 2016: 770-778."
        segs = pipeline.process_document(
            [
                "【表格】模型 | 准确率",
                "这是一段用于测试正文改写的较长学术段落，需要验证其正常进入本地引擎处理。",
                "参考文献",
                ref_line,
            ],
            mode="reduce_ai",
        )
        self.assertEqual(len(segs), 4)
        self.assertTrue(segs[0]["is_table"])
        self.assertTrue(segs[0]["skipped"])
        self.assertTrue(segs[2]["is_title"])
        self.assertTrue(segs[3]["is_reference"])
        self.assertTrue(segs[3]["skipped"])
        self.assertEqual(segs[3]["rewritten"], ref_line)

    def test_skip_low_risk_manual_opt_in(self):
        """默认不跳过低风险段；手动开启 skip_low_risk=True 时，安全段原样保留而高风险段正常改写。"""
        safe_para = (
            "实验在 RTX 4090 上训练 100 轮（学习率 0.0005）[6]。"
            "由图 2 可见，测试集 RMSE 由 4.82 降至 3.19（p < 0.01），但极端雨雪样本仍存在约 3.1% 的偏差。"
        )
        ai_para = (
            "总的来说，随着人工智能的快速发展，该模型在实际部署中扮演着重要角色，"
            "不仅全方位增强了特征表达，而且显著提升了整体性能，具有重要的理论意义。"
        )
        # 默认 skip_low_risk=False：不做低风险跳过标记
        segs_default = pipeline.process_document([safe_para, ai_para], mode="reduce_ai", skip_low_risk=False)
        self.assertFalse(segs_default[0].get("low_risk_skipped", False))

        # 手动开启 skip_low_risk=True：安全段保留，高危段改写
        segs_guarded = pipeline.process_document([safe_para, ai_para], mode="reduce_ai", skip_low_risk=True)
        self.assertTrue(segs_guarded[0]["low_risk_skipped"])
        self.assertEqual(segs_guarded[0]["rewritten"], safe_para)
        self.assertFalse(segs_guarded[1].get("low_risk_skipped", False))

    def test_back_translate_mode_wired(self):
        with mock.patch.object(llm, "is_available", return_value=True), \
             mock.patch.object(config, "FORCE_LOCAL", False), \
             mock.patch.object(llm, "back_translate", return_value="回译后的学术文本。") as mocked:
            segs = pipeline.process_document(
                ["这是一段长度足够的中文学术实验描述，用于验证多引擎回译模式是否已正确接入管线。"],
                mode="back_translate",
            )
            self.assertEqual(len(segs), 1)
            self.assertEqual(segs[0]["rewritten"], "回译后的学术文本。")
            self.assertIn("LLM多引擎回译降AI", segs[0]["changes"])
            mocked.assert_called_once()

    def test_de_ai_checklist_injected(self):
        prompt = llm._with_de_ai_checklist("基础提示词")
        self.assertIn("AI 写作模式", prompt)
        self.assertNotIn("vocabulary_blacklist", prompt)


class TestDeepDetectConsistency(unittest.TestCase):
    """深度语义复核：预检与「处理前」口径一致、温度为 0、跳过低风险段使用融合分。"""

    PARAS = [
        "该研究围绕系统架构展开了多层次分析，通过模块间协同机制改善整体运行表现，并对关键环节进行了梳理与归纳。",
        "实验在 RTX 4090 上训练 100 轮（学习率 0.0005）[6]。由图 2 可见，测试集 RMSE 由 4.82 降至 3.19（p < 0.01）。",
        "随着数字化转型的不断深入，平台治理模式正在发生深刻变化，多主体协同成为提升治理效能的重要路径。",
    ]

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self._db_path = Path(self._td.name) / "test_cache.sqlite3"
        self.calls = []
        self.counter = {"n": 0}

        def fake_chat(model, key, base, system_prompt, user_content, temperature=0.7, timeout=180, max_retries=2, **kwargs):
            # 模拟云端模型每次调用都会给出不同分数（随机波动）
            self.calls.append({"temperature": temperature, "content": user_content})
            self.counter["n"] += 1
            n_items = len(re.findall(r"^\[(\d+)\]", user_content, re.MULTILINE))
            base_p = 40 + self.counter["n"] * 13
            items = ",".join(f'{{"i":{i},"p":{min(98, base_p + i)}}}' for i in range(n_items))
            return f'{{"scores":[{items}]}}'

        self.patches = [
            mock.patch.object(llm, "_DETECT_CACHE_DB", self._db_path),
            mock.patch.object(llm, "_DETECT_DB_READY", None),
            mock.patch.object(config, "ENHANCE_API_KEY", "sk-test"),
            mock.patch.object(config, "FORCE_LOCAL", False),
            mock.patch.object(llm, "_chat", side_effect=fake_chat),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self._td.cleanup()

    def test_sqlite_cache_persists_and_isolates_by_base_url(self):
        """SQLite 持久化缓存应跨重启生效，并按 BASE_URL 隔离不同服务商。"""
        k1 = llm._detect_cache_key("https://api.deepseek.com", "deepseek-chat", self.PARAS[0])
        k2 = llm._detect_cache_key("https://api.siliconflow.cn/v1", "deepseek-chat", self.PARAS[0])
        self.assertNotEqual(k1, k2)

        rep1 = pipeline.detect_document(self.PARAS, deep_detect=True)
        # 模拟重启：重置 _DETECT_DB_READY 但保留磁盘 SQLite 文件
        llm._DETECT_DB_READY = None
        calls_before = len(self.calls)
        rep2 = pipeline.detect_document(self.PARAS, deep_detect=True)
        self.assertEqual(rep1["score"], rep2["score"])
        self.assertEqual(len(self.calls), calls_before)

    def test_partial_timeout_surfaces_explicit_note(self):
        """若深度复核仍有部分段落未返回，报告 notes 应明确提示回退数量。"""
        rep = ai_metrics.analyze_paragraphs(self.PARAS, llm_scorer=lambda _: {0: 0.55})
        self.assertEqual(rep["deep_detect_missing_count"], 2)
        self.assertTrue(any("2 段" in n and "回退" in n for n in rep["notes"]))

    def test_closed_loop_guard_retries_and_reverts_when_degraded(self):
        """降AI模式下若改写明显劣化（>=25%且高于原文+2%），应定向精修；精修有效则采纳，仍劣化则回滚原段。"""
        orig = "实验采集了 360 组桥梁振动样本（采样率 200 Hz）[8]。对比图 4 可知，温差超 15 ℃ 时频率漂移约 2.4%。"
        bad_rewrite = (
            "随着桥梁工程技术的迅猛发展，监测工作扮演着至关重要的角色。"
            "首先，系统全方位采集数据；其次，多维度融合显著提升了精度；最后，综上所述具有重要理论意义。"
        )
        good_refined = "实验实测 360 组桥梁振动数据（200 Hz）[8]。由图 4 看出，温差大于 15 ℃ 会引发约 2.4% 的频偏。"

        # 场景 A：定向精修把高危改写拉回低风险 → 采纳精修稿
        with mock.patch.object(llm, "enhance", return_value=bad_rewrite), \
             mock.patch.object(llm, "targeted_de_ai", return_value=good_refined) as mocked_ref:
            segs_a = pipeline.process_document([orig], mode="enhance", deep_detect=False)
            mocked_ref.assert_called_once()
            self.assertEqual(segs_a[0]["rewritten"], good_refined)
            self.assertIn("定向降AI精修", segs_a[0]["changes"])
            self.assertFalse(segs_a[0].get("guard_reverted", False))

        # 场景 B：定向精修仍然高危劣化 → 自动回滚保底原段
        with mock.patch.object(llm, "enhance", return_value=bad_rewrite), \
             mock.patch.object(llm, "targeted_de_ai", return_value=bad_rewrite + "总而言之至关重要。"):
            segs_b = pipeline.process_document([orig], mode="enhance", deep_detect=False)
            self.assertEqual(segs_b[0]["rewritten"], orig)
            self.assertTrue(segs_b[0].get("guard_reverted", False))
            self.assertTrue(segs_b[0]["skipped"])

        # 场景 C：polish（仅润色）不触发降AI回滚门控
        with mock.patch.object(llm, "polish", return_value=bad_rewrite):
            segs_c = pipeline.process_document([orig], mode="polish", deep_detect=False)
            self.assertEqual(segs_c[0]["rewritten"], bad_rewrite)
            self.assertFalse(segs_c[0].get("guard_reverted", False))

        # 场景 D：原高危段落（>=42%）首轮已下降但仍顽固残留（>=38%），应自动触发二轮靶向攻坚并采纳更优稿
        high_ai_orig = (
            "随着人工智能技术的迅猛发展，深度学习在计算机视觉领域扮演着至关重要的角色。"
            "首先，多层次特征提取能够全方位捕捉图像的局部与全局语义信息；"
            "其次，注意力机制与主干网络的深度融合进一步显著提升了模型的表征能力；"
            "最后，多维度协同优化策略为复杂场景理解注入了强劲动力。"
            "综上所述，本研究具有重要的理论意义与广阔的现实应用价值。"
        )
        pass1_still_mid = (
            "在计算机视觉框架中，多尺度特征提取模块往往呈现出较强的表征能力。"
            "传统网络难以有效捕捉复杂背景下的边缘细节特征，进而限制了模型的泛化表现。"
            "针对上述问题，本文提出了一种融合空间门控与通道交互的协同架构，通过动态分配权重以刻画局部语义关联，为高精度目标识别提供了更为稳健的支撑。"
        )
        pass2_clean = (
            "面对复杂背景干扰，传统视觉主干网常丢失细碎边缘。为此，本研究将空间门控与通道交互结合，按输入纹理动态调整特征权重。"
            "在多组遮挡场景实测中，局部语义响应更为清晰，误检明显减少。"
        )
        with mock.patch.object(llm, "enhance", return_value=pass1_still_mid), \
             mock.patch.object(llm, "targeted_de_ai", return_value=pass2_clean) as mocked_p2:
            segs_d = pipeline.process_document([high_ai_orig], mode="enhance", deep_detect=False)
            mocked_p2.assert_called_once()
            self.assertEqual(segs_d[0]["rewritten"], pass2_clean)
            self.assertIn("二轮靶向攻坚降AI", segs_d[0]["changes"])
            self.assertFalse(segs_d[0].get("guard_reverted", False))

    def test_precheck_and_before_report_are_identical(self):
        """同一份原文：预检分 == 处理前分，且第二次不再请求大模型。"""
        rep1 = pipeline.detect_document(self.PARAS, deep_detect=True)
        calls_after_first = len(self.calls)
        rep2 = pipeline.detect_document(self.PARAS, deep_detect=True)

        self.assertTrue(rep1["deep_detect_used"])
        self.assertEqual(rep1["score"], rep2["score"])
        self.assertEqual(rep1["platform_estimates"], rep2["platform_estimates"])
        self.assertEqual(
            [p["ai_prob"] for p in rep1["paragraphs"]],
            [p["ai_prob"] for p in rep2["paragraphs"]],
        )
        self.assertEqual(len(self.calls), calls_after_first, "命中缓存后不应重复调用大模型")

    def test_deep_detect_uses_zero_temperature(self):
        pipeline.detect_document(self.PARAS, deep_detect=True)
        self.assertTrue(self.calls)
        self.assertTrue(all(c["temperature"] == 0.0 for c in self.calls))

    def test_partial_batch_failure_is_retried(self):
        """模型只返回部分段落评分时，缺失段落应自动补发一次而不是静默回退。"""
        llm.clear_detect_cache()
        responses = iter([
            '{"scores":[{"i":0,"p":70}]}',            # 首次只回了 1/3
            '{"scores":[{"i":0,"p":55},{"i":1,"p":60}]}',  # 补发剩余 2 段
        ])
        with mock.patch.object(llm, "_chat", side_effect=lambda *a, **k: next(responses)):
            scores = llm.assess_paragraphs_ai_risk(self.PARAS)
        self.assertEqual(set(scores.keys()), {0, 1, 2})

    def test_skip_low_risk_uses_fused_precheck_probability(self):
        """统计分偏低但大模型判为高疑似的段落，开启深度复核时不应被当作安全段跳过。"""
        llm.clear_detect_cache()
        safe_like = self.PARAS[1]
        stat_only = ai_metrics.score_paragraph(safe_like)["ai_prob"]
        self.assertLess(stat_only, pipeline.LOW_RISK_THRESHOLD)

        with mock.patch.object(llm, "_chat", return_value='{"scores":[{"i":0,"p":95}]}'):
            segs = pipeline.process_document([safe_like], mode="reduce_ai", skip_low_risk=True, deep_detect=True)
        self.assertFalse(segs[0].get("low_risk_skipped", False))
        self.assertGreaterEqual(segs[0]["before_prob"], pipeline.LOW_RISK_THRESHOLD)


class TestDocumentIOAndAPI(unittest.TestCase):
    @unittest.skipUnless(_HAS_DOCX, "当前 Python ABI 与 .deps/lxml 不匹配")
    def test_docx_table_retention_and_dominant_run_formatting(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.docx"
            dst = Path(td) / "dst.docx"
            doc = Document()
            doc.add_paragraph("第一章 绪论")
            p = doc.add_paragraph()
            r0 = p.add_run("摘要：")
            r0.bold = True
            r1 = p.add_run("这是一个用于测试正文改写与局部样式保护的较长学术段落，包含实验设置与分析说明。")
            r1.bold = False
            tbl = doc.add_table(rows=2, cols=2)
            tbl.cell(0, 0).text = "模型"
            tbl.cell(0, 1).text = "准确率"
            tbl.cell(1, 0).text = "Baseline"
            tbl.cell(1, 1).text = "91.2%"
            doc.save(str(src))

            paras, _ = document_io.read_document(str(src))
            self.assertEqual(len(paras), 4)
            self.assertTrue(paras[2].startswith(document_io.TABLE_ROW_PREFIX))

            segments = pipeline.process_document(paras, mode="reduce_ai")
            segments[1]["rewritten"] = "改写后的学术正文段落，应继承正常正文非加粗样式并完整保留实验数据表。"
            segments[1]["skipped"] = False

            document_io.write_word_docx(segments, str(dst), mode="clean", source_docx=str(src))

            out_doc = Document(str(dst))
            self.assertEqual(out_doc.paragraphs[1].text, "改写后的学术正文段落，应继承正常正文非加粗样式并完整保留实验数据表。")
            non_empty_runs = [r for r in out_doc.paragraphs[1].runs if r.text]
            self.assertEqual(len(non_empty_runs), 1)
            self.assertFalse(bool(non_empty_runs[0].bold))
            self.assertEqual(len(out_doc.tables), 1)
            self.assertEqual(out_doc.tables[0].cell(1, 1).text, "91.2%")

    @unittest.skipUnless(_HAS_FASTAPI, "当前 Python ABI 与 .deps/pydantic_core 不匹配")
    def test_api_detect_and_process_flow(self):
        client = TestClient(app_module.app)

        self.assertEqual(client.get("/downloads/..%2F.env").status_code, 400)
        self.assertEqual(client.get("/downloads/app.py").status_code, 400)
        self.assertEqual(client.get("/downloads/result_00000000.docx").status_code, 404)

        r = client.post("/api/process", data={"text": "测试文本", "mode": "unknown"})
        self.assertEqual(r.status_code, 400)
        r = client.post("/api/process", data={"text": "测试文本", "mode": "reduce_ai", "output_mode": "evil"})
        self.assertEqual(r.status_code, 400)

        sample = (
            "随着人工智能技术的迅猛发展，该模型在视觉识别中扮演着重要角色。"
            "首先，它全方位捕捉局部特征；其次，多维度融合显著提升了精度；最后，综上所述具有重要意义。"
        )
        det = client.post("/api/detect", data={"text": sample, "deep_detect": "false"})
        self.assertEqual(det.status_code, 200)
        det_body = det.json()
        self.assertTrue(det_body["ok"])
        self.assertIn("platform_estimates", det_body["report"])
        self.assertGreater(len(det_body["report"]["paragraphs"]), 0)

        r = client.post(
            "/api/process",
            data={"text": sample, "mode": "reduce_ai", "output_mode": "compare", "skip_low_risk": "true"},
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["ok"])
        dl = client.get(body["download_url"])
        self.assertEqual(dl.status_code, 200)
        self.assertGreater(len(dl.content), 100)
        (app_module.OUTPUT_DIR / body["download_name"]).unlink(missing_ok=True)


class TestScheme1AndRobertaThreePath(unittest.TestCase):
    """v4.0 方案一（Noisy-OR/提纲体/全篇均质上浮）+ 方案三第二路（RoBERTa二分类）+ 第三路（可解释诊断）测试。"""

    def test_v4_pure_ai_full_article_with_bullets_and_numbers_detected_high(self):
        """零显性套话、带分点冒号、顿号三连及编造数据的纯 AI 全文应被判为高危（>=60%），人类多段实证文应 <15%。"""
        pure_ai = [
            "1. 系统架构",
            "本系统采用模块化分层架构设计，主要包括数据采集层、特征处理层与故障诊断层三个核心模块。各层级之间通过标准化消息队列实现解耦交互，确保系统在高并发场景下具备良好的扩展性与稳定性。",
            "1. **数据采集层**：主要负责对原始工业传感器采集的振动、温度与电流信号执行缺失值插补、异常点剔除与归一化映射。",
            "2. **特征处理层**：主要负责利用小波包分解与滑动窗口统计提取时域、频域与时频域多维特征，有效过滤高频环境噪声。",
            "3. **故障诊断层**：主要负责结合时空注意力网络对关键部件健康状态进行动态评估，依次完成异常评分计算、故障类型定位与维护预警输出。",
            "注意力机制的核心思想是通过计算查询向量与键向量之间的相关性权重，对值向量进行加权求和。具体计算过程分为三个步骤：首先将输入序列映射为 Q、K、V 矩阵，随后通过缩放点积计算注意力分布，最后经过 Softmax 归一化得到输出特征。",
            "实验在公开轴承数据集上开展对比测试，批量大小设为 64 [1]。实验结果表明，本文所提方法取得了 94.2% 的准确率，较基线模型提升了 3.8%，如图 1 所示，验证了所提架构的有效性与稳健性。",
        ]
        pure_human = [
            "实验在单张 RTX 4090 GPU 上训练 120 个轮次，初始学习率设为 0.001（采用余弦退火调整）。如表 2 与图 3(a) 所示，引入跨尺度门控后，KITTI 验证集上的 mAP 由 86.4% 提高到 91.2%（p < 0.01），单帧推理延迟仅增加 1.8 ms [14]。不过在极端夜间低照度样本里，远距小目标仍偶有漏检。",
            "为什么夜间漏检总集中在 60 米以外？排查坏例发现，问题并不在检测头，而在主干浅层的下采样步幅。前两层连续两次 2x 降采样后，原本只有 9×11 像素的尾灯轮廓彻底糊进背景噪声里。后来把第一层步幅改成 1，显存暴涨 3.4 GB，训练速度腰斩，只能折中换成可变形空洞卷积。",
            "翻开清代徽州文书，最先跳出来的往往不是宏大的宗族规训，而是几文钱的田赋尾欠。乾隆二十三年休宁县的一纸阄书里，兄弟三人为了屋后半亩竹园的界址争执不下，最后请来族长画押，却在契尾留了一句颇耐人寻味的批注：“日后倘有生枝，惟原中是问。”这种带着烟火气的民间契约实践，恰恰戳破了以往学界对宗族法“铁板一块”的刻板想象。",
        ]
        rep_ai = ai_metrics.analyze_paragraphs(pure_ai)
        rep_hu = ai_metrics.analyze_paragraphs(pure_human)

        self.assertGreaterEqual(rep_ai["score"], 60.0, f"纯 AI 全文仍漏检偏低: {rep_ai['score']}%")
        self.assertEqual(rep_ai["level"], "高危")
        self.assertLess(rep_hu["score"], 15.0, f"人类多段原创文被误伤: {rep_hu['score']}%")
        self.assertEqual(rep_hu["level"], "轻度")

    def test_v4_roberta_label_resolution_and_sliding_window(self):
        """校验 chinese-roberta-wwm-ext 各类 id2label 自动解析与 512-token 重叠滑窗切片。"""
        self.assertEqual(roberta_detector.resolve_ai_label_index({0: "human", 1: "AI"}), 1)
        self.assertEqual(roberta_detector.resolve_ai_label_index({0: "Human", 1: "ChatGPT"}), 1)
        self.assertEqual(roberta_detector.resolve_ai_label_index({0: "LABEL_0", 1: "LABEL_1"}), 1)
        self.assertEqual(roberta_detector.resolve_ai_label_index({0: "AI", 1: "human"}), 0)

        ids = list(range(1100))
        chunks = roberta_detector._chunk_token_ids(ids, max_content_tokens=510, stride=256)
        self.assertEqual(len(chunks), 4)
        self.assertEqual(chunks[0][0], 0)
        self.assertEqual(chunks[-1][-1], 1099)
        self.assertAlmostEqual(roberta_detector._aggregate_window_probs([0.2, 0.8]), 0.70 * 0.5 + 0.30 * 0.8, places=4)

    def test_v4_roberta_graceful_fallback_and_three_path_fusion(self):
        """未部署 RoBERTa 权重时应零报错优雅降级；第二路就绪时应完成三路融合并保留第三路可解释诊断。"""
        with mock.patch.object(config, "ENABLE_ROBERTA_DETECTOR", "false"):
            st = roberta_detector.get_status()
            self.assertFalse(st["enabled"])
            self.assertFalse(st["ready"])
            self.assertEqual(roberta_detector.assess_paragraphs_ai_risk(["测试段落长度大于十五个字用于检测。"]), {})

        para = "该系统通过分层模块设计实现多源数据采集与特征提取，保证了整体流程的稳定运行。"
        with mock.patch.object(roberta_detector, "is_available", return_value=True), \
             mock.patch.object(roberta_detector, "assess_paragraphs_ai_risk", return_value={0: 0.92}), \
             mock.patch.object(roberta_detector, "get_status", return_value={"enabled": True, "ready": True, "model_source": "models/roberta-aigc-zh", "device": "cpu", "reason": "ok"}):
            rep = pipeline.detect_document([para], deep_detect=False, use_roberta=True)

        self.assertTrue(rep["roberta_used"])
        self.assertIn("RoBERTa语义分类", rep["fusion_architecture"])
        self.assertGreaterEqual(rep["score"], 70.0)
        p0 = rep["paragraphs"][0]
        self.assertEqual(p0["roberta_prob"], 92.0)
        self.assertTrue(any("RoBERTa语义分类置信度" in r for r in p0["reasons"]))
        self.assertIn("outline", p0["features"])

    def test_p0_title_subtitle_cover_and_cjk_subheadings_protected(self):
        """P0：主标题、破折号副标题、封面院系学号栏、（一）（二）二级标题与「参考资料」必须 100% 原样跳过不改写。"""
        paras = [
            "从“一栋小楼”到“一座转折之城”",
            "——遵义会议会址保护传承长征精神的实践观察与青年担当",
            "学院：印刷与包装工程学院                     班级：包装三班",
            "姓名：测试同学                                 学号：253030327",
            "（一）保护：科学修缮与分级分类并重",
            "（二）专业本领：把“会做什么”变成“能讲什么”",
            "这是一段正常长度的正文段落，包含具体研究说明，需要进入改写管线而非被标题规则误跳过。",
            "参考资料",
            "[1] 新华社. 遵义会议会址保护性修缮基本完成[EB/OL]. 新华网, 2026-09-29.",
        ]
        rep = ai_metrics.analyze_paragraphs(paras)
        self.assertEqual(
            [p["excluded"] for p in rep["paragraphs"]],
            [True, True, True, True, True, True, False, True, True],
        )
        segs = pipeline.process_document(paras, mode="reduce_ai")
        for idx in (0, 1, 2, 3, 4, 5, 7, 8):
            self.assertTrue(segs[idx]["skipped"], f"非正文第 {idx} 段未被跳过: {segs[idx]}")
            self.assertEqual(segs[idx]["rewritten"], paras[idx])
        self.assertFalse(segs[6]["is_title"])

    def test_p0_length_and_citation_circuit_breaker(self):
        """P0：大模型把短段幻觉扩写超 128% 或丢失引用角标 [1]/精确数据时，熔断器必须拦截。"""
        orig = "实验在公开数据集上完成对比测试，批量大小设为 64 [1]。实测准确率为 94.2%，较基线提升 3.8%。"
        hallucinated = orig + "此外，我们可以进一步展开长达数百字的背景铺垫与衍生讨论。" * 6
        lost_cite = "实验在公开数据集上完成对比测试，批量大小设为 64。实测准确率为 94.2%，较基线提升 3.8%。"
        clean_ok = "公开数据集测试采用 64 批量大小 [1]，实测准确率达到 94.2%，比传统基线高出 3.8%。"

        self.assertFalse(pipeline._is_rewrite_valid(orig, hallucinated))
        self.assertFalse(pipeline._is_rewrite_valid(orig, lost_cite))
        self.assertTrue(pipeline._is_rewrite_valid(orig, clean_ok))

    def test_p1_p2_best_of_2_avoids_slang_and_picks_cleaner_candidate(self):
        """P1/P2：高危段首轮若残留较高或出现伪口语，自适应 Best-of-2 应自动采样策略 B 并择优采纳干净学术稿。"""
        high_ai = (
            "随着人工智能技术的迅猛发展，深度学习在复杂系统建模中扮演着至关重要的角色。"
            "首先，多层次特征提取能够全方位捕捉局部与全局语义信息；"
            "其次，注意力机制与主干网络的深度融合显著提升了表征能力；"
            "最后，综上所述本研究具有重要的理论意义与现实应用价值。"
        )
        cand1_slang_high = (
            "在复杂系统建模中，多层次特征提取能够有效捕捉局部信息，这类活儿眼下还得守住基本精度。"
            "首先将输入特征映射到高维空间，随后通过融合机制提升表征能力，最后为下游任务提供支撑。"
        )
        cand2_clean = (
            "复杂系统建模常受限于局部细节与全局结构难以兼顾，多层次特征提取正是为了拆解这一矛盾。"
            "结合注意力权重与主干网络后，模型在多组场景下的表征区分度明显增强。这一思路也为后续工程落地留出了优化空间。"
        )
        replies = iter([cand1_slang_high, cand2_clean])
        with mock.patch.object(llm, "is_available", return_value=True), \
             mock.patch.object(config, "FORCE_LOCAL", False), \
             mock.patch.object(llm, "enhance", side_effect=lambda *a, **k: next(replies)) as mocked_enh, \
             mock.patch.object(llm, "targeted_de_ai", return_value=cand2_clean), \
             mock.patch.object(llm, "back_translate", return_value=cand2_clean):
            segs = pipeline.process_document([high_ai], mode="enhance", deep_detect=False)
            self.assertEqual(mocked_enh.call_count, 2)
            self.assertEqual(segs[0]["rewritten"], cand2_clean)
            self.assertIn("LLM双策略择优降AI", segs[0]["changes"])

    def test_p2_local_rules_deconstructs_outline_and_triple_enum_article(self):
        """P2：离线本地规则引擎应能拆解提纲分点体与顿号三连并列，显著拉低纯 AI 提纲全文风险。"""
        pure_ai = [
            "1. 系统架构",
            "本系统采用模块化分层架构设计，主要包括数据采集层、特征处理层与故障诊断层三个核心模块。各层级之间通过标准化消息队列实现解耦交互，确保系统在高并发场景下具备良好的扩展性与稳定性。",
            "1. **数据采集层**：主要负责对原始工业传感器采集的振动、温度与电流信号执行缺失值插补、异常点剔除与归一化映射。",
            "2. **特征处理层**：主要负责利用小波包分解与滑动窗口统计提取时域、频域与时频域多维特征，有效过滤高频环境噪声。",
            "3. **故障诊断层**：主要负责结合时空注意力网络对关键部件健康状态进行动态评估，依次完成异常评分计算、故障类型定位与维护预警输出。",
            "注意力机制的核心思想是通过计算查询向量与键向量之间的相关性权重，对值向量进行加权求和。具体计算过程分为三个步骤：首先将输入序列映射为 Q、K、V 矩阵，随后通过缩放点积计算注意力分布，最后经过 Softmax 归一化得到输出特征。",
            "实验在公开轴承数据集上开展对比测试，批量大小设为 64 [1]。实验结果表明，本文所提方法取得了 94.2% 的准确率，较传统基线模型提升了 3.8%，验证了所提架构的有效性与稳健性。",
        ]
        before = ai_metrics.analyze_paragraphs(pure_ai)["score"]
        segs = pipeline.process_document(pure_ai, mode="reduce_ai")
        after_paras = [s["rewritten"] for s in segs]
        after = ai_metrics.analyze_paragraphs(after_paras)["score"]
        self.assertGreaterEqual(before, 60.0)
        self.assertLess(after, before - 35.0, f"离线降AI对提纲分点全文降幅不足: {before}% -> {after}%")
        self.assertIn("[1]", after_paras[-1])
        self.assertIn("94.2%", after_paras[-1])

    def test_v5_semantic_reconstruct_two_stage_isolation_and_high_entropy(self):
        """v5.0 两步语义脱壳冷启动重构：阶段2不应见到AI原句外壳，且应启用高熵采样与惩罚参数。"""
        orig = "研究方法上，本文以政策文件和权威媒体的公开报道为依据，辅以案例分析，并结合课堂所学的历史唯物主义和文化建设相关理论进行阐释 [1]。"
        calls = []

        def fake_chat(model, key, base, sys_p, user_p, **kwargs):
            calls.append({"sys": sys_p, "user": user_p, "kwargs": kwargs})
            if len(calls) == 1:
                return "- 材料：政策文件与权威媒体公开报道 [1]\n- 方法：案例分析、历史唯物主义与文化建设理论"
            return "本文所涉政策文本与事实素材取自公开文件及主流媒体报道 [1]，行文穿插具体案例，并直接借用历史唯物主义与文化建设原理加以剖析。"

        with mock.patch.object(config, "ENHANCE_API_KEY", "sk-test"), \
             mock.patch.object(llm, "_chat", side_effect=fake_chat):
            out = llm.enhance(orig, deep_reconstruct=True)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["kwargs"].get("temperature"), 0.15)
        self.assertNotIn("研究方法上，本文以", calls[1]["user"])
        self.assertIn("事实与论点原子清单", calls[1]["user"])
        self.assertGreaterEqual(calls[1]["kwargs"].get("temperature", 0.0), 0.90)
        self.assertGreater(calls[1]["kwargs"].get("frequency_penalty", 0.0), 0.0)
        self.assertIn("[1]", out)

    def test_v5_pass3_cross_lingual_escalation_for_ultra_stubborn_para(self):
        """二轮攻坚后仍 >=45% 的超顽固段，应自动触发三轮跨语言破壳并择优采纳更低风险稿。"""
        orig = (
            "随着人工智能技术的迅猛发展，深度学习在复杂系统建模中扮演着至关重要的角色。"
            "首先，多层次特征提取能够全方位捕捉局部与全局语义信息；"
            "其次，注意力机制与主干网络的深度融合显著提升了表征能力；"
            "最后，综上所述本研究具有重要的理论意义与现实应用价值。"
        )
        still_high = (
            "在复杂系统建模框架中，多层次特征提取模块往往呈现出较强的表征态势。"
            "传统网络难以有效捕捉复杂背景下的局部细节特征，进而限制了模型的泛化表现。"
            "针对上述问题，本文提出了一种融合空间门控与注意力交互的架构，通过动态更新权重以刻画全局关联，为高精度预测提供了更为稳健的支撑。"
        )
        bt_clean = (
            "复杂系统建模常因局部细节与全局结构难以同时兼顾而受限。多层次特征提取正是为了拆解这一矛盾，"
            "并在引入空间门控与注意力交互后，使不同尺度的特征权重能够随输入内容自适应调整。"
            "这一做法打破了原有主干网的视野局限，整体预测表现随之趋稳。"
        )
        with mock.patch.object(llm, "is_available", return_value=True), \
             mock.patch.object(config, "FORCE_LOCAL", False), \
             mock.patch.object(llm, "enhance", return_value=still_high), \
             mock.patch.object(llm, "targeted_de_ai", return_value=still_high + " "), \
             mock.patch.object(llm, "back_translate", return_value=bt_clean) as mocked_bt:
            segs = pipeline.process_document([orig], mode="enhance", deep_detect=False)
            mocked_bt.assert_called_once()
            self.assertEqual(segs[0]["rewritten"], bt_clean)
            self.assertIn("三轮跨语言破壳降AI", segs[0]["changes"])


if __name__ == "__main__":
    unittest.main()
