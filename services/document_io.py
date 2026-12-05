# -*- coding: utf-8 -*-
"""文档输入输出：读取 txt/md/docx/pdf，输出 Word (.docx)。

核心能力：
- read_document：统一解析多格式文档为「段落列表」（.docx 表格行以 TABLE_ROW_PREFIX 标记，供管线跳过改写但在对照模式下完整保留）
- write_word_docx：把改写结果写回 Word，支持
  * clean 模式：只输出改写后文本；若传入原 .docx 路径，则安全原地替换正文段落并保留原文档样式、表格、公式与图片
  * compare 模式：原文/改写对照，改写处红色高亮
"""
from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Dict, List, Tuple

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor

SUPPORTED_EXTS = {".txt", ".md", ".markdown", ".docx", ".pdf"}
TABLE_ROW_PREFIX = "【表格】"

# 含公式、图片、嵌入对象或域代码（文献引用/交叉引用）的段落，不执行破坏性原地覆盖
_COMPLEX_XML_TAGS = {"oMath", "oMathPara", "drawing", "pict", "fldSimple", "fldChar", "object"}

# 中英文混排段落拆分正则（保留标题/换行）
_SPLIT_RE = re.compile(r"(?:\r?\n)+")


def _split_paragraphs(text: str) -> List[str]:
    """把纯文本按空行/换行拆成段落，过滤纯空白。"""
    parts = _SPLIT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def _read_txt(path: Path) -> List[str]:
    return _split_paragraphs(path.read_text(encoding="utf-8", errors="ignore"))


def _read_docx(path: Path) -> List[str]:
    """读取 Word 正文段落及表格行（表格行加前缀标记，管线跳过改写以保护实验数据，同时在对照版与纯表格文档中可见）。"""
    doc = Document(str(path))
    paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                paras.append(f"{TABLE_ROW_PREFIX}{' | '.join(cells)}")
    return paras


def _read_pdf(path: Path) -> List[str]:
    try:
        from pypdf import PdfReader
    except Exception as e:
        raise RuntimeError(f"读取 PDF 需要安装 pypdf：{e}")
    reader = PdfReader(str(path))
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    return _split_paragraphs(text)


def read_document(path: str) -> Tuple[List[str], Dict]:
    """读取文档，返回 (段落列表, 元信息)。"""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".txt", ".md", ".markdown"):
        paras = _read_txt(p)
    elif ext == ".docx":
        paras = _read_docx(p)
    elif ext == ".pdf":
        paras = _read_pdf(p)
    else:
        raise ValueError(f"不支持的格式：{ext}（支持 {sorted(SUPPORTED_EXTS)}）")

    total = sum(len(x) for x in paras)
    meta = {
        "filename": p.name,
        "ext": ext,
        "paragraphs": len(paras),
        "total_chars": total,
    }
    return paras, meta


def _diff_spans(original: str, rewritten: str) -> List[Tuple[str, bool]]:
    """用 SequenceMatcher 找出改写后文本中「被改动」的片段。

    返回 [(text, is_changed)]，is_changed=True 的片段在 Word 里标红。
    """
    sm = difflib.SequenceMatcher(None, original, rewritten, autojunk=False)
    spans: List[Tuple[str, bool]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            spans.append((rewritten[j1:j2], False))
        else:
            if j2 > j1:
                spans.append((rewritten[j1:j2], True))
    return spans


def _add_para(doc: Document, text: str, runs: List[Tuple[str, bool]] | None = None,
              bold: bool = False, color: RGBColor | None = None,
              italic: bool = False, size: float = 11):
    p = doc.add_paragraph()
    if runs:
        for seg, changed in runs:
            r = p.add_run(seg)
            if changed:
                r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
                r.bold = True
            else:
                r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    else:
        r = p.add_run(text)
        if bold:
            r.bold = True
        if color:
            r.font.color.rgb = color
        if italic:
            r.italic = True
    for r in p.runs:
        r.font.size = Pt(size)
    return p


def _has_complex_xml(paragraph) -> bool:
    """检测段落内是否包含公式、图片、嵌入对象或 Word 域代码（如参考文献交叉引用）。"""
    for elem in paragraph._p.iter():
        tag = elem.tag.rsplit("}", 1)[-1] if isinstance(elem.tag, str) else ""
        if tag in _COMPLEX_XML_TAGS:
            return True
    return False


def _replace_paragraph_text_safely(paragraph, rewritten: str) -> None:
    """安全原地替换段落文本：
    - 含公式/图片/域代码的段落保持原样，防止破坏学术排版元素；
    - 选用正文中字数最多的主 Run 作为样式模板，避免继承段首短加粗前缀或上标格式；
    - 同步清空超链接内部 Run 文本，避免超链接内容重复残留。
    """
    if _has_complex_xml(paragraph):
        return

    text_runs = list(paragraph.runs)
    hyperlink_runs = []
    for hlink in getattr(paragraph, "hyperlinks", []):
        hyperlink_runs.extend(list(hlink.runs))

    if text_runs:
        dominant = max(text_runs, key=lambda r: len(r.text))
        dominant.text = rewritten
        for r in text_runs:
            if r is not dominant:
                r.text = ""
        for r in hyperlink_runs:
            r.text = ""
    elif hyperlink_runs:
        dominant = max(hyperlink_runs, key=lambda r: len(r.text))
        dominant.text = rewritten
        for r in hyperlink_runs:
            if r is not dominant:
                r.text = ""
    else:
        paragraph.text = rewritten


def _write_clean_preserving_docx(segments: List[Dict], source_docx: str, output_path: str) -> str:
    """基于原 .docx 安全原地替换已改写的正文段落，保留原有样式、标题层级、表格、公式与图片。"""
    doc = Document(source_docx)
    non_empty_paras = [p for p in doc.paragraphs if p.text.strip()]
    body_segments = [s for s in segments if not s.get("is_table", False)]
    for p, seg in zip(non_empty_paras, body_segments):
        if seg.get("skipped", False):
            continue
        rewritten = seg.get("rewritten", "")
        if rewritten and rewritten != p.text.strip():
            _replace_paragraph_text_safely(p, rewritten)
    doc.save(output_path)
    return output_path


def write_word_docx(
    segments: List[Dict],
    output_path: str,
    mode: str = "compare",
    title: str = "AI 学术写作助手 · 改写结果",
    source_docx: str | None = None,
) -> str:
    """把改写结果写为 Word。

    segments: [{original, rewritten, changes(list[str]), skipped, is_title, is_table}] 列表
    mode:
      - clean：只输出改写后文本（若提供 source_docx 则保留原排版、样式、公式与表格）
      - compare：原文(灰) + 改写(黑，改动处红)，逐段对照
    """
    if mode == "clean" and source_docx and Path(source_docx).is_file():
        return _write_clean_preserving_docx(segments, source_docx, output_path)

    doc = Document()

    # 标题
    h = doc.add_heading(title, level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 说明段
    if mode == "compare":
        note = doc.add_paragraph()
        r = note.add_run("说明：灰色为原文，黑色为改写，红色加粗为改动之处。")
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0x80, 0x80, 0x80)

    for seg in segments:
        original = seg.get("original", "")
        rewritten = seg.get("rewritten", "")
        skipped = seg.get("skipped", False)
        is_title = seg.get("is_title", False)
        is_table = seg.get("is_table", False)

        if not original.strip() and not rewritten.strip():
            continue

        if mode == "clean":
            if skipped:
                _add_para(doc, original, size=11)
            else:
                _add_para(doc, rewritten, size=11)
        else:
            if is_title:
                _add_para(doc, original, bold=True, size=12)
                continue
            if is_table:
                _add_para(doc, f"〔表格保留〕{original.removeprefix(TABLE_ROW_PREFIX)}",
                          italic=True, color=RGBColor(0x60, 0x60, 0x60), size=10)
                continue
            if seg.get("is_reference"):
                _add_para(doc, f"〔参考文献保留〕{original}",
                          italic=True, color=RGBColor(0x60, 0x60, 0x60), size=10)
                continue
            if seg.get("low_risk_skipped"):
                _add_para(doc, f"〔低风险安全段保留〕{original}",
                          italic=True, color=RGBColor(0x60, 0x60, 0x60), size=10.5)
                continue
            if seg.get("guard_reverted"):
                _add_para(doc, f"〔择优保留原段〕{original}",
                          italic=True, color=RGBColor(0x60, 0x60, 0x60), size=10.5)
                continue
            if skipped:
                _add_para(doc, f"〔未修改〕{original}", italic=True,
                          color=RGBColor(0x60, 0x60, 0x60), size=10.5)
                continue
            _add_para(doc, original, italic=True, color=RGBColor(0x80, 0x80, 0x80), size=10)
            spans = _diff_spans(original, rewritten)
            _add_para(doc, rewritten, runs=spans, size=11)
            doc.add_paragraph()

    doc.save(output_path)
    return output_path


def export_compare_txt(segments: List[Dict], output_path: str) -> str:
    """导出纯文本对照版（可选）。"""
    lines = []
    for seg in segments:
        o = seg.get("original", "")
        r = seg.get("rewritten", "")
        if seg.get("is_table"):
            lines.append(f"[表格保留] {o.removeprefix(TABLE_ROW_PREFIX)}")
        elif seg.get("skipped"):
            lines.append(f"[未修改] {o}")
        elif seg.get("is_title"):
            lines.append(f"\n{o}")
        else:
            lines.append(f"【原文】{o}")
            lines.append(f"【改写】{r}")
            lines.append("")
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")
    return output_path
