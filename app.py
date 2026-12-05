# -*- coding: utf-8 -*-
"""AI 学术写作助手（重构版）—— FastAPI 入口。

核心能力：
1. 文档输入（txt / md / docx / pdf）与粘贴文本统一解析
2. 导入后预检（POST /api/detect）：对标知网/维普/万方段落级疑似 AI 率评估 + 可选 LLM 深度语义复核
3. 改写管线（POST /api/process）：7 种模式 + 可选跳过低风险段落 + Word 导出（clean / compare）

运行：
    pip install -r requirements.txt
    uvicorn app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import logging
import re
import time
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import config
from services import document_io, llm, pipeline, roberta_detector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("aipolish")

BASE_DIR = config.BASE_DIR
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
STATIC_DIR = BASE_DIR / "static"

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
OUTPUT_TTL_SECONDS = 24 * 3600       # 产物保留 24 小时
VALID_OUTPUT_MODES = {"compare", "clean"}
_SAFE_DOWNLOAD_RE = re.compile(r"^result_[0-9a-f]{8}\.docx$")

app = FastAPI(title="AI 学术写作助手", version="2.1.0")

MODE_LABELS = {
    "full": "全面优化（润色+降AI）",
    "polish": "仅润色",
    "enhance": "仅降AI",
    "academic": "学术优化（三维协同）",
    "back_translate": "多引擎回译降AI",
    "reduce_dup": "仅降重（本地规则）",
    "reduce_ai": "仅降AI（本地规则）",
}
DEFAULT_MODE = config.DEFAULT_MODE if config.DEFAULT_MODE in MODE_LABELS else "full"


def _cleanup_old_outputs() -> None:
    """清理超过保留期限的历史导出文件，防止磁盘持续增长。"""
    now = time.time()
    for p in OUTPUT_DIR.glob("result_*.docx"):
        try:
            if now - p.stat().st_mtime > OUTPUT_TTL_SECONDS:
                p.unlink(missing_ok=True)
        except OSError:
            pass


async def _parse_request_input(
    file: UploadFile | None,
    text: str,
) -> Tuple[List[str], Dict, Path | None, str]:
    """统一校验并解析上传文档或粘贴文本，返回 (段落列表, meta, 临时文件路径或None, 后缀)。"""
    if file is not None and file.filename:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in document_io.SUPPORTED_EXTS:
            raise HTTPException(400, f"不支持格式：{suffix}")
        content = await file.read()
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"文件过大，最大支持 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
        tmp = OUTPUT_DIR / f"upload_{uuid.uuid4().hex}{suffix}"
        tmp.write_bytes(content)
        try:
            paragraphs, meta = await run_in_threadpool(document_io.read_document, str(tmp))
        except Exception as e:
            tmp.unlink(missing_ok=True)
            logger.warning("文档解析失败 (%s): %s", file.filename, e)
            raise HTTPException(400, f"文档解析失败：{e}")
        meta["filename"] = Path(file.filename).name
        return paragraphs, meta, tmp, suffix
    elif text.strip():
        paragraphs = document_io._split_paragraphs(text)
        total = sum(len(x) for x in paragraphs)
        meta = {
            "filename": "粘贴文本",
            "ext": ".txt",
            "paragraphs": len(paragraphs),
            "total_chars": total,
        }
        return paragraphs, meta, None, ""
    else:
        raise HTTPException(400, "请上传文件或输入文本")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def api_status():
    """返回当前检测引擎三路运行状态（LLM 可用性 + 第二路 RoBERTa 语义检测头状态）。"""
    return JSONResponse({
        "ok": True,
        "llm_available": bool(llm.is_available("detect") and not config.FORCE_LOCAL),
        "roberta": roberta_detector.get_status(),
    })


@app.post("/api/detect")
async def detect(
    file: UploadFile | None = File(None),
    text: str = Form(""),
    deep_detect: bool = Form(False),
):
    """素材导入后先执行 AI 风险预检（段落级疑似率 + 知网/维普/万方参考口径）。"""
    tmp: Path | None = None
    try:
        paragraphs, meta, tmp, _ = await _parse_request_input(file, text)
        start = time.time()
        report = await run_in_threadpool(pipeline.detect_document, paragraphs, deep_detect)
        elapsed = round(time.time() - start, 2)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)

    logger.info(
        "预检完成: file=%s paragraphs=%d deep=%s elapsed=%.2fs score=%.1f%%",
        meta.get("filename"), len(paragraphs), deep_detect, elapsed, report["score"],
    )

    return JSONResponse({
        "ok": True,
        "meta": meta,
        "elapsed_sec": elapsed,
        "llm_available": bool(llm.is_available("detect") and not config.FORCE_LOCAL),
        "roberta": report.get("roberta_status") or roberta_detector.get_status(),
        "report": report,
    })


@app.post("/api/process")
async def process(
    file: UploadFile | None = File(None),
    text: str = Form(""),
    mode: str = Form(DEFAULT_MODE),
    output_mode: str = Form("compare"),
    skip_low_risk: bool = Form(False),
    deep_detect: bool = Form(False),
):
    """处理文档或文本，返回 Word 下载链接 + 改写前后同口径对比报告。"""
    if mode not in MODE_LABELS:
        raise HTTPException(400, f"未知 mode：{mode}")
    if output_mode not in VALID_OUTPUT_MODES:
        raise HTTPException(400, f"未知 output_mode：{output_mode}（仅支持 compare / clean）")

    _cleanup_old_outputs()

    tmp: Path | None = None
    try:
        paragraphs, meta, tmp, suffix = await _parse_request_input(file, text)

        start = time.time()
        segments = await run_in_threadpool(
            pipeline.process_document,
            paragraphs,
            mode,
            skip_low_risk,
            deep_detect,
        )
        elapsed = round(time.time() - start, 2)

        orig_paras = [s.get("original", "") for s in segments]
        # 保证改写后列表与原文逐段对齐（防止空改写导致段落错位）
        rew_paras = [s.get("rewritten") or s.get("original", "") for s in segments]
        rewritten_full = "\n\n".join(rew_paras)

        # 生成 Word（若上传的是 .docx 且为 clean 模式，保留原文档排版与表格）
        out_name = f"result_{uuid.uuid4().hex[:8]}.docx"
        out_path = OUTPUT_DIR / out_name
        source_docx = str(tmp) if (tmp is not None and suffix == ".docx" and output_mode == "clean") else None
        await run_in_threadpool(
            document_io.write_word_docx,
            segments,
            str(out_path),
            output_mode,
            source_docx=source_docx,
        )

        # 「处理前」与预检使用同一引擎 + 同一份深度复核缓存，结果与预检严格一致
        before = await run_in_threadpool(pipeline.detect_document, orig_paras, deep_detect)
        after = await run_in_threadpool(pipeline.detect_document, rew_paras, deep_detect)

        # 用报告中的同口径段落疑似率回填每段「处理前 → 处理后」，与顶部总分保持一致
        b_paras = before.get("paragraphs", [])
        a_paras = after.get("paragraphs", [])
        if len(b_paras) == len(segments) == len(a_paras):
            for seg, bp, ap in zip(segments, b_paras, a_paras):
                if seg.get("is_table") or seg.get("is_title") or seg.get("is_reference"):
                    continue
                if not bp.get("excluded"):
                    seg["before_prob"] = bp.get("ai_prob")
                if not ap.get("excluded"):
                    seg["after_prob"] = ap.get("ai_prob")
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)

    logger.info(
        "处理完成: mode=%s output_mode=%s skip_low=%s paragraphs=%d elapsed=%.2fs score=%.1f%%->%.1f%%",
        mode, output_mode, skip_low_risk, len(segments), elapsed, before["score"], after["score"],
    )

    return JSONResponse({
        "ok": True,
        "mode": mode,
        "mode_label": MODE_LABELS[mode],
        "skip_low_risk": skip_low_risk,
        "deep_detect": deep_detect,
        "meta": meta,
        "elapsed_sec": elapsed,
        "download_url": f"/downloads/{out_name}",
        "download_name": out_name,
        "segments": segments,
        "rewritten_text": rewritten_full,
        "before": before,
        "after": after,
    })


@app.get("/downloads/{name}")
def download(name: str):
    if not _SAFE_DOWNLOAD_RE.match(name):
        raise HTTPException(400, "非法文件名")
    output_root = OUTPUT_DIR.resolve()
    p = (output_root / name).resolve()
    if p.parent != output_root or not p.is_file():
        raise HTTPException(404, "文件不存在")
    return FileResponse(
        str(p),
        filename=name,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


# 静态资源（可选，供扩展 CSS/JS）
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
