#!/usr/bin/env python3
"""AudioTools 桌面版后端适配入口（一次性 worker）。

协议：stdin 读一行 JSON 请求，stdout 逐行写 NDJSON 事件，任务结束后进程退出。

    {"protocol": 1, "op": "defaults"}
    {"protocol": 1, "op": "transcribe", "params": {"ref_audio": "...", "device": "auto"}}
    {"protocol": 1, "op": "clone", "params": {...}, "out_dir": "...", "out_name": "..."}
    {"protocol": 1, "op": "translate", "params": {"text": "...", "prompt": "..."}}
    {"protocol": 1, "op": "srt", "params": {...}, "out_dir": "...", "out_name": "..."}

事件：

    {"event": "ready", ...}
    {"event": "log", "time": "HH:MM:SS", "level": "INFO", "message": "..."}
    {"event": "result", "kind": "audio" | "text" | "srt" | "defaults", ...}
    {"event": "done", "elapsed_sec": 1.2}
    {"event": "error", "message": "...", "detail": "..."}

设计约定：
- stdout 只用于协议；Python 日志统一由 _NdjsonHandler 写 stdout，引擎输出已被
  src.audiocpp 捕获，不会污染。
- 每个任务一个进程，不常驻、不监听端口；父进程杀掉进程组即可连同引擎子进程
  一起结束。
- 这里只做参数适配，推理与编排全部调用现有 src/ 函数，与 web.py 同源。
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import traceback
from datetime import datetime

# ── 日志与协议输出 ─────────────────────────────────────────

_EMIT_LOCK = threading.Lock()


def emit(payload: dict) -> None:
    """写一行 NDJSON 到 stdout；父进程已退出时静默结束。"""
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    try:
        with _EMIT_LOCK:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
    except (BrokenPipeError, OSError):
        # 父进程关闭了管道：任务已无意义，直接退出，避免 finally 里再写。
        os._exit(0)


class _NdjsonHandler(logging.Handler):
    """把 logging 记录变成协议 log 事件。"""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        emit({
            "event": "log",
            "time": datetime.now().strftime("%H:%M:%S"),
            "level": record.levelname,
            "message": message,
        })


def _setup_logging() -> None:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    root.addHandler(_NdjsonHandler())
    try:
        from src import _quiet_hf_logs
        _quiet_hf_logs()
    except Exception:
        pass


# ── 参数适配 ───────────────────────────────────────────────


def _device(value) -> str:
    """auto/空 → ""（由引擎自选后端），其余原样。"""
    text = str(value or "").strip().lower()
    return "" if text in ("", "auto") else text


def _language(value) -> str | None:
    text = str(value or "").strip()
    return None if text in ("", "Auto", "auto") else text


def _out_name(value) -> str:
    name = os.path.basename(str(value or "audio").strip()) or "audio"
    return name


def _read_hotwords() -> str:
    from src.config import SRT_HOTWORDS, SRT_HOTWORDS_FILE

    if SRT_HOTWORDS_FILE:
        try:
            with open(SRT_HOTWORDS_FILE, encoding="utf-8") as f:
                text = f.read().strip()
            if text:
                return text
        except OSError:
            pass
    return SRT_HOTWORDS or ""


def _write_hotwords(text: str) -> None:
    from src.config import SRT_HOTWORDS_FILE

    if not SRT_HOTWORDS_FILE:
        return
    try:
        with open(SRT_HOTWORDS_FILE, "w", encoding="utf-8") as f:
            f.write((text or "").strip() + "\n")
    except OSError as exc:
        logging.getLogger("audio-tools-desktop").warning(
            "热词记录写入失败（%s）: %s", SRT_HOTWORDS_FILE, exc)


def _op_defaults() -> None:
    from src.audiocpp import _find_built_binary
    from src.config import (
        AUDIOCPP_BIN,
        SRT_ASR,
        SRT_BREAK_ON_COMMA,
        SRT_ENUM_COMMA_AS_SPACE,
        SRT_ITN,
        SRT_LLM,
        SRT_LLM_MODE,
        SRT_MAX_BLOCK_SECONDS,
        SRT_MAX_GAP_SECONDS,
        SRT_MAX_LINES,
        SRT_MAX_LINE_WIDTH,
        SRT_MIN_BLOCK_SECONDS,
        SRT_MIN_CUE_WIDTH,
        SRT_PUNCTUATION,
        SRT_VAD_MERGE_GAP,
        SRT_VAD_MIN_SPEECH,
        TTS_MODEL,
    )
    from src.hymt2 import default_prompt

    engine_built = bool(AUDIOCPP_BIN and os.path.isfile(AUDIOCPP_BIN))
    if not engine_built:
        try:
            engine_built = bool(_find_built_binary())
        except Exception:
            engine_built = False

    emit({
        "event": "result",
        "kind": "defaults",
        "data": {
            "models": ["omnivoice", "indextts2", "fireredtts3", "cosyvoice3",
                       "moss_tts_local", "qwen3_tts", "fish_audio",
                       "auk", "auk_flash"],
            "devices": ["auto", "cuda", "mps", "cpu", "xpu"],
            "languages": ["Auto", "zh", "en", "yue", "ja", "ko"],
            "srt_backends": ["qwen3_asr", "sensevoice"],
            "tts_model": TTS_MODEL or "omnivoice",
            "srt_asr": SRT_ASR or "qwen3_asr",
            "hotwords": _read_hotwords(),
            "prompt": default_prompt(),
            "project_root": os.path.dirname(os.path.abspath(__file__)),
            "python": sys.executable,
            "engine_built": engine_built,
            "srt": {
                "vad_merge_gap": float(SRT_VAD_MERGE_GAP),
                "vad_min_speech": float(SRT_VAD_MIN_SPEECH),
                "itn": bool(SRT_ITN),
                "punctuation": bool(SRT_PUNCTUATION),
                "enum_comma_space": bool(SRT_ENUM_COMMA_AS_SPACE),
                "break_on_comma": bool(SRT_BREAK_ON_COMMA),
                "llm_mode": (SRT_LLM_MODE if SRT_LLM else "off"),
                "max_line_width": int(SRT_MAX_LINE_WIDTH),
                "max_lines": int(SRT_MAX_LINES),
                "min_cue_width": int(SRT_MIN_CUE_WIDTH),
                "max_block_seconds": float(SRT_MAX_BLOCK_SECONDS),
                "max_gap_seconds": float(SRT_MAX_GAP_SECONDS),
                "min_block_seconds": float(SRT_MIN_BLOCK_SECONDS),
            },
        },
    })


def _op_transcribe(params: dict) -> None:
    from src import Config
    from src.sensevoice import _transcribe_ref

    ref_audio = str(params.get("ref_audio") or "")
    if not ref_audio or not os.path.isfile(ref_audio):
        raise ValueError("请提供有效的参考音频文件")
    cfg = Config(ref_audio=ref_audio, device=_device(params.get("device")))
    logger = logging.getLogger("audio-tools-desktop")
    text = _transcribe_ref(cfg, logger)
    emit({"event": "result", "kind": "text", "text": text or ""})


def _op_clone(params: dict, out_dir: str, out_name: str) -> None:
    from src import Config
    from src.pipeline import synthesize

    text = str(params.get("text") or "").strip()
    if not text:
        raise ValueError("未输入待合成文本")
    ref_audio = str(params.get("ref_audio") or "")
    if not ref_audio or not os.path.isfile(ref_audio):
        raise ValueError("请提供有效的参考音频文件")

    try:
        draw = int(params.get("draw_count") or 2)
    except (TypeError, ValueError):
        draw = 2
    draw = max(1, min(draw, 8))

    cfg = Config(
        tts_model=str(params.get("tts_model") or "").strip() or "omnivoice",
        device=_device(params.get("device")),
    )
    language = _language(params.get("language"))
    ref_text = str(params.get("ref_text") or "").strip() or None
    logger = logging.getLogger("audio-tools-desktop")
    os.makedirs(out_dir, exist_ok=True)

    for index in range(draw):
        if index:
            logger.info("第 %d/%d 次抽卡 …", index + 1, draw)
        result = synthesize(
            cfg, logger,
            text=text,
            language=language,
            ref_audio=ref_audio,
            ref_text=ref_text,
            out_dir=out_dir,
            out_name=out_name,
        )
        logger.info("第 %d/%d 个结果完成: %s（%.1f 秒）",
                    index + 1, draw, os.path.basename(result.out_path),
                    result.duration_sec)
        emit({
            "event": "result",
            "kind": "audio",
            "index": index,
            "path": result.out_path,
            "duration_sec": round(float(result.duration_sec), 3),
        })


def _op_translate(params: dict) -> None:
    from src.hymt2 import translate

    text = str(params.get("text") or "").strip()
    if not text:
        raise ValueError("未输入待翻译文案")
    prompt = str(params.get("prompt") or "").strip() or None
    logger = logging.getLogger("audio-tools-desktop")
    out = translate(text=text, prompt=prompt, logger=logger)
    emit({"event": "result", "kind": "text", "text": out})


def _op_srt(params: dict, out_dir: str, out_name: str) -> None:
    from src import Config
    from src.subtitle import subtitles

    audio = str(params.get("audio") or "")
    if not audio or not os.path.isfile(audio):
        raise ValueError("请提供有效的音频文件（wav）")

    hotwords = str(params.get("hotwords") or "").strip()
    _write_hotwords(hotwords)

    cfg = Config(
        device=_device(params.get("device")),
        srt_asr=str(params.get("asr_backend") or "").strip(),
        srt_audio=audio,
        srt_hotwords=hotwords,
        language=_language(params.get("language")) or "",
    )
    logger = logging.getLogger("audio-tools-desktop")
    os.makedirs(out_dir, exist_ok=True)

    def _float(key, default=None):
        value = params.get(key)
        if value is None or value == "":
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _int(key, default=None):
        value = params.get(key)
        if value is None or value == "":
            return default
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    logger.info("生成字幕（ASR 模型 %s）…",
                cfg.srt_asr or "qwen3_asr")
    result = subtitles(
        cfg, logger,
        audio=audio,
        out_dir=out_dir,
        out_name=out_name,
        asr_backend=cfg.srt_asr or None,
        itn=bool(params.get("itn")),
        punctuation=bool(params.get("punctuation")),
        enum_comma_space=bool(params.get("enum_comma_space")),
        break_on_comma=bool(params.get("break_on_comma")),
        llm_mode=str(params.get("llm_mode") or "off"),
        vad_merge_gap=_float("vad_merge_gap"),
        vad_min_speech=_float("vad_min_speech"),
        max_line_width=_int("max_line_width"),
        max_lines=_int("max_lines"),
        min_cue_width=_int("min_cue_width"),
        max_block_seconds=_float("max_block_seconds"),
        max_gap_seconds=_float("max_gap_seconds"),
        min_block_seconds=_float("min_block_seconds"),
    )
    logger.info("字幕完成：%d 条（%s）→ %s",
                len(result.cues), result.asr_backend,
                os.path.basename(result.srt_path))
    emit({
        "event": "result",
        "kind": "srt",
        "path": result.srt_path,
        "text": result.srt_text,
        "cues": len(result.cues),
        "asr_backend": result.asr_backend,
        "duration_sec": round(float(result.duration_sec), 3),
    })


def _dispatch(req: dict) -> None:
    op = str(req.get("op") or "").strip().lower()
    params = req.get("params") or {}
    if not isinstance(params, dict):
        raise ValueError("params 必须是对象")
    out_dir = str(req.get("out_dir") or "").strip()
    out_name = _out_name(req.get("out_name"))

    if op == "defaults":
        _op_defaults()
    elif op == "transcribe":
        _op_transcribe(params)
    elif op == "clone":
        if not out_dir:
            raise ValueError("clone 缺少 out_dir")
        _op_clone(params, out_dir, out_name)
    elif op == "translate":
        _op_translate(params)
    elif op == "srt":
        if not out_dir:
            raise ValueError("srt 缺少 out_dir")
        _op_srt(params, out_dir, out_name)
    else:
        raise ValueError("未知 op: %s" % (op or "<空>"))


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
        sys.stderr.reconfigure(encoding="utf-8", newline="\n")
    except Exception:
        pass

    _setup_logging()
    emit({
        "event": "ready",
        "protocol": 1,
        "pid": os.getpid(),
        "python": sys.executable,
        "cwd": os.getcwd(),
    })

    started = time.time()
    try:
        raw = sys.stdin.readline()
        if not raw.strip():
            raise ValueError("缺少请求 JSON")
        req = json.loads(raw)
        if not isinstance(req, dict):
            raise ValueError("请求必须是 JSON 对象")
        _dispatch(req)
        emit({"event": "done", "elapsed_sec": round(time.time() - started, 2)})
        return 0
    except Exception as exc:
        emit({
            "event": "error",
            "message": "%s: %s" % (type(exc).__name__, exc),
            "detail": traceback.format_exc()[-6000:],
        })
        return 1
    finally:
        try:
            from src.pipeline import release
            release()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
