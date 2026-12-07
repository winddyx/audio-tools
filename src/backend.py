#!/usr/bin/env python3
"""AudioTools 桌面应用的一次性后端 worker。

启动方式（由 Rust 前端调用）：

    python src/backend.py --app omnivoice

协议：stdin 读一行 JSON 请求，stdout 逐行写 NDJSON 事件，任务结束后退出。

    {"protocol": 1, "op": "transcribe", "params": {"ref_audio": "...", "device": "auto"}}
    {"protocol": 1, "op": "clone", "params": {...}, "out_dir": "...", "out_name": "..."}
    {"protocol": 1, "op": "translate", "params": {"text": "...", "prompt": "..."}}

事件：

    {"event": "ready", ...}
    {"event": "log", "time": "HH:MM:SS", "level": "INFO", "message": "..."}
    {"event": "result", "kind": "audio" | "text", ...}
    {"event": "done", "elapsed_sec": 1.2}
    {"event": "error", "message": "...", "detail": "..."}

设计约定：
- stdout 只用于协议；Python 日志统一由 _NdjsonHandler 写 stdout。
- 每个任务一个进程，不常驻、不监听端口；父进程杀掉进程组即可连同引擎
  子进程一起结束。
- 界面上的推理参数在这里转成同名环境变量，再导入核心模块；核心配置仍只从
  config/ 读取默认值，环境变量只覆盖本次任务。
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

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_EMIT_LOCK = threading.Lock()

# 界面参数 → 核心配置环境变量。每个应用只映射自己模型支持的参数。
_ENV_BY_APP = {
    "omnivoice": {
        "num_inference_steps": "OMNI_INFERENCE_STEPS",
        "guidance_scale": "OMNI_GUIDANCE_SCALE",
        "seed": "GEN_SEED",
    },
    "qwen3tts": {
        "temperature": "QWEN3TTS_TEMPERATURE",
        "top_p": "QWEN3TTS_TOP_P",
        "top_k": "QWEN3TTS_TOP_K",
        "repetition_penalty": "QWEN3TTS_REPETITION_PENALTY",
        "seed": "GEN_SEED",
    },
    "indextts2": {
        "top_k": "INDEXTTS_TOP_K",
        "top_p": "INDEXTTS_TOP_P",
        "temperature": "INDEXTTS_TEMPERATURE",
        "seed": "GEN_SEED",
    },
    "hymt": {
        "temperature": "HYMT2_TEMPERATURE",
        "top_p": "HYMT2_TOP_P",
        "top_k": "HYMT2_TOP_K",
        "repetition_penalty": "HYMT2_REPETITION_PENALTY",
        "max_tokens": "HYMT2_MAX_TOKENS",
        "chunk_chars": "HYMT2_CHUNK_CHARS",
    },
}


def emit(payload: dict) -> None:
    """写一行 NDJSON 到 stdout；父进程已退出时静默结束。"""
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    try:
        with _EMIT_LOCK:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
    except (BrokenPipeError, OSError):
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
    # 不在这里 import src：导入会加载 config 与模型模块，必须等界面参数
    # 写成环境变量之后再导入（见 _op_clone / _op_translate）。
    for name in ("httpx", "httpcore", "huggingface_hub", "urllib3",
                 "filelock", "fsspec"):
        logging.getLogger(name).setLevel(logging.WARNING)


def _app_id() -> str:
    """从 --app 或环境变量取应用 id；缺省 omnivoice。"""
    for index, arg in enumerate(sys.argv[1:]):
        if arg == "--app" and index + 2 <= len(sys.argv) - 1:
            return sys.argv[index + 2]
        if arg.startswith("--app="):
            return arg.split("=", 1)[1]
    return os.environ.get("AUDIOTOOLS_APP", "omnivoice")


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


def _apply_inference(app: str, params: dict) -> dict:
    """把界面推理参数写入环境变量（在导入核心模块之前调用），返回同样的值。

    环境变量是核心配置的覆盖入口；同时把 dictionary 传给 synthesize，
    供模型核心按 kwargs 逐次覆盖。数值统一转成字符串，None/空值跳过。
    """
    mapping = _ENV_BY_APP.get(app, {})
    inference = params.get("inference")
    if not isinstance(inference, dict):
        return {}
    applied: dict = {}
    for key, value in inference.items():
        if value is None or value == "":
            continue
        env_name = mapping.get(key)
        if not env_name:
            continue
        os.environ[env_name] = str(value)
        applied[key] = value
    return applied


def _op_transcribe(params: dict) -> None:
    from src import Config
    from src.sensevoice import _transcribe_ref

    ref_audio = str(params.get("ref_audio") or "")
    if not ref_audio or not os.path.isfile(ref_audio):
        raise ValueError("请提供有效的参考音频文件")
    cfg = Config(ref_audio=ref_audio, device=_device(params.get("device")))
    logger = logging.getLogger("audiotools")
    text = _transcribe_ref(cfg, logger)
    emit({"event": "result", "kind": "text", "text": text or ""})


def _op_clone(app: str, params: dict, out_dir: str, out_name: str) -> None:
    inference = _apply_inference(app, params)
    from src import Config
    from src.pipeline import synthesize

    text = str(params.get("text") or "").strip()
    if not text:
        raise ValueError("未输入待合成文本")
    ref_audio = str(params.get("ref_audio") or "")
    if not ref_audio or not os.path.isfile(ref_audio):
        raise ValueError("请提供有效的参考音频文件")

    try:
        draw = int(params.get("draw_count") or 1)
    except (TypeError, ValueError):
        draw = 1
    draw = max(1, min(draw, 8))

    cfg = Config(device=_device(params.get("device")))
    language = _language(params.get("language"))
    ref_text = str(params.get("ref_text") or "").strip() or None
    logger = logging.getLogger("audiotools")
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
            gen_kwargs=inference,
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


def _op_translate(app: str, params: dict) -> None:
    _apply_inference(app, params)
    device = _device(params.get("device"))
    if device:
        os.environ["HYMT2_DEVICE"] = device
    from src.hymt2 import translate

    text = str(params.get("text") or "").strip()
    if not text:
        raise ValueError("未输入待翻译文案")
    prompt = str(params.get("prompt") or "").strip() or None
    logger = logging.getLogger("audiotools")
    out = translate(text=text, prompt=prompt, logger=logger)
    emit({"event": "result", "kind": "text", "text": out})


def _dispatch(app: str, req: dict) -> None:
    op = str(req.get("op") or "").strip().lower()
    params = req.get("params") or {}
    if not isinstance(params, dict):
        raise ValueError("params 必须是对象")
    out_dir = str(req.get("out_dir") or "").strip()
    out_name = _out_name(req.get("out_name"))

    if op == "transcribe":
        _op_transcribe(params)
    elif op == "clone":
        if not out_dir:
            raise ValueError("clone 缺少 out_dir")
        _op_clone(app, params, out_dir, out_name)
    elif op == "translate":
        _op_translate(app, params)
    else:
        raise ValueError("未知 op: %s" % (op or "<空>"))


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
        sys.stderr.reconfigure(encoding="utf-8", newline="\n")
    except Exception:
        pass

    app = _app_id()
    os.environ["AUDIOTOOLS_APP"] = app
    _setup_logging()
    emit({
        "event": "ready",
        "protocol": 1,
        "app": app,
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
        _dispatch(app, req)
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
