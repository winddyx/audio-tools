"""
audio-tools 核心配置加载器。

推理配置全部放在工程根目录的 `config/`：

- `config/apps/<id>.json`：每个应用的显示信息、模型、语言/设备列表、生成参数；
- `config/engine.json`：推理引擎、ASR、翻译引擎与长文本分块等共享设置；
- `config/hymt2_prompt.txt`：粤语翻译默认提示词。

本模块把这些 JSON 读成模块常量，同名环境变量在运行时覆盖（桌面后端会在
导入模型模块前把界面上的本次参数写成环境变量，因此仍然只有这一个设置源）。
本文件只保留路径、设备探测与日志压噪等基础逻辑。
"""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    """环境变量取值：未设置或为空时用配置默认值。"""
    v = os.environ.get(name)
    return default if v is None or v == "" else v


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    try:
        return int(v)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    try:
        return float(v)
    except ValueError:
        return default


def _to_bool(v: str) -> bool:
    """把字符串解析为布尔（1/true/yes/on → True，其余 → False）。"""
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return _to_bool(v)


def _load_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


@dataclass
class Config:
    """一次任务运行期配置。"""

    tts_model: str = ""       # 当前应用的模型族；留空用 APP 配置
    device: str = ""          # 留空 = 引擎自动选择（cuda > mps > cpu）
    language: str = ""        # 语言提示；留空 = 自动判断
    ref_audio: str = ""
    ref_text: str = ""        # 参考音频转写文本；留空则用 SenseVoice 转写
    asr_model: str = ""       # 手工放置的 SenseVoice GGUF 路径


# ── 项目内固定路径 ────────────────────────────────────────
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(_PROJECT_ROOT, "config")
APPS_DIR = os.path.join(CONFIG_DIR, "apps")
VENDOR_DIR = os.path.join(_PROJECT_ROOT, "vendor")
MODELS_DIR = os.path.join(_PROJECT_ROOT, "models")   # 本地模型目录（gitignore）
TMP_DIR = os.path.join(_PROJECT_ROOT, ".tmp")        # 运行期临时目录

# ── 当前应用与推理配置 ────────────────────────────────────
APP_ID = _env("AUDIOTOOLS_APP", "omnivoice")
APP = _load_json(os.path.join(APPS_DIR, f"{APP_ID}.json"))
ENGINE = _load_json(os.path.join(CONFIG_DIR, "engine.json"))


def _engine(section: str, key: str, default):
    value = ENGINE.get(section, {})
    if isinstance(value, dict):
        value = value.get(key, default)
    else:
        value = default
    return default if value is None else value


def _param(key: str, default):
    """当前应用参数默认值（界面参数优先由 backend 以环境变量覆盖）。"""
    for item in APP.get("parameters", []):
        if isinstance(item, dict) and item.get("key") == key:
            return item.get("default", default)
    return default


TTS_MODEL = str(APP.get("model", {}).get("family", "omnivoice") or "omnivoice")

# 模型权重：各应用只用自己的模型，模型核心从这些常量取路径。
_MODEL = APP.get("model", {}) if isinstance(APP.get("model"), dict) else {}
MODEL_FAMILY = str(_MODEL.get("family", TTS_MODEL) or TTS_MODEL)
MODEL_LABEL = str(_MODEL.get("label", MODEL_FAMILY))
MODEL_REPO = str(_MODEL.get("repo", "") or "")
MODEL_FILE = str(_MODEL.get("file", "") or "")
MODEL_LOCAL = str(_MODEL.get("local", "") or "")
if MODEL_LOCAL and not os.path.isabs(MODEL_LOCAL):
    MODEL_LOCAL = os.path.join(_PROJECT_ROOT, MODEL_LOCAL)


# ── 推理引擎：audio.cpp（audiocpp_cli，ggml 框架）──────────
AUDIOCPP_REPO = _env("AUDIOCPP_REPO",
                     str(_engine("audiocpp", "repo",
                                 "https://github.com/0xShug0/audio.cpp.git")))
AUDIOCPP_REF = _env("AUDIOCPP_REF", str(_engine("audiocpp", "ref", "main")))
AUDIOCPP_BIN = _env("AUDIOCPP_BIN", str(_engine("audiocpp", "bin", "")))
AUDIOCPP_SRC = _env("AUDIOCPP_SRC", str(_engine("audiocpp", "src", "")))
AUDIOCPP_BUILD_ARGS = _env("AUDIOCPP_BUILD_ARGS",
                           str(_engine("audiocpp", "build_args", "")))
AUDIOCPP_DEBUG = _env_bool("AUDIOCPP_DEBUG",
                           bool(_engine("audiocpp", "debug", False)))

# ── 长文本分块（引擎 --text-chunk-size / --text-chunk-mode）──
TEXT_CHUNK_SIZE = _env_int("TEXT_CHUNK_SIZE",
                           int(_engine("chunk", "size", 160)))
TEXT_CHUNK_MODE = _env("TEXT_CHUNK_MODE",
                       str(_engine("chunk", "mode", "")))

# ── 生成参数：读取当前应用 config/apps/<id>.json 的 parameters ──
# 桌面后端会先把界面本次值写成同名环境变量，再导入模型模块。
OMNI_INFERENCE_STEPS = _env_int("OMNI_INFERENCE_STEPS",
                                int(_param("num_inference_steps", 64)))
OMNI_GUIDANCE_SCALE = _env("OMNI_GUIDANCE_SCALE",
                           str(_param("guidance_scale", "2.0")))
INDEXTTS_TOP_K = _env_int("INDEXTTS_TOP_K", int(_param("top_k", 30)))
INDEXTTS_TOP_P = _env("INDEXTTS_TOP_P", str(_param("top_p", "0.8")))
INDEXTTS_TEMPERATURE = _env("INDEXTTS_TEMPERATURE",
                            str(_param("temperature", "0.8")))
QWEN3TTS_TEMPERATURE = _env("QWEN3TTS_TEMPERATURE",
                            str(_param("temperature", "0.9")))
QWEN3TTS_TOP_P = _env("QWEN3TTS_TOP_P", str(_param("top_p", "1.0")))
QWEN3TTS_TOP_K = _env_int("QWEN3TTS_TOP_K", int(_param("top_k", 50)))
QWEN3TTS_REPETITION_PENALTY = _env(
    "QWEN3TTS_REPETITION_PENALTY",
    str(_param("repetition_penalty", "1.05")))
GEN_SEED = _env_int("GEN_SEED", int(_param("seed", -1)))  # -1 = 随机

# ── ASR（参考音频转写）：SenseVoice-Small（sense_asr 族）──
ASR_GGUF_REPO = _env("ASR_GGUF_REPO",
                     str(_engine("asr", "repo",
                                 "FunAudioLLM/SenseVoiceSmall-GGUF-audiocpp")))
ASR_GGUF_BASE = _env("ASR_GGUF_BASE",
                     str(_engine("asr", "file",
                                 "sensevoice-small-q8-audiocpp-v1.gguf")))

# ── LLM 文案翻译：Hy-MT2-1.8B（llama.cpp 子进程）───────────
HYMT2_REPO = _env("HYMT2_REPO", MODEL_REPO or "tencent/Hy-MT2-1.8B-GGUF")
HYMT2_FILE = _env("HYMT2_FILE", MODEL_FILE or "Hy-MT2-1.8B-Q8_0.gguf")
HYMT2_LOCAL = _env("HYMT2_LOCAL", MODEL_LOCAL)
HYMT2_TEMPERATURE = _env("HYMT2_TEMPERATURE",
                         str(_param("temperature", "0.7")))
HYMT2_TOP_P = _env("HYMT2_TOP_P", str(_param("top_p", "0.6")))
HYMT2_TOP_K = _env_int("HYMT2_TOP_K", int(_param("top_k", 20)))
HYMT2_REPETITION_PENALTY = _env(
    "HYMT2_REPETITION_PENALTY",
    str(_param("repetition_penalty", "1.05")))
HYMT2_MAX_TOKENS = _env_int("HYMT2_MAX_TOKENS",
                            int(_param("max_tokens", 4096)))
HYMT2_CHUNK_CHARS = _env_int("HYMT2_CHUNK_CHARS",
                             int(_param("chunk_chars", 1500)))
HYMT2_TIMEOUT = _env_int("HYMT2_TIMEOUT", 600)
HYMT2_DEVICE = _env("HYMT2_DEVICE", "")
HYMT2_TRAD = _env_bool("HYMT2_TRAD", True)
HYMT2_PROMPT_FILE = _env(
    "HYMT2_PROMPT_FILE", os.path.join(CONFIG_DIR, "hymt2_prompt.txt"))

# ── llama.cpp（翻译引擎）────────────────────────────────
LLAMA_CLI = _env("LLAMA_CLI", str(_engine("llama", "cli", "")))
LLAMA_REPO = _env("LLAMA_REPO",
                  str(_engine("llama", "repo",
                              "https://github.com/ggml-org/llama.cpp.git")))
LLAMA_REF = _env("LLAMA_REF", str(_engine("llama", "ref", "master")))
LLAMA_BUILD_ARGS = _env("LLAMA_BUILD_ARGS",
                        str(_engine("llama", "build_args", "")))
LLAMA_DEBUG = _env_bool("LLAMA_DEBUG",
                        bool(_engine("llama", "debug", False)))


# ── 设备检测（无 torch：纯平台探测 + 引擎能力）─────────────
def get_best_device() -> str:
    """自动检测最佳可用设备（cuda > xpu > mps > cpu）。

    audio.cpp 是独立 C++ 引擎，Python 侧不做 torch 探测；这里按平台给
    默认后端，用户可在界面或 config 显式覆盖（cuda / cpu）。
    - darwin + Apple Silicon → mps（audiocpp 映射 --backend metal）
    - 其余平台 → cpu（NVIDIA GPU 用户请显式设 DEVICE=cuda）
    """
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "mps"
    if os.environ.get("DEVICE") in ("cuda", "xpu"):
        return os.environ["DEVICE"]
    return "cpu"


def _should_fallback_to_cpu(e: Exception, device: str) -> bool:
    """设备（GPU 后端）初始化失败是否应自动回退 CPU。"""
    if not device:
        return False
    if device in ("cuda", "mps", "xpu"):
        return isinstance(e, RuntimeError)
    return False


def _quiet_hf_logs() -> None:
    """把 HuggingFace 相关第三方库的 INFO 日志压到 WARNING。"""
    for name in ("httpx", "httpcore", "huggingface_hub", "urllib3",
                 "filelock", "fsspec"):
        logging.getLogger(name).setLevel(logging.WARNING)
