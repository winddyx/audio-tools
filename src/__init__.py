"""
audio-tools 核心包（src/）。

- config：从 config/ 读取推理配置（唯一设置源）
- audiocpp：推理引擎运行器（audio.cpp / audiocpp_cli，模型无关）
- omnivoice / indextts2 / qwen3_tts：TTS 模型核心（语音克隆）
- sensevoice：ASR 核心（SenseVoice-Small，audiocpp sense_asr 族）
- hf：HuggingFace 下载与缓存管理（本地优先 + hf-mirror 兜底）
- hymt2 / llamarun：粤语翻译（Hy-MT2 + llama.cpp 子进程）
- pipeline：统一编排 synthesize()
- backend：桌面应用的一次性 Python worker（NDJSON 协议）
"""

from .audiocpp import AudioResult, ChunkInfo
from .config import (
    Config,
    _quiet_hf_logs,
    _to_bool,
    get_best_device,
)
from .hf import _HF_MIRROR, _hf_download, _switch_hf_endpoint, resolve_path
from .pipeline import SynthesisResult, synthesize
from .sensevoice import _transcribe_ref

__all__ = [
    "Config", "_to_bool", "_quiet_hf_logs", "get_best_device",
    "_transcribe_ref",
    "AudioResult", "ChunkInfo",
    "_HF_MIRROR", "_hf_download", "_switch_hf_endpoint", "resolve_path",
    "SynthesisResult", "synthesize",
]
