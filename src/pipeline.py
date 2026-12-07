"""
统一编排层：桌面后端共用的完整合成流程。

synthesize(): ASR 转写（clone 且缺 ref_text 时）→ TTS 模型 generate
              （按当前 app 的模型族分发 omnivoice / indextts2 / qwen3_tts）→
              输出命名 → 写 WAV → SynthesisResult（含 out_path / ASR 文本）。

输出命名规则（唯一事实来源）：
    <out_dir>/<out_name>.<unix秒时间戳>.wav；同秒冲突时秒数递增。
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from .audiocpp import AudioResult, ChunkInfo
from .config import Config, TTS_MODEL
from .sensevoice import _transcribe_ref

# 参考音频转写文本缓存（key: 绝对路径+大小+mtime+asr_model）
# 同一参考音频在多轮抽卡间只转写一次
_ASR_TEXT_CACHE: dict[tuple, str] = {}


@dataclass
class SynthesisResult:
    """一次完整合成的产物（音频 + 输出文件 + 元数据）。"""

    audio: np.ndarray          # mono float32 PCM（采样率随 TTS 模型而定）
    sampling_rate: int
    out_path: str              # 已写入的 WAV 文件绝对路径
    duration_sec: float
    ref_text: str = ""         # 本次由 ASR 转写出的参考文本（用户提供时为空）
    chunks: list[ChunkInfo] = field(default_factory=list)


def _unique_out_path(out_dir: str, out_name: str) -> str:
    """<out_name>.<unix 秒时间戳>.wav；同秒冲突则秒数递增，避免覆盖。"""
    ts = int(time.time())
    path = os.path.join(out_dir, f"{out_name}.{ts}.wav")
    while os.path.exists(path):
        ts += 1
        path = os.path.join(out_dir, f"{out_name}.{ts}.wav")
    return path


def _tts_generate(cfg: Config, logger: logging.Logger, **kwargs) -> AudioResult:
    """按当前应用的模型族分发到对应模型核心。"""
    name = (cfg.tts_model or TTS_MODEL or "omnivoice").strip().lower()
    if name in ("omnivoice", "omni"):
        from .omnivoice import generate as _omni
        return _omni(cfg, logger, **kwargs)
    if name in ("indextts2", "indextts", "index_tts2", "indextts2.5", "index_tts2.5"):
        from .indextts2 import generate as _it2
        return _it2(cfg, logger, **kwargs)
    if name in ("qwen3_tts", "qwen3", "qwen3tts", "qwen3-tts"):
        from .qwen3_tts import generate as _q3t
        return _q3t(cfg, logger, **kwargs)
    raise ValueError(
        f"未知 TTS 模型: {name}（本项目只保留 omnivoice / indextts2 / "
        "qwen3_tts，见 config/apps）")


def synthesize(
    cfg: Config,
    logger: logging.Logger,
    *,
    text: str,
    language: Optional[str] = None,
    ref_audio: Optional[str] = None,
    ref_text: Optional[str] = None,
    out_dir: str,
    out_name: str,
    gen_kwargs: Optional[dict] = None,
) -> SynthesisResult:
    """一次完整合成：ASR（clone 且缺 ref_text）→ TTS generate → 写 WAV。

    返回 SynthesisResult；输出 WAV 由本函数写入 out_dir/out_name 命名。
    ref_text 由调用方传入时不重复转写；缺省且需要时自动用 SenseVoice
    转写（结果记录在 result.ref_text，供 UI 展示）。
    """
    asr_out = ""
    if ref_audio and not ref_text:
        # 参考音频转写缓存：同一音频（路径+大小+mtime+asr_model 均一致）只转写
        # 一次。抽卡时前端已带 ref_text，这里主要兜底直接调用 pipeline 的场景。
        asr_cfg = replace(cfg, ref_audio=ref_audio)
        key = (os.path.abspath(ref_audio),
               os.path.getsize(ref_audio),
               os.path.getmtime(ref_audio),
               os.path.abspath(asr_cfg.asr_model) if asr_cfg.asr_model else "")
        ref_text = _ASR_TEXT_CACHE.get(key)
        if ref_text is None:
            logger.info("ref_text 未提供，用 SenseVoice 转写参考音频 …")
            ref_text = _transcribe_ref(asr_cfg, logger)
            if not ref_text:
                raise ValueError("ASR 转写结果为空（参考音频可能为静音）")
            _ASR_TEXT_CACHE[key] = ref_text
        asr_out = ref_text

    result = _tts_generate(
        cfg, logger,
        text=text.strip(),
        language=language or None,
        ref_audio=ref_audio or None,
        ref_text=ref_text if ref_audio else None,
        **(gen_kwargs or {}),
    )

    os.makedirs(out_dir, exist_ok=True)
    out_path = _unique_out_path(out_dir, out_name)

    import soundfile as sf
    sf.write(out_path, result.audio, result.sampling_rate)

    return SynthesisResult(
        audio=result.audio,
        sampling_rate=result.sampling_rate,
        out_path=out_path,
        duration_sec=(len(result.audio) / result.sampling_rate
                      if len(result.audio) else 0.0),
        ref_text=asr_out,
        chunks=result.chunks,
    )


def release() -> None:
    """释放引擎/模型相关进程内状态（worker 任务结束后调用）。

    引擎（audiocpp_cli）与模型权重在子进程内按次加载、进程退出即卸载，
    Python 侧无常驻模型对象；此处清掉引擎二进制路径缓存，使一次性 worker
    结束时不残留引擎状态。

    不清理 _ASR_TEXT_CACHE：它只是参考音频的转写文本字符串（供同音频
    多轮抽卡跳过重复 ASR），不是引擎/模型，且键含文件 mtime。
    """
    from .audiocpp import release_engine
    release_engine()
