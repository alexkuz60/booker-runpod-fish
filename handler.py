"""
Booker RunPod GPU Worker — Fish Speech 1.5

Контракт с Booker Edge (synthesize-scene-runpod):
  input = {
    "scene_id": str,
    "segments": [
      {
        "segment_id": str,
        "text": str,
        "reference_audio_base64": str | None,   # WAV 24kHz mono base64
        "reference_text": str | None,            # transcript референса
        "language": str | None,                  # "ru", "en", ...
        "temperature": float | None,
        "top_p": float | None,
        "repetition_penalty": float | None,
      }, ...
    ],
    "segment_ids": [str, ...],
    "language": str,
    "user_id_hash": str,            # 8 hex, инжектится Edge'ом
    "diagnostic": bool | None
  }

output = [
  {
    "segment_id": str,
    "status": "ready" | "error",
    "duration_ms": int,
    "audio_base64": str,            # WAV 48kHz 16-bit mono
    "sample_rate": 48000,
    "format": "wav",
    "error": str | None
  }, ...
]

Audio standard: Fish синтезирует на 44.1kHz → ресемплим до 48kHz перед base64.
"""

import base64
import io
import os
import sys
import time
import traceback
from typing import Any

import numpy as np
import runpod
import soundfile as sf
import torch
from scipy.signal import resample_poly

# ──────────────────────────────────────────────────────────────────────
# Lazy global model holder — грузится ОДИН раз на воркер, переиспользуется.
# Fish Speech 1.5 = ~2 GB FP16 на GPU.
# ──────────────────────────────────────────────────────────────────────
_MODEL = None
_CHECKPOINT_DIR = "/app/checkpoints/fish-speech-1.5"
_TARGET_SR = 48000


def _load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    print(f"[fish-worker] loading Fish Speech 1.5 from {_CHECKPOINT_DIR}", flush=True)
    t0 = time.time()

    # API Fish Speech 1.5: один высокоуровневый класс TTSInference,
    # который инкапсулирует LLAMA + VQ-GAN decoder.
    from fish_speech.inference import TTSInference

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _MODEL = TTSInference(
        checkpoint_path=_CHECKPOINT_DIR,
        device=device,
        precision=torch.float16 if device == "cuda" else torch.float32,
        compile_model=False,  # torch.compile нестабилен с серверным runtime
    )
    print(f"[fish-worker] model loaded in {time.time() - t0:.1f}s on {device}", flush=True)
    return _MODEL


def _resample_to_48k(audio: np.ndarray, src_sr: int) -> np.ndarray:
    if src_sr == _TARGET_SR:
        return audio
    # Целочисленное соотношение через GCD — стабильнее чем librosa.resample.
    from math import gcd
    g = gcd(src_sr, _TARGET_SR)
    up = _TARGET_SR // g
    down = src_sr // g
    return resample_poly(audio, up, down).astype(np.float32)


def _to_wav_base64(audio: np.ndarray, sr: int) -> tuple[str, int]:
    """audio: float32 [-1..1] mono → WAV 16-bit base64. Returns (b64, duration_ms)."""
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    sf.write(buf, pcm, sr, subtype="PCM_16", format="WAV")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    duration_ms = int(len(audio) * 1000 / sr)
    return b64, duration_ms


def _decode_reference_b64(b64: str) -> tuple[np.ndarray, int]:
    raw = base64.b64decode(b64)
    audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)  # downmix → mono
    return audio, sr


def _synthesize_one(model, seg: dict, default_lang: str) -> dict:
    seg_id = seg.get("segment_id") or "unknown"
    text = (seg.get("text") or "").strip()
    if not text:
        return {
            "segment_id": seg_id,
            "status": "error",
            "error": "empty_text",
            "duration_ms": 0,
            "audio_base64": "",
            "sample_rate": _TARGET_SR,
            "format": "wav",
        }

    ref_audio = None
    ref_sr = None
    ref_text = seg.get("reference_text") or None
    ref_b64 = seg.get("reference_audio_base64")
    if ref_b64:
        try:
            ref_audio, ref_sr = _decode_reference_b64(ref_b64)
        except Exception as e:
            return {
                "segment_id": seg_id,
                "status": "error",
                "error": f"bad_reference_audio: {e}",
                "duration_ms": 0,
                "audio_base64": "",
                "sample_rate": _TARGET_SR,
                "format": "wav",
            }

    t0 = time.time()
    try:
        result = model.synthesize(
            text=text,
            reference_audio=ref_audio,
            reference_audio_sr=ref_sr,
            reference_text=ref_text,
            language=seg.get("language") or default_lang or None,
            temperature=float(seg.get("temperature", 0.7)),
            top_p=float(seg.get("top_p", 0.7)),
            repetition_penalty=float(seg.get("repetition_penalty", 1.2)),
        )
        # result: (audio: np.ndarray float32 mono, sr: int)
        audio, sr = result
    except Exception as e:
        traceback.print_exc()
        return {
            "segment_id": seg_id,
            "status": "error",
            "error": f"synthesis_failed: {e}",
            "duration_ms": 0,
            "audio_base64": "",
            "sample_rate": _TARGET_SR,
            "format": "wav",
        }

    audio_48k = _resample_to_48k(audio, sr)
    b64, duration_ms = _to_wav_base64(audio_48k, _TARGET_SR)
    print(
        f"[fish-worker] {seg_id} ok: text={len(text)}ch ref={'y' if ref_b64 else 'n'} "
        f"synth={time.time()-t0:.2f}s dur={duration_ms}ms",
        flush=True,
    )
    return {
        "segment_id": seg_id,
        "status": "ready",
        "duration_ms": duration_ms,
        "audio_base64": b64,
        "sample_rate": _TARGET_SR,
        "format": "wav",
    }


# ──────────────────────────────────────────────────────────────────────
# Diagnostic ping (Edge шлёт {input:{diagnostic:true}})
# ──────────────────────────────────────────────────────────────────────
def _diagnostic() -> dict:
    info = {
        "ok": True,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "checkpoint_present": os.path.isdir(_CHECKPOINT_DIR),
    }
    try:
        import fish_speech
        info["fish_speech_import"] = True
        info["fish_speech_version"] = getattr(fish_speech, "__version__", "unknown")
    except Exception as e:
        info["fish_speech_import"] = False
        info["fish_speech_error"] = str(e)
        info["ok"] = False
    return info


# ──────────────────────────────────────────────────────────────────────
# RunPod handler
# ──────────────────────────────────────────────────────────────────────
def handler(event: dict[str, Any]) -> Any:
    payload = (event or {}).get("input") or {}
    if payload.get("diagnostic") is True:
        return _diagnostic()

    segments = payload.get("segments") or []
    if not isinstance(segments, list) or not segments:
        return [{
            "segment_id": "n/a",
            "status": "error",
            "error": "no_segments",
            "duration_ms": 0,
            "audio_base64": "",
            "sample_rate": _TARGET_SR,
            "format": "wav",
        }]

    default_lang = payload.get("language") or "en"
    user_hash = payload.get("user_id_hash") or "anon"

    print(
        f"[fish-worker] job: user={user_hash} scene={payload.get('scene_id')} "
        f"segments={len(segments)} lang={default_lang}",
        flush=True,
    )

    model = _load_model()
    results = [_synthesize_one(model, seg, default_lang) for seg in segments]
    return results


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
