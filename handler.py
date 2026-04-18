"""RunPod serverless handler — Demucs htdemucs vocal/instrumental separation.

Input:
    {"input": {
        "audio_url":  str,      # HTTPS URL to audio file (wav/mp3/m4a/...)
        "audio_b64":  str,      # OR inline base64 (small files only)
        "vocals_sr":  int,      # optional, default 16000 (downsampled mono for diarize/clone)
        "novocals_bitrate": str # optional, default "128k" (opus stereo 48k)
    }}

Output:
    {
      "vocals_url":     str,    # catbox URL to FLAC (16k mono)
      "novocals_url":   str,    # catbox URL to Opus (48k stereo)
      "duration":       float,
      "demucs_seconds": float,
      "realtime_factor": float
    }

Mirrors the output shape that separate.py expects (vocals.wav + no_vocals.wav).
Downstream uses 32k mono anyway, so 16k mono vocals / Opus 128k no_vocals are lossless for our needs.
"""
from __future__ import annotations

import base64
import os
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import runpod
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

MODEL_CACHE: dict[str, object] = {}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _model():
    if "m" not in MODEL_CACHE:
        print(f"[loader] loading htdemucs on {DEVICE}", flush=True)
        t0 = time.time()
        m = get_model("htdemucs")
        m.eval().to(DEVICE)
        MODEL_CACHE["m"] = m
        print(f"[loader] ready in {time.time()-t0:.1f}s", flush=True)
    return MODEL_CACHE["m"]


def _fetch(payload: dict, dst: Path) -> None:
    url, b64 = payload.get("audio_url"), payload.get("audio_b64")
    if url:
        req = Request(url, headers={"User-Agent": "runpod-demucs/1.0"})
        with urlopen(req, timeout=600) as r, open(dst, "wb") as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        return
    if b64:
        dst.write_bytes(base64.b64decode(b64))
        return
    raise ValueError("Must provide audio_url or audio_b64")


def _load_stereo_44k(path: Path) -> tuple[torch.Tensor, int]:
    """Return (wav[2,N], 44100)."""
    wav_np, sr = sf.read(str(path), always_2d=True)
    wav = torch.from_numpy(wav_np.T.astype(np.float32))
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    if sr != 44100:
        # Linear resample to 44100 for demucs
        ratio = 44100 / sr
        new_len = int(wav.shape[-1] * ratio)
        xs = torch.linspace(0, wav.shape[-1] - 1, new_len)
        idx0 = xs.floor().long().clamp_(0, wav.shape[-1] - 1)
        idx1 = (idx0 + 1).clamp_(0, wav.shape[-1] - 1)
        frac = (xs - idx0.float()).float()
        w = wav
        wav = w[:, idx0] * (1 - frac) + w[:, idx1] * frac
        sr = 44100
    return wav, sr


def _run_ffmpeg(args: list[str]) -> None:
    r = subprocess.run(args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr[-500:]}")


def _upload_catbox(path: Path) -> str:
    """Upload to catbox.moe (200MB limit), with tmpfiles.org fallback."""
    mb = path.stat().st_size / 1024 / 1024
    print(f"[upload] {path.name} {mb:.1f}MB → catbox.moe", flush=True)
    try:
        import requests
        with open(path, "rb") as fp:
            r = requests.post(
                "https://catbox.moe/user/api.php",
                files={"fileToUpload": (path.name, fp)},
                data={"reqtype": "fileupload"},
                timeout=1200,
            )
        r.raise_for_status()
        url = r.text.strip()
        if url.startswith("http"):
            return url
        raise RuntimeError(f"catbox returned: {url[:200]}")
    except Exception as e:
        print(f"[upload] catbox failed: {e}; trying tmpfiles", flush=True)
        import requests
        with open(path, "rb") as fp:
            r = requests.post("https://tmpfiles.org/api/v1/upload",
                              files={"file": (path.name, fp)}, timeout=1200)
        r.raise_for_status()
        view_url = r.json()["data"]["url"]
        return view_url.replace("tmpfiles.org/", "tmpfiles.org/dl/", 1)


def handler(event: dict) -> dict:
    payload = event.get("input") or {}
    vocals_sr = int(payload.get("vocals_sr", 16000))
    novocals_br = payload.get("novocals_bitrate", "128k")

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        src = tdp / "in.bin"
        t_dl = time.time()
        _fetch(payload, src)
        print(f"[io] fetched {src.stat().st_size/1024/1024:.1f}MB in {time.time()-t_dl:.1f}s", flush=True)

        wav, sr = _load_stereo_44k(src)
        duration = wav.shape[-1] / sr
        print(f"[demucs] {duration:.0f}s stereo input", flush=True)

        ref = wav.mean(0)
        wav_norm = (wav - ref.mean()) / (ref.std() + 1e-8)

        t_asr = time.time()
        model = _model()
        with torch.no_grad():
            sources = apply_model(model, wav_norm[None], device=DEVICE,
                                  split=True, overlap=0.25, progress=False)[0]
        sources = sources * ref.std() + ref.mean()
        demucs_secs = time.time() - t_asr
        print(f"[demucs] done in {demucs_secs:.0f}s ({duration/demucs_secs:.1f}x realtime)", flush=True)

        names = list(model.sources)
        v_idx = names.index("vocals")
        vocals = sources[v_idx].cpu().numpy()
        no_vocals = sources[[i for i in range(len(names)) if i != v_idx]].sum(0).cpu().numpy()

        # Write raw WAV (44.1k stereo PCM_16) intermediates
        vocals_wav = tdp / "vocals_full.wav"
        novocals_wav = tdp / "novocals_full.wav"
        sf.write(str(vocals_wav), vocals.T, 44100, subtype="PCM_16")
        sf.write(str(novocals_wav), no_vocals.T, 44100, subtype="PCM_16")

        # Compress for transport
        vocals_out = tdp / "vocals.flac"
        novocals_out = tdp / "novocals.opus"

        _run_ffmpeg(["ffmpeg", "-y", "-loglevel", "error",
                     "-i", str(vocals_wav),
                     "-ar", str(vocals_sr), "-ac", "1",
                     "-c:a", "flac", "-compression_level", "8",
                     str(vocals_out)])

        _run_ffmpeg(["ffmpeg", "-y", "-loglevel", "error",
                     "-i", str(novocals_wav),
                     "-ar", "48000", "-ac", "2",
                     "-c:a", "libopus", "-b:a", novocals_br,
                     str(novocals_out)])

        print(f"[encode] vocals={vocals_out.stat().st_size/1024/1024:.1f}MB "
              f"novocals={novocals_out.stat().st_size/1024/1024:.1f}MB", flush=True)

        vocals_url = _upload_catbox(vocals_out)
        novocals_url = _upload_catbox(novocals_out)

    return {
        "vocals_url": vocals_url,
        "novocals_url": novocals_url,
        "vocals_format": f"flac mono {vocals_sr}Hz",
        "novocals_format": f"opus stereo 48kHz {novocals_br}",
        "duration": duration,
        "demucs_seconds": demucs_secs,
        "realtime_factor": duration / max(demucs_secs, 0.01),
    }


runpod.serverless.start({"handler": handler})
