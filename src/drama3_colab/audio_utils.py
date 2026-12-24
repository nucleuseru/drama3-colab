"""Local audio inspection, WAV normalization (via ffmpeg), and playback helpers."""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Optional


def inspect_wav(path: Path) -> dict[str, Any]:
    """Read header metadata and RMS loudness from a local PCM WAV file."""
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        channels = w.getnchannels()
        width = w.getsampwidth()
        nframes = w.getnframes()
        pcm = w.readframes(nframes)
    duration = nframes / rate if rate else 0.0
    rms = 0.0
    if width == 2 and pcm:
        samples = struct.unpack("<" + "h" * (len(pcm) // 2), pcm)
        rms = math.sqrt(sum((s / 32768.0) ** 2 for s in samples) / len(samples))
    return {
        "sample_rate": rate,
        "channels": channels,
        "sample_width": width,
        "frames": nframes,
        "duration_seconds": round(duration, 3),
        "rms": round(rms, 5),
        "size_bytes": path.stat().st_size,
    }


def is_standard_pcm16_wav(path: Path) -> bool:
    """Return True if `path` is a readable uncompressed PCM16 mono 44.1 kHz WAV."""
    if path.suffix.lower() != ".wav":
        return False
    try:
        with wave.open(str(path), "rb") as w:
            return (
                w.getcomptype() == "NONE"
                and w.getsampwidth() == 2
                and w.getnchannels() == 1
                and w.getframerate() == 44100
                and w.getnframes() > 0
            )
    except (wave.Error, OSError):
        return False


def ensure_reference_wav(input_path: Path, work_dir: Path) -> Path:
    """Ensure a reference audio file is a clean 44.1 kHz mono PCM16 WAV.

    If `input_path` is already a valid PCM16 WAV and `ffmpeg` is not needed, it
    is used directly. Non-WAV files (mp3, m4a, flac, ogg, opus, webm, etc.) or
    multi-channel/non-44.1kHz WAVs are converted via `ffmpeg` when available.
    """
    if not input_path.is_file():
        raise FileNotFoundError(f"Reference audio file not found: {input_path}")

    if is_standard_pcm16_wav(input_path):
        return input_path

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        # Allow any readable PCM16 WAV if ffmpeg is missing; audio.cpp can resample.
        if input_path.suffix.lower() == ".wav":
            try:
                with wave.open(str(input_path), "rb") as w:
                    if w.getcomptype() == "NONE" and w.getsampwidth() == 2 and w.getnframes() > 0:
                        return input_path
            except (wave.Error, OSError):
                pass
        raise RuntimeError(
            f"Reference file '{input_path}' needs conversion to PCM16 WAV, but `ffmpeg` was not found on PATH."
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = work_dir / f"{input_path.stem}_44k_mono.wav"
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "44100",
        "-sample_fmt",
        "s16",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed converting '{input_path}': {res.stderr.strip()}")
    return out_path


def encode_output_audio(
    src_wav: Path,
    dst_path: Path,
    *,
    channels: int = 1,
    bitrate: str = "128k",
) -> Path:
    """Post-process generated WAV audio with ffmpeg (`-ac 1 -b:a 128k` by default).

    Supports any output container/codec recognized by ffmpeg (e.g. `.mp3`, `.m4a`,
    `.aac`, `.ogg`, `.opus`, `.wav`). Falls back to copying the raw mono WAV only
    when `ffmpeg` is not installed and the destination is `.wav`.
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        if dst_path.suffix.lower() == ".wav":
            shutil.copy2(src_wav, dst_path)
            return dst_path
        raise RuntimeError(
            f"Cannot encode '{dst_path}' without `ffmpeg` on PATH. Install ffmpeg or save as `.wav`."
        )

    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src_wav),
        "-ac",
        str(channels),
        "-b:a",
        bitrate,
        str(dst_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed encoding '{dst_path}': {res.stderr.strip()}")
    return dst_path


def find_audio_player() -> Optional[list[str]]:
    """Return a command prefix capable of playing a WAV file locally."""
    if sys.platform == "darwin" and shutil.which("afplay"):
        return ["afplay"]
    if shutil.which("ffplay"):
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error"]
    if shutil.which("paplay"):
        return ["paplay"]
    if shutil.which("aplay"):
        return ["aplay", "-q"]
    return None


def play_audio(path: Path) -> bool:
    """Play a local WAV file if a supported system audio player is available."""
    player = find_audio_player()
    if player is None:
        return False
    subprocess.run([*player, str(path)], check=False)
    return True
