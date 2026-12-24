"""Local persistence for saved Drama 3 voices (VQ codes), takes, and LoRA adapters."""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Optional

from .config import get_loras_registry_path, get_takes_dir, get_voices_dir

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
FRAME_RATE_HZ = 21.533203125  # 44100 / 2048


def validate_store_name(name: str, kind: str = "name") -> str:
    cleaned = name.strip()
    if not _SAFE_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid {kind} {name!r}. Use 1-64 characters: letters, digits, '.', '_', '-' (starting with alphanumeric)."
        )
    return cleaned


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


class VoiceStore:
    """Manages locally saved pre-encoded Drama 3 reference voices (VQ codes + transcript)."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = root or get_voices_dir()

    def path_for(self, name: str) -> Path:
        return self.root / f"{validate_store_name(name, 'voice name')}.json"

    def exists(self, name: str) -> bool:
        try:
            return self.path_for(name).is_file()
        except ValueError:
            return False

    def save(
        self,
        name: str,
        *,
        text: str,
        vq_codes: list[list[int]],
        source_file: Optional[str] = None,
    ) -> Path:
        if len(vq_codes) != 10 or not vq_codes[0]:
            raise ValueError(f"Expected 10 nonempty codebook rows in vq_codes, got {len(vq_codes)}.")
        frames = len(vq_codes[0])
        payload = {
            "name": validate_store_name(name, "voice name"),
            "text": text,
            "vq_codes": vq_codes,
            "codebooks": len(vq_codes),
            "frames": frames,
            "approx_seconds": round(frames / FRAME_RATE_HZ, 2),
            "source_file": source_file,
            "created_at": _utc_now(),
        }
        path = self.path_for(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def load(self, name: str) -> dict[str, Any]:
        path = self.path_for(name)
        if not path.is_file():
            raise FileNotFoundError(
                f"Saved voice '{name}' not found. Run `drama3 voice list` to inspect saved voices."
            )
        return json.loads(path.read_text(encoding="utf-8"))

    def list_all(self) -> list[dict[str, Any]]:
        if not self.root.is_dir():
            return []
        entries: list[dict[str, Any]] = []
        for p in sorted(self.root.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                entries.append(
                    {
                        "name": data.get("name", p.stem),
                        "frames": data.get("frames", len((data.get("vq_codes") or [[]])[0])),
                        "approx_seconds": data.get("approx_seconds", 0.0),
                        "text": data.get("text", ""),
                        "source_file": data.get("source_file"),
                        "created_at": data.get("created_at", ""),
                        "path": str(p),
                    }
                )
            except (OSError, json.JSONDecodeError, IndexError):
                continue
        return entries

    def delete(self, name: str) -> bool:
        path = self.path_for(name)
        if not path.exists():
            return False
        path.unlink()
        return True


class TakeStore:
    """Manages locally saved Drama 3 takes (`drama3_take_v1` acoustic token artifacts)."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = root or get_takes_dir()

    def path_for(self, name: str) -> Path:
        return self.root / f"{validate_store_name(name, 'take name')}.json"

    def save(
        self,
        name: str,
        *,
        text: str,
        artifact: dict[str, Any],
        decoded: dict[str, Any],
        audio_path: Optional[Path] = None,
        audio_seconds: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Path:
        vq_codes = decoded.get("vq_codes") or []
        frames = len(vq_codes[0]) if vq_codes and isinstance(vq_codes[0], list) else 0
        payload = {
            "name": validate_store_name(name, "take name"),
            "text": decoded.get("text") or text,
            "vq_codes": vq_codes,
            "artifact": artifact,
            "frames": frames,
            "audio_path": str(audio_path.resolve()) if audio_path else None,
            "audio_seconds": audio_seconds,
            "seed": seed,
            "created_at": _utc_now(),
        }
        path = self.path_for(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def load(self, name: str) -> dict[str, Any]:
        path = self.path_for(name)
        if not path.is_file():
            raise FileNotFoundError(
                f"Saved take '{name}' not found. Run `drama3 take list` to inspect saved takes."
            )
        return json.loads(path.read_text(encoding="utf-8"))

    def artifact_for(self, name: str) -> dict[str, Any]:
        data = self.load(name)
        if data.get("artifact"):
            return data["artifact"]
        raw = json.dumps({"text": data["text"], "vq_codes": data["vq_codes"]}, ensure_ascii=False).encode("utf-8")
        return {
            "id": "drama3_take",
            "kind": "acoustic_tokens",
            "payload": base64.b64encode(raw).decode("ascii"),
            "meta": {"family": "fish_drama3", "schema": "drama3_take_v1"},
        }

    def list_all(self) -> list[dict[str, Any]]:
        if not self.root.is_dir():
            return []
        entries: list[dict[str, Any]] = []
        for p in sorted(self.root.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                entries.append(
                    {
                        "name": data.get("name", p.stem),
                        "text": data.get("text", ""),
                        "frames": data.get("frames", 0),
                        "audio_seconds": data.get("audio_seconds"),
                        "audio_path": data.get("audio_path"),
                        "seed": data.get("seed"),
                        "created_at": data.get("created_at", ""),
                        "path": str(p),
                    }
                )
            except (OSError, json.JSONDecodeError):
                continue
        return entries

    def delete(self, name: str) -> bool:
        path = self.path_for(name)
        if not path.exists():
            return False
        path.unlink()
        return True


class LoraStore:
    """Tracks installed Drama 3 tower LoRA adapters (name -> SHA-256 descriptor ID)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or get_loras_registry_path()

    def _read(self) -> dict[str, dict[str, Any]]:
        if not self.path.is_file():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _write(self, data: dict[str, dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @staticmethod
    def validate_adapter_dir(adapter_dir: Path) -> tuple[str, dict[str, Any]]:
        desc_path = adapter_dir / "adapter.json"
        weights_path = adapter_dir / "adapter.safetensors"
        if not desc_path.is_file():
            raise FileNotFoundError(f"Missing adapter.json in '{adapter_dir}'")
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing adapter.safetensors in '{adapter_dir}'")
        raw_bytes = desc_path.read_bytes()
        descriptor = json.loads(raw_bytes.decode("utf-8"))
        if descriptor.get("format") != "drama3-tower-qkv-o-v1":
            raise ValueError(
                f"Unsupported adapter format {descriptor.get('format')!r}; expected 'drama3-tower-qkv-o-v1'."
            )
        rank = descriptor.get("rank")
        if not isinstance(rank, int) or not 1 <= rank <= 64:
            raise ValueError(f"Adapter rank must be an integer between 1 and 64, got {rank!r}.")
        adapter_id = hashlib.sha256(raw_bytes).hexdigest()
        return adapter_id, descriptor

    def register(self, name: str, *, adapter_id: str, descriptor: dict[str, Any], source_dir: Path) -> dict[str, Any]:
        key = validate_store_name(name, "LoRA name")
        data = self._read()
        entry = {
            "name": key,
            "lora_id": adapter_id,
            "rank": descriptor.get("rank"),
            "alpha": descriptor.get("alpha"),
            "source_dir": str(source_dir.resolve()),
            "installed_at": _utc_now(),
        }
        data[key] = entry
        self._write(data)
        return entry

    def resolve_id(self, name_or_id: str) -> str:
        data = self._read()
        if name_or_id in data:
            return data[name_or_id]["lora_id"]
        # Accept raw 64-char hex SHA-256 directly.
        if re.fullmatch(r"[0-9a-fA-F]{64}", name_or_id):
            return name_or_id.lower()
        raise KeyError(
            f"Unknown LoRA '{name_or_id}'. Pass an installed alias (`drama3 lora list`) or a 64-hex SHA-256 ID."
        )

    def list_all(self) -> list[dict[str, Any]]:
        return list(self._read().values())
