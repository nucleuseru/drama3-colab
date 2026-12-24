"""Configuration, local paths, and Fish Audio Drama 3 model preset catalog."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class ModelPreset:
    """A downloadable Fish Audio Drama 3 GGUF package for audio.cpp."""

    key: str
    package_id: str
    repo_id: str
    filename: str
    size_gib: float
    l4_cpu_expert_layers: int
    description: str
    revision: str = "main"


# Verified Hugging Face GGUF packages from audio.cpp's fish_drama3 spec.
# Default packages in Jmica/Drama-3-GGUF use the retrained 2026-10-29 V2 checkpoint.
MODEL_PRESETS: dict[str, ModelPreset] = {
    "q4": ModelPreset(
        key="q4",
        package_id="fish_drama3_q4_experts_q8_backbone",
        repo_id="Jmica/Drama-3-GGUF",
        filename="drama-3-backbone-8bit-experts-Q4_K_S.gguf",
        size_gib=22.91,
        l4_cpu_expert_layers=6,
        description="Recommended: Q4_K experts, Q8_0 backbone, FP16 tower/codec (offloads 6 MoE layers to L4's 53 GB RAM).",
    ),
    "q4-f32": ModelPreset(
        key="q4-f32",
        package_id="fish_drama3_q4_experts_q8_backbone_f32_routers",
        repo_id="Jmica/Drama-3-GGUF",
        filename="drama-3-backbone-8bit-F32-routers-experts-Q4_K_S.gguf",
        size_gib=22.97,
        l4_cpu_expert_layers=6,
        description="High precision routers: Q4_K experts, Q8_0 backbone, FP32 routers/gates.",
    ),
    "q4-bf16": ModelPreset(
        key="q4-bf16",
        package_id="fish_drama3_q4_experts_q8_backbone_f32_routers_bf16",
        repo_id="Jmica/Drama-3-GGUF",
        filename="drama-3-backbone-8bit-F32-routers-BF16-embed-head-experts-Q4_K_S.gguf",
        size_gib=23.87,
        l4_cpu_expert_layers=8,
        description="Highest quality Q4: FP32 routers + BF16 text embedding & output head.",
    ),
    "q3": ModelPreset(
        key="q3",
        package_id="fish_drama3_q3_experts_q8_backbone",
        repo_id="Jmica/Drama-3-GGUF",
        filename="drama-3-backbone-8bit-experts-Q3_K_S.gguf",
        size_gib=18.93,
        l4_cpu_expert_layers=0,
        description="All-GPU on L4: Q3_K experts, Q8_0 backbone, fits entirely in 24 GB VRAM (0 CPU layers).",
    ),
    "q2": ModelPreset(
        key="q2",
        package_id="fish_drama3_q2_experts_q8_backbone",
        repo_id="Jmica/Drama-3-GGUF",
        filename="drama-3-backbone-8bit-experts-Q2_K.gguf",
        size_gib=15.88,
        l4_cpu_expert_layers=0,
        description="Fast download & all-GPU on L4: Q2_K experts, Q8_0 backbone (0 CPU layers).",
    ),
    "q4-4bit": ModelPreset(
        key="q4-4bit",
        package_id="fish_drama3_q4_backbone",
        repo_id="Jmica/Drama-3-GGUF",
        filename="drama-3-backbone-4bit-experts-Q4_K_S.gguf",
        size_gib=21.77,
        l4_cpu_expert_layers=4,
        description="Compact Q4: Q4_K experts and Q4_K backbone with Q4_0 embeddings.",
    ),
    "small": ModelPreset(
        key="small",
        package_id="fish_drama3_small_iq3_xxs",
        repo_id="pentacoxian-dev/drama3-small-GGUF",
        filename="drama3-small-IQ3_XXS.gguf",
        size_gib=9.74,
        l4_cpu_expert_layers=0,
        description="Drama3-small IQ3_XXS: fastest startup and download, runs 100% on L4 GPU.",
    ),
}

DEFAULT_QUANT = "q4"
DEFAULT_SESSION_NAME = "drama3"
DEFAULT_GPU = "L4"
DEFAULT_SERVER_PORT = 8035

REMOTE_ROOT = "/content/drama3"
REMOTE_BIN_DIR = f"{REMOTE_ROOT}/bin"
REMOTE_MODELS_DIR = f"{REMOTE_ROOT}/models"
REMOTE_REFS_DIR = f"{REMOTE_ROOT}/refs"
REMOTE_OUTPUTS_DIR = f"{REMOTE_ROOT}/outputs"
REMOTE_ARTIFACTS_DIR = f"{REMOTE_ROOT}/artifacts"
REMOTE_LORAS_DIR = f"{REMOTE_ROOT}/loras"
REMOTE_CACHE_DIR = f"{REMOTE_ROOT}/cache"
REMOTE_LOGS_DIR = f"{REMOTE_ROOT}/logs"
REMOTE_JOBS_DIR = f"{REMOTE_ROOT}/jobs"


def get_config_dir() -> Path:
    override = os.environ.get("DRAMA3_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "drama3-colab"


def get_data_dir() -> Path:
    override = os.environ.get("DRAMA3_DATA_DIR")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return base / "drama3-colab"


def get_config_path() -> Path:
    return get_config_dir() / "config.json"


def get_voices_dir() -> Path:
    return get_data_dir() / "voices"


def get_takes_dir() -> Path:
    return get_data_dir() / "takes"


def get_loras_registry_path() -> Path:
    return get_data_dir() / "loras.json"


@dataclass
class CliConfig:
    """Persisted user configuration for the Drama 3 Colab CLI."""

    session_name: str = DEFAULT_SESSION_NAME
    gpu: str = DEFAULT_GPU
    quant: str = DEFAULT_QUANT
    colab_auth: Optional[str] = None
    colab_config: Optional[str] = None
    colab_public_api: Optional[bool] = None
    server_port: int = DEFAULT_SERVER_PORT
    context_length: int = 2048
    cpu_expert_layers: Optional[int] = None
    perf_mode: str = "cuda_perf"
    codec_window_frames: int = 32
    codec_overlap: bool = True
    reuse_prefill: bool = True
    reuse_reference_prefill: bool = True
    cache_dir: Optional[str] = None
    default_temperature: float = 1.0
    default_top_p: float = 0.9
    default_top_k: int = 4097
    default_max_tokens: int = 1024
    default_chunk_size: int = 128
    default_chunk_mode: str = "tag_aware"
    default_output_channels: int = 1
    default_output_bitrate: str = "128k"

    def resolve_preset(self, quant: Optional[str] = None) -> ModelPreset:
        key = (quant or self.quant).lower()
        if key not in MODEL_PRESETS:
            valid = ", ".join(MODEL_PRESETS)
            raise ValueError(f"Unknown quant preset {key!r}. Supported: {valid}")
        return MODEL_PRESETS[key]

    def resolve_cpu_expert_layers(
        self, quant: Optional[str] = None, gpu: Optional[str] = None
    ) -> int:
        if self.cpu_expert_layers is not None:
            return self.cpu_expert_layers
        preset = self.resolve_preset(quant)
        target_gpu = (gpu or self.gpu).upper()
        if target_gpu in ("A100", "H100"):
            return 0
        if target_gpu == "T4":
            # Calibrated for Colab T4's 14,912 MiB usable VRAM (~2.4 GiB headroom for KV cache + graphs).
            t4_defaults = {
                "q4": 28,
                "q4-f32": 28,
                "q4-bf16": 30,
                "q4-4bit": 24,
                "q3": 20,
                "q2": 14,
                "small": 0,
            }
            return t4_defaults.get(preset.key, 28)
        return preset.l4_cpu_expert_layers


def load_config() -> CliConfig:
    path = get_config_path()
    if not path.exists():
        return CliConfig()
    try:
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return CliConfig()
    valid_fields = {f.name for f in CliConfig.__dataclass_fields__.values()}
    filtered = {k: v for k, v in raw.items() if k in valid_fields}
    return CliConfig(**filtered)


def save_config(cfg: CliConfig) -> Path:
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")
    return path
