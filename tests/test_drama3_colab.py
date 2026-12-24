"""Comprehensive unit & CLI tests for drama3-colab (no live Colab calls)."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import struct
import wave
from pathlib import Path
from typing import Any, Callable, Optional

import pytest
from typer.testing import CliRunner

from drama3_colab import remote_scripts
from drama3_colab.audio_utils import (
    encode_output_audio,
    ensure_reference_wav,
    inspect_wav,
    is_standard_pcm16_wav,
)
from drama3_colab.cli import app
from drama3_colab.client import Drama3Client
from drama3_colab.colab import (
    ColabBridge,
    ExecResult,
    JSON_BEGIN,
    JSON_END,
    SessionInfo,
    extract_sentinel_json,
    parse_sessions_output,
)
from drama3_colab.config import CliConfig, MODEL_PRESETS, load_config, save_config
from drama3_colab.script_utils import (
    format_directed_text,
    parse_dialogue_script,
    parse_speaker_assignment,
    validate_drama3_text,
)
from drama3_colab.store import LoraStore, TakeStore, VoiceStore


def _make_wav(path: Path, *, sample_rate: int = 44100, channels: int = 1, seconds: float = 0.2) -> Path:
    nframes = int(sample_rate * seconds)
    samples = [
        int(10000 * math.sin(2 * math.pi * 440.0 * i / sample_rate))
        for i in range(nframes * channels)
    ]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(struct.pack("<" + "h" * len(samples), *samples))
    return path


# ---------------------------------------------------------------------------
# 1. Remote script compilation sanity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "script_name",
    [
        "BOOTSTRAP_SCRIPT",
        "INFER_SCRIPT",
        "STATUS_SCRIPT",
        "LOGS_SCRIPT",
        "PREPARE_PATHS_SCRIPT",
        "TRANSCRIBE_SCRIPT",
    ],
)
def test_remote_scripts_compile_cleanly(script_name: str) -> None:
    source = getattr(remote_scripts, script_name)
    assert isinstance(source, str) and len(source) > 50
    compile(source, f"<remote:{script_name}>", "exec")


# ---------------------------------------------------------------------------
# 2. Config & Model Presets
# ---------------------------------------------------------------------------


def test_config_roundtrip_and_presets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRAMA3_CONFIG_DIR", str(tmp_path / "cfg"))
    cfg = load_config()
    assert cfg.gpu == "L4"
    assert cfg.quant == "q4"
    assert cfg.resolve_cpu_expert_layers("q4", "L4") == MODEL_PRESETS["q4"].l4_cpu_expert_layers
    assert cfg.resolve_cpu_expert_layers("q3", "L4") == 0
    assert cfg.resolve_cpu_expert_layers("q4", "A100") == 0
    assert cfg.resolve_cpu_expert_layers("q4", "T4") == 28
    assert cfg.resolve_cpu_expert_layers("q3", "T4") == 20

    cfg.quant = "q3"
    cfg.session_name = "my-l4"
    cfg.colab_auth = "adc"
    save_config(cfg)

    reloaded = load_config()
    assert reloaded.quant == "q3"
    assert reloaded.session_name == "my-l4"
    assert reloaded.colab_auth == "adc"


def test_unknown_preset_raises() -> None:
    cfg = CliConfig()
    with pytest.raises(ValueError, match="Unknown quant preset"):
        cfg.resolve_preset("nonexistent")


# ---------------------------------------------------------------------------
# 3. ColabBridge helpers
# ---------------------------------------------------------------------------


def test_extract_sentinel_json_ignores_chatter() -> None:
    noisy = (
        "[colab] Update available!\n"
        "[drama3-l4] Downloading...\n"
        f"{JSON_BEGIN}\n"
        '{"ok": true, "frames": 42}\n'
        f"{JSON_END}\n"
        "trailing noise\n"
    )
    assert extract_sentinel_json(noisy) == {"ok": True, "frames": 42}
    assert extract_sentinel_json("no markers here") is None


def test_parse_sessions_output() -> None:
    sample = (
        "[drama3] m-s-abc123 | Hardware: L4 | Shape: Standard | Variant: GPU | Status: IDLE\n"
        "[?] m-s-orphan | Hardware: T4 | Shape: High-RAM | Variant: GPU\n"
        "[colab] Something else\n"
    )
    parsed = parse_sessions_output(sample)
    assert len(parsed) == 2
    assert parsed[0].name == "drama3"
    assert parsed[0].hardware == "L4"
    assert parsed[0].status == "IDLE"
    assert parsed[1].name == "?"
    assert parsed[1].hardware == "T4"


def test_colab_bridge_base_cmd_and_proxy() -> None:
    cfg = CliConfig(colab_auth="adc", colab_config="/tmp/c.json", colab_public_api=True)
    bridge = ColabBridge(cfg, executable="colab")
    assert bridge.base_cmd() == [
        "colab", "--auth", "adc", "--config", "/tmp/c.json", "--public-api"
    ]
    proxy = bridge.build_proxy_command("drama3", identity="/home/u/.ssh/id_ed25519")
    assert "--proxy-mode" in proxy
    assert "drama3" in proxy
    assert "--identity" in proxy
    assert ColabBridge._is_transient_network_error("Errno 101 Network is unreachable") is True
    assert ColabBridge._is_transient_network_error("ReadTimeout: timed out") is True
    assert ColabBridge._is_transient_network_error("Session not found") is False


# ---------------------------------------------------------------------------
# 4. Drama 3 Prompt & Dialogue Utilities
# ---------------------------------------------------------------------------


def test_validate_and_format_drama3_text() -> None:
    assert validate_drama3_text("<|speaker:0|> [sighs] Hello <whisper>world</whisper>.")
    assert validate_drama3_text("<|speaker:15|> Last valid speaker.")

    with pytest.raises(ValueError, match="speaker:16"):
        validate_drama3_text("<|speaker:16|> Too high.")
    with pytest.raises(ValueError, match="reserved control token"):
        validate_drama3_text("<|im_start|> injected")
    with pytest.raises(ValueError, match="must not be empty"):
        validate_drama3_text("   ")

    directed = format_directed_text(
        "So this is goodbye.",
        direction="icy calm",
        style="quiet",
        language="en",
        speaker=0,
    )
    assert directed.startswith("<|speaker:0|> Direction: icy calm\nLine: [quiet] So this is goodbye.")
    assert directed.endswith("[language: en]")


def test_parse_json_dialogue_and_speaker_assignments(tmp_path: Path) -> None:
    script = tmp_path / "scene.json"
    script.write_text(
        json.dumps(
            {
                "speakers": ["narrator", "detective"],
                "lines": [
                    {"speaker": "narrator", "direction": "calm", "text": "Rain tapped the glass."},
                    {"speaker": "detective", "text": "We're out of time.", "language": "en"},
                ],
            }
        ),
        encoding="utf-8",
    )
    text, mapping = parse_dialogue_script(script_file=script)
    assert mapping == {"narrator": 0, "detective": 1}
    assert "<|speaker:0|> [calm] Rain tapped the glass." in text
    assert "<|speaker:1|> We're out of time. [language: en]" in text

    assert parse_speaker_assignment("narrator=alice", mapping) == (0, "alice", None)
    assert parse_speaker_assignment("1=bob.wav::Hello there.", mapping) == (1, "bob.wav", "Hello there.")
    with pytest.raises(ValueError, match="Unknown speaker"):
        parse_speaker_assignment("villain=eve", mapping)


# ---------------------------------------------------------------------------
# 5. Stores (Voices, Takes, LoRAs) & Audio Utils
# ---------------------------------------------------------------------------


def test_voice_take_and_lora_stores(tmp_path: Path) -> None:
    voices = VoiceStore(tmp_path / "voices")
    codes = [[1, 2, 3] for _ in range(10)]
    voices.save("alice", text="Hello world.", vq_codes=codes, source_file="alice.wav")
    assert voices.exists("alice")
    loaded = voices.load("alice")
    assert loaded["frames"] == 3
    assert loaded["text"] == "Hello world."
    assert len(voices.list_all()) == 1
    assert voices.delete("alice") is True
    assert not voices.exists("alice")

    takes = TakeStore(tmp_path / "takes")
    payload = base64.b64encode(json.dumps({"text": "Wednesday.", "vq_codes": codes}).encode()).decode()
    artifact = {
        "id": "drama3_take",
        "kind": "acoustic_tokens",
        "payload": payload,
        "meta": {"family": "fish_drama3", "schema": "drama3_take_v1"},
    }
    takes.save(
        "take1",
        text="Wednesday.",
        artifact=artifact,
        decoded={"text": "Wednesday.", "vq_codes": codes},
        audio_seconds=1.5,
        seed=42,
    )
    assert takes.artifact_for("take1")["id"] == "drama3_take"
    assert len(takes.list_all()) == 1
    assert takes.delete("take1") is True

    adapter_dir = tmp_path / "my_lora"
    adapter_dir.mkdir()
    desc_bytes = json.dumps({"format": "drama3-tower-qkv-o-v1", "rank": 8, "alpha": 16, "sha256": "0" * 64}).encode()
    (adapter_dir / "adapter.json").write_bytes(desc_bytes)
    (adapter_dir / "adapter.safetensors").write_bytes(b"fake-safetensors")
    expected_sha = hashlib.sha256(desc_bytes).hexdigest()

    loras = LoraStore(tmp_path / "loras.json")
    aid, desc = loras.validate_adapter_dir(adapter_dir)
    assert aid == expected_sha
    assert desc["rank"] == 8
    loras.register("hero", adapter_id=aid, descriptor=desc, source_dir=adapter_dir)
    assert loras.resolve_id("hero") == expected_sha
    assert loras.resolve_id(expected_sha.upper()) == expected_sha


def test_audio_utils_inspect_and_normalize(tmp_path: Path) -> None:
    wav_44k = _make_wav(tmp_path / "ref.wav", sample_rate=44100, channels=1)
    assert is_standard_pcm16_wav(wav_44k)
    info = inspect_wav(wav_44k)
    assert info["sample_rate"] == 44100
    assert info["channels"] == 1
    assert info["rms"] > 0.1
    assert ensure_reference_wav(wav_44k, tmp_path / "work") == wav_44k

    wav_16k_stereo = _make_wav(tmp_path / "stereo16k.wav", sample_rate=16000, channels=2)
    assert not is_standard_pcm16_wav(wav_16k_stereo)
    normalized = ensure_reference_wav(wav_16k_stereo, tmp_path / "work2")
    assert is_standard_pcm16_wav(normalized)

    mp3_out = encode_output_audio(wav_44k, tmp_path / "out.mp3", channels=1, bitrate="128k")
    assert mp3_out.is_file() and mp3_out.stat().st_size > 0
    wav_out = encode_output_audio(wav_16k_stereo, tmp_path / "out_mono.wav", channels=1, bitrate="128k")
    assert inspect_wav(wav_out)["channels"] == 1


# ---------------------------------------------------------------------------
# 6. Mocked End-to-End Client & CLI Tests
# ---------------------------------------------------------------------------


class FakeBridge:
    """In-memory mock of ColabBridge for deterministic CLI integration testing."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.sessions: dict[str, SessionInfo] = {}
        self.uploaded: dict[str, bytes] = {}
        self.last_job: Optional[dict[str, Any]] = None
        self.last_boot_cfg: Optional[dict[str, Any]] = None
        self.executable = "colab"

    def is_installed(self) -> bool:
        return True

    def list_sessions(self) -> list[SessionInfo]:
        return list(self.sessions.values())

    def find_session(self, name: str) -> Optional[SessionInfo]:
        return self.sessions.get(name)

    def usage(self) -> str:
        return "Current balance: 100.00 compute units"

    def create_session(self, name: str, *, gpu: str = "L4", high_mem: bool = False, on_line=None) -> None:
        self.sessions[name] = SessionInfo(
            name=name, endpoint="m-s-mock", hardware=gpu, shape="Standard", variant="GPU", status="IDLE"
        )

    def stop_session(self, name: Optional[str] = None, *, stop_all: bool = False) -> str:
        if stop_all:
            self.sessions.clear()
            return "Stopped all"
        self.sessions.pop(name or "", None)
        return f"Stopped {name}"

    def upload(self, session_name: str, local_path: Path, remote_path: str) -> None:
        self.uploaded[remote_path] = local_path.read_bytes()

    def download(self, session_name: str, remote_path: str, local_path: Path) -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if remote_path.endswith(".wav"):
            _make_wav(local_path, seconds=0.5)
        elif remote_path.endswith(".ref.json"):
            codes = [[10, 20, 30, 40] for _ in range(10)]
            decoded = {"text": "Cloned transcript.", "vq_codes": codes}
            art = {
                "id": "drama3_reference_0",
                "kind": "acoustic_tokens",
                "payload": base64.b64encode(json.dumps(decoded).encode()).decode(),
                "meta": {"family": "fish_drama3", "schema": "drama3_reference_v1"},
            }
            local_path.write_text(json.dumps({"artifact": art, "decoded": decoded}), encoding="utf-8")
        elif remote_path.endswith(".take.json"):
            codes = [[5, 6, 7] for _ in range(10)]
            text = (self.last_job or {}).get("request", {}).get("text", "Hello")
            decoded = {"text": text, "vq_codes": codes}
            art = {
                "id": "drama3_take",
                "kind": "acoustic_tokens",
                "payload": base64.b64encode(json.dumps(decoded).encode()).decode(),
                "meta": {"family": "fish_drama3", "schema": "drama3_take_v1"},
            }
            local_path.write_text(json.dumps({"artifact": art, "decoded": decoded}), encoding="utf-8")

    def exec_python(
        self,
        session_name: str,
        code: str,
        *,
        env: Optional[dict[str, str]] = None,
        timeout: int = 0,
        stream: bool = True,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> ExecResult:
        env = env or {}
        if "DRAMA3_BOOT_CONFIG" in env:
            self.last_boot_cfg = json.loads(env["DRAMA3_BOOT_CONFIG"])
            return ExecResult(
                stdout="",
                stderr="",
                data={
                    "status": "ready",
                    "pid": 1234,
                    "port": 8035,
                    "version": "audiocpp_server v0.9.9",
                    "quant": self.last_boot_cfg["quant"],
                    "filename": self.last_boot_cfg["filename"],
                    "cpu_expert_layers": self.last_boot_cfg["cpu_expert_layers"],
                    "context_length": self.last_boot_cfg["context_length"],
                    "perf_mode": self.last_boot_cfg["perf_mode"],
                    "hardware": {
                        "gpu_name": "NVIDIA L4",
                        "vram_total_mib": 23034,
                        "cuda_arch": "89",
                        "ram_avail_gib": 50.0,
                        "ram_total_gib": 53.0,
                    },
                },
            )
        if "DRAMA3_PREPARE_SPEC" in env:
            spec = json.loads(env["DRAMA3_PREPARE_SPEC"])
            return ExecResult(
                stdout="",
                stderr="",
                data={"exists": {p: p in self.uploaded for p in spec.get("check_files", [])}},
            )
        if "DRAMA3_JOB_PATH" in env:
            job_bytes = self.uploaded[env["DRAMA3_JOB_PATH"]]
            self.last_job = json.loads(job_bytes.decode("utf-8"))
            req = self.last_job["request"]
            if (req.get("options") or {}).get("encode_reference_only"):
                return ExecResult(
                    stdout="",
                    stderr="",
                    data={
                        "ok": True,
                        "model": self.last_job["model"],
                        "wall_seconds": 0.4,
                        "ref_artifact_remote": "/content/drama3/artifacts/mock.ref.json",
                    },
                )
            return ExecResult(
                stdout="",
                stderr="",
                data={
                    "ok": True,
                    "model": self.last_job["model"],
                    "wall_seconds": 0.8,
                    "audio_seconds": 0.5,
                    "sample_rate": 44100,
                    "frames": 12,
                    "rtf": 1.6,
                    "rms": 0.25,
                    "reached_limit": False,
                    "output_wav_remote": "/content/drama3/outputs/mock.wav",
                    "take_artifact_remote": "/content/drama3/artifacts/mock.take.json",
                },
            )
        if "DRAMA3_AUDIO_PATH" in env:
            return ExecResult(stdout="", stderr="", data={"text": "Auto transcribed text.", "language": "en"})
        return ExecResult(stdout="", stderr="", data={"gpu": {"name": "NVIDIA L4"}, "server_alive": True})


def test_full_cli_workflow_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRAMA3_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("DRAMA3_DATA_DIR", str(tmp_path / "data"))

    fake_bridge = FakeBridge(tmp_path)

    def _patched_make_client(*, auth=None, colab_config=None):
        cfg = load_config()
        return cfg, Drama3Client(cfg, bridge=fake_bridge)

    monkeypatch.setattr("drama3_colab.cli._make_client", _patched_make_client)
    runner = CliRunner()

    # 1. Provision L4 session
    r = runner.invoke(app, ["up", "--quant", "q3"])
    assert r.exit_code == 0, r.output
    assert fake_bridge.last_boot_cfg is not None
    assert fake_bridge.last_boot_cfg["quant"] == "q3"
    assert fake_bridge.last_boot_cfg["cpu_expert_layers"] == 0

    # 2. Speak with direction + duration + save take
    out1 = tmp_path / "hello.wav"
    r = runner.invoke(
        app,
        [
            "speak",
            "The report is due on Wednesday.",
            "--direction",
            "calm and measured",
            "--duration",
            "2.0",
            "--postprocess",
            "--seed",
            "42",
            "--save-take",
            "wed",
            "-o",
            str(out1),
        ],
    )
    assert r.exit_code == 0, r.output
    assert out1.is_file()
    assert fake_bridge.last_job["model"] == "drama-3"
    assert fake_bridge.last_job["request"]["options"]["duration_sec"] == 2.0
    assert fake_bridge.last_job["request"]["options"]["postprocess_output"] is True

    # 3. Edit saved take
    out2 = tmp_path / "thursday.wav"
    r = runner.invoke(
        app,
        ["edit", "--from-take", "wed", "The report is due on Thursday.", "--save-take", "thu", "-o", str(out2)],
    )
    assert r.exit_code == 0, r.output
    assert out2.is_file()
    assert fake_bridge.last_job["request"]["artifacts"][0]["id"] == "drama3_take"

    # 4. Multi-turn director revision
    out3 = tmp_path / "revised.wav"
    r = runner.invoke(
        app,
        ["revise", "--from-take", "thu", "--note", "warmer and slightly slower", "-o", str(out3)],
    )
    assert r.exit_code == 0, r.output
    assert "Direction: warmer and slightly slower" in fake_bridge.last_job["request"]["text"]

    # 5. Encode voice + reuse in dialogue
    ref_wav = _make_wav(tmp_path / "alice_ref.wav")
    r = runner.invoke(app, ["voice", "encode", "alice", "--ref", str(ref_wav), "--auto-transcribe"])
    assert r.exit_code == 0, r.output

    out_dlg = tmp_path / "scene.wav"
    r = runner.invoke(
        app,
        [
            "dialogue",
            "<|speaker:0|> [whispers] Did you hear that?\n<|speaker:1|> Relax, it is only the wind.",
            "--speaker",
            "0=alice",
            "-o",
            str(out_dlg),
        ],
    )
    assert r.exit_code == 0, r.output
    refs = json.loads(fake_bridge.last_job["request"]["options"]["references"])
    assert len(refs) == 1
    assert refs[0]["text"].startswith("<|speaker:0|> ")
    assert len(refs[0]["vq_codes"]) == 10

    # 6. Down stops session
    r = runner.invoke(app, ["down"])
    assert r.exit_code == 0, r.output
    assert fake_bridge.list_sessions() == []
