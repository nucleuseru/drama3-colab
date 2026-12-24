"""High-level orchestration client for Fish Audio Drama 3 on Google Colab L4."""

from __future__ import annotations

import json
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .audio_utils import encode_output_audio, ensure_reference_wav
from .colab import ColabBridge, ColabError, SessionInfo, sha256_file
from .config import (
    CliConfig,
    REMOTE_JOBS_DIR,
    REMOTE_LORAS_DIR,
    REMOTE_REFS_DIR,
)
from .remote_scripts import (
    BOOTSTRAP_SCRIPT,
    INFER_SCRIPT,
    LOGS_SCRIPT,
    PREPARE_PATHS_SCRIPT,
    STATUS_SCRIPT,
    TRANSCRIBE_SCRIPT,
)
from .script_utils import ensure_speaker_prefix, validate_drama3_text
from .store import LoraStore, TakeStore, VoiceStore


@dataclass
class SynthesisResult:
    output_path: Path
    wall_seconds: float
    audio_seconds: float
    sample_rate: int
    frames: Optional[int]
    rtf: Optional[float]
    rms: Optional[float]
    reached_limit: bool
    model: str
    ttft_ms: Optional[float] = None
    saved_take_name: Optional[str] = None
    saved_take_path: Optional[Path] = None


class Drama3Client:
    """Orchestrates Colab L4 provisioning, file transfer, and Drama 3 inference."""

    def __init__(
        self,
        config: CliConfig,
        *,
        bridge: Optional[ColabBridge] = None,
        voices: Optional[VoiceStore] = None,
        takes: Optional[TakeStore] = None,
        loras: Optional[LoraStore] = None,
    ) -> None:
        self.config = config
        self.bridge = bridge or ColabBridge(config)
        self.voices = voices or VoiceStore()
        self.takes = takes or TakeStore()
        self.loras = loras or LoraStore()

    def ensure_session_active(
        self,
        session_name: Optional[str] = None,
        *,
        auto_up: bool = False,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> str:
        name = session_name or self.config.session_name
        existing = self.bridge.find_session(name)
        if existing is not None:
            return name
        if auto_up:
            self.up(session_name=name, on_line=on_line)
            return name
        raise ColabError(
            f"Colab session '{name}' is not running.",
            hint=f"Start an L4 runtime first with: drama3 up -s {name}",
        )

    def up(
        self,
        *,
        session_name: Optional[str] = None,
        gpu: Optional[str] = None,
        quant: Optional[str] = None,
        cpu_expert_layers: Optional[int] = None,
        context_length: Optional[int] = None,
        perf_mode: Optional[str] = None,
        cache_dir: Optional[str] = None,
        warmup: bool = False,
        force_reinstall: bool = False,
        skip_setup: bool = False,
        high_mem: bool = False,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        name = session_name or self.config.session_name
        target_gpu = (gpu or self.config.gpu).upper()
        preset = self.config.resolve_preset(quant)
        layers = (
            cpu_expert_layers
            if cpu_expert_layers is not None
            else self.config.resolve_cpu_expert_layers(preset.key, target_gpu)
        )

        existing = self.bridge.find_session(name)
        created = False
        if existing is None:
            if on_line:
                on_line(f"Provisioning Google Colab {target_gpu} session '{name}'...")
            self.bridge.create_session(name, gpu=target_gpu, high_mem=high_mem, on_line=on_line)
            created = True
        else:
            if on_line:
                on_line(
                    f"Reusing active Colab session '{name}' ({existing.hardware}, {existing.endpoint})."
                )

        if skip_setup:
            return {"status": "session_ready", "session": name, "created": created}

        boot_cfg = {
            "quant": preset.key,
            "repo_id": preset.repo_id,
            "filename": preset.filename,
            "revision": preset.revision,
            "server_port": self.config.server_port,
            "cpu_expert_layers": layers,
            "context_length": context_length or self.config.context_length,
            "perf_mode": perf_mode or self.config.perf_mode,
            "codec_window_frames": self.config.codec_window_frames,
            "codec_overlap": self.config.codec_overlap,
            "reuse_prefill": self.config.reuse_prefill,
            "reuse_reference_prefill": self.config.reuse_reference_prefill,
            "cache_dir": cache_dir if cache_dir is not None else self.config.cache_dir,
            "warmup": warmup,
            "force_reinstall": force_reinstall,
        }
        res = self.bridge.exec_python(
            name,
            BOOTSTRAP_SCRIPT,
            env={"DRAMA3_BOOT_CONFIG": json.dumps(boot_cfg)},
            timeout=180,
            stream=True,
            on_line=on_line,
        )
        if not res.data:
            raise ColabError(
                "Bootstrap script did not return structured status output.",
                stdout=res.stdout,
                stderr=res.stderr,
            )
        res.data["session"] = name
        res.data["created"] = created
        return res.data

    def down(
        self, *, session_name: Optional[str] = None, stop_all: bool = False
    ) -> str:
        name = None if stop_all else (session_name or self.config.session_name)
        return self.bridge.stop_session(name, stop_all=stop_all)

    def status(self, *, session_name: Optional[str] = None) -> dict[str, Any]:
        name = session_name or self.config.session_name
        sessions = self.bridge.list_sessions()
        active: Optional[SessionInfo] = next((s for s in sessions if s.name == name), None)
        usage_text = ""
        try:
            usage_text = self.bridge.usage()
        except ColabError:
            pass
        result: dict[str, Any] = {
            "session_name": name,
            "active_session": active.__dict__ if active else None,
            "all_sessions": [s.__dict__ for s in sessions],
            "usage": usage_text,
            "remote": None,
        }
        if active is not None:
            res = self.bridge.exec_python(
                name,
                STATUS_SCRIPT,
                env={"DRAMA3_PORT": str(self.config.server_port)},
                timeout=60,
                stream=False,
            )
            result["remote"] = res.data
        return result

    def logs(
        self,
        *,
        session_name: Optional[str] = None,
        kind: str = "server",
        lines: int = 60,
    ) -> str:
        name = self.ensure_session_active(session_name)
        res = self.bridge.exec_python(
            name,
            LOGS_SCRIPT,
            env={"DRAMA3_LOG_KIND": kind, "DRAMA3_LOG_LINES": str(lines)},
            timeout=60,
            stream=False,
        )
        if not res.data:
            return res.stdout
        return str(res.data.get("text", ""))

    def _upload_cached_file(
        self,
        session_name: str,
        local_path: Path,
        remote_dir: str,
        *,
        remote_name: Optional[str] = None,
    ) -> str:
        digest = sha256_file(local_path)[:16]
        filename = remote_name or f"{digest}{local_path.suffix.lower() or '.bin'}"
        remote_path = f"{remote_dir.rstrip('/')}/{filename}"
        prep = self.bridge.exec_python(
            session_name,
            PREPARE_PATHS_SCRIPT,
            env={
                "DRAMA3_PREPARE_SPEC": json.dumps(
                    {"dirs": [remote_dir], "check_files": [remote_path]}
                )
            },
            timeout=60,
            stream=False,
        )
        already = bool((prep.data or {}).get("exists", {}).get(remote_path, False))
        if not already:
            self.bridge.upload(session_name, local_path, remote_path)
        return remote_path

    def upload_reference_audio(self, session_name: str, local_audio: Path) -> str:
        with tempfile.TemporaryDirectory(prefix="drama3_ref_") as tmp:
            wav_path = ensure_reference_wav(local_audio, Path(tmp))
            return self._upload_cached_file(session_name, wav_path, REMOTE_REFS_DIR)

    def auto_transcribe_remote(
        self,
        session_name: str,
        remote_audio_path: str,
        *,
        asr_model: str = "base",
        on_line: Optional[Callable[[str], None]] = None,
    ) -> str:
        res = self.bridge.exec_python(
            session_name,
            TRANSCRIBE_SCRIPT,
            env={"DRAMA3_AUDIO_PATH": remote_audio_path, "DRAMA3_ASR_MODEL": asr_model},
            timeout=0,
            stream=True,
            on_line=on_line,
        )
        text = ((res.data or {}).get("text") or "").strip()
        if not text:
            raise ColabError("Auto-transcription produced an empty transcript; please pass --ref-text explicitly.")
        return text

    def _run_remote_job(
        self,
        session_name: str,
        *,
        request_payload: dict[str, Any],
        model_id: str = "drama-3",
        stream: bool = False,
        timeout: int = 900,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        job = {
            "job_id": job_id,
            "port": self.config.server_port,
            "model": model_id,
            "stream": stream,
            "timeout": timeout,
            "request": request_payload,
        }
        with tempfile.TemporaryDirectory(prefix="drama3_job_") as tmp:
            local_job = Path(tmp) / f"{job_id}.json"
            local_job.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
            remote_job = f"{REMOTE_JOBS_DIR}/{job_id}.json"
            self.bridge.exec_python(
                session_name,
                PREPARE_PATHS_SCRIPT,
                env={"DRAMA3_PREPARE_SPEC": json.dumps({"dirs": [REMOTE_JOBS_DIR], "check_files": []})},
                timeout=60,
                stream=False,
            )
            self.bridge.upload(session_name, local_job, remote_job)

        res = self.bridge.exec_python(
            session_name,
            INFER_SCRIPT,
            env={"DRAMA3_JOB_PATH": remote_job},
            timeout=180,
            stream=True,
            on_line=on_line,
        )
        if not res.data or not res.data.get("ok"):
            raise ColabError(
                "Remote Drama 3 inference did not complete cleanly.",
                stdout=res.stdout,
                stderr=res.stderr,
            )
        return res.data

    def encode_voice(
        self,
        voice_name: str,
        ref_audio: Path,
        *,
        ref_text: Optional[str] = None,
        auto_transcribe: bool = False,
        session_name: Optional[str] = None,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> tuple[Path, dict[str, Any]]:
        name = self.ensure_session_active(session_name, on_line=on_line)
        if on_line:
            on_line(f"Preparing and uploading reference audio '{ref_audio.name}'...")
        remote_wav = self.upload_reference_audio(name, ref_audio)
        transcript = (ref_text or "").strip()
        if not transcript:
            if not auto_transcribe:
                raise ValueError(
                    "Reference transcript is required for Drama 3 voice cloning. "
                    "Pass --ref-text '...' or --auto-transcribe."
                )
            transcript = self.auto_transcribe_remote(name, remote_wav, on_line=on_line)
            if on_line:
                on_line(f"Transcribed reference: {transcript}")

        if on_line:
            on_line("Encoding reference voice into Drama 3 VQ acoustic tokens on Colab GPU...")
        data = self._run_remote_job(
            name,
            request_payload={
                "text": "Prepare reference.",
                "voice_ref": remote_wav,
                "options": {
                    "reference_text": transcript,
                    "encode_reference_only": True,
                },
            },
            model_id="drama-3",
            on_line=on_line,
        )
        ref_remote = data.get("ref_artifact_remote")
        if not ref_remote:
            raise ColabError("Server did not return a drama3_reference artifact.")

        with tempfile.TemporaryDirectory(prefix="drama3_ref_dl_") as tmp:
            local_ref_json = Path(tmp) / "ref.json"
            self.bridge.download(name, ref_remote, local_ref_json)
            ref_bundle = json.loads(local_ref_json.read_text(encoding="utf-8"))

        decoded = ref_bundle["decoded"]
        saved_path = self.voices.save(
            voice_name,
            text=decoded.get("text") or transcript,
            vq_codes=decoded["vq_codes"],
            source_file=ref_audio.name,
        )
        return saved_path, self.voices.load(voice_name)

    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        session_name: Optional[str] = None,
        voice: Optional[str] = None,
        ref_audio: Optional[Path] = None,
        ref_text: Optional[str] = None,
        auto_transcribe: bool = False,
        speaker_refs: Optional[list[tuple[int, str, Optional[str]]]] = None,
        previous_takes: Optional[list[str]] = None,
        previous_audio: Optional[tuple[Path, str]] = None,
        save_take: Optional[str] = None,
        seed: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        max_tokens: Optional[int] = None,
        duration_sec: Optional[float] = None,
        postprocess: bool = False,
        chunk_size: Optional[int] = None,
        chunk_mode: Optional[str] = None,
        skip_empty_chunks: bool = False,
        stream: bool = False,
        lora: Optional[str] = None,
        output_channels: Optional[int] = None,
        output_bitrate: Optional[str] = None,
        auto_up: bool = False,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> SynthesisResult:
        validate_drama3_text(text)
        name = self.ensure_session_active(session_name, auto_up=auto_up, on_line=on_line)

        if duration_sec is not None and (stream or lora is not None):
            raise ValueError(
                "`--duration` is only supported in offline mode (cannot be combined with `--stream` or `--lora`)."
            )

        options: dict[str, Any] = {
            "temperature": temperature if temperature is not None else self.config.default_temperature,
            "top_p": top_p if top_p is not None else self.config.default_top_p,
            "top_k": top_k if top_k is not None else self.config.default_top_k,
            "text_chunk_size": chunk_size if chunk_size is not None else self.config.default_chunk_size,
            "text_chunk_mode": chunk_mode or self.config.default_chunk_mode,
        }
        if skip_empty_chunks:
            options["skip_empty_chunks"] = True
        if duration_sec is not None:
            options["duration_sec"] = duration_sec
        if postprocess:
            options["postprocess_output"] = True

        request_payload: dict[str, Any] = {
            "text": text,
            "max_tokens": max_tokens if max_tokens is not None else self.config.default_max_tokens,
            "options": options,
        }
        if seed is not None:
            request_payload["seed"] = seed

        # Resolve single voice or multi-speaker references.
        if speaker_refs:
            ordered = sorted(speaker_refs, key=lambda item: item[0])
            refs_json: list[dict[str, Any]] = []
            for spk_idx, target, inline_transcript in ordered:
                if self.voices.exists(target) and inline_transcript is None:
                    vdata = self.voices.load(target)
                    refs_json.append(
                        {
                            "text": ensure_speaker_prefix(vdata["text"], spk_idx),
                            "vq_codes": vdata["vq_codes"],
                        }
                    )
                else:
                    audio_path = Path(target).expanduser()
                    remote_wav = self.upload_reference_audio(name, audio_path)
                    transcript = (inline_transcript or "").strip()
                    if not transcript:
                        if auto_transcribe:
                            transcript = self.auto_transcribe_remote(name, remote_wav, on_line=on_line)
                        else:
                            raise ValueError(
                                f"Speaker {spk_idx} reference '{target}' requires a transcript "
                                "(use `INDEX=file.wav::Transcript` or pass `--auto-transcribe`)."
                            )
                    refs_json.append(
                        {
                            "text": ensure_speaker_prefix(transcript, spk_idx),
                            "audio_path": remote_wav,
                        }
                    )
            options["references"] = json.dumps(refs_json, ensure_ascii=False)
        elif voice:
            vdata = self.voices.load(voice)
            options["references"] = json.dumps(
                [{"text": vdata["text"], "vq_codes": vdata["vq_codes"]}],
                ensure_ascii=False,
            )
        elif ref_audio is not None:
            if on_line:
                on_line(f"Uploading reference audio '{ref_audio.name}'...")
            remote_wav = self.upload_reference_audio(name, ref_audio)
            transcript = (ref_text or "").strip()
            if not transcript:
                if auto_transcribe:
                    transcript = self.auto_transcribe_remote(name, remote_wav, on_line=on_line)
                    if on_line:
                        on_line(f"Transcribed reference: {transcript}")
                else:
                    raise ValueError(
                        "Voice cloning requires the reference audio's transcript. "
                        "Pass --ref-text '...' or --auto-transcribe."
                    )
            request_payload["voice_ref"] = remote_wav
            options["reference_text"] = transcript

        # Resolve continuation / edit / multi-turn revision history.
        artifacts_in: list[dict[str, Any]] = []
        for take_name in previous_takes or []:
            artifacts_in.append(self.takes.artifact_for(take_name))
        if artifacts_in:
            request_payload["artifacts"] = artifacts_in

        if previous_audio is not None:
            prev_wav_local, prev_text = previous_audio
            if not prev_text.strip():
                raise ValueError("--prev-text is required when passing --prev-audio.")
            remote_prev = self.upload_reference_audio(name, prev_wav_local)
            options["previous_takes"] = json.dumps(
                [{"text": prev_text.strip(), "audio_path": remote_prev}],
                ensure_ascii=False,
            )

        # Select offline vs streaming server profile.
        use_streaming_model = stream or lora is not None
        model_id = "drama-3-stream" if use_streaming_model else "drama-3"
        if lora is not None:
            options["lora_id"] = self.loras.resolve_id(lora) if lora else ""

        if on_line:
            mode_label = "streaming" if stream else "offline"
            on_line(f"Generating Drama 3 audio on Colab GPU ({model_id}, {mode_label})...")

        data = self._run_remote_job(
            name,
            request_payload=request_payload,
            model_id=model_id,
            stream=stream,
            on_line=on_line,
        )

        out_wav_remote = data.get("output_wav_remote")
        if not out_wav_remote:
            raise ColabError("Drama 3 completed without returning audio output.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        channels = output_channels if output_channels is not None else self.config.default_output_channels
        bitrate = output_bitrate or self.config.default_output_bitrate
        with tempfile.TemporaryDirectory(prefix="drama3_out_") as tmp:
            raw_wav = Path(tmp) / "raw_output.wav"
            self.bridge.download(name, out_wav_remote, raw_wav)
            encode_output_audio(raw_wav, output_path, channels=channels, bitrate=bitrate)

        saved_take_path: Optional[Path] = None
        if save_take and data.get("take_artifact_remote"):
            with tempfile.TemporaryDirectory(prefix="drama3_take_dl_") as tmp:
                local_take_json = Path(tmp) / "take.json"
                self.bridge.download(name, data["take_artifact_remote"], local_take_json)
                bundle = json.loads(local_take_json.read_text(encoding="utf-8"))
            saved_take_path = self.takes.save(
                save_take,
                text=text,
                artifact=bundle["artifact"],
                decoded=bundle["decoded"],
                audio_path=output_path,
                audio_seconds=data.get("audio_seconds"),
                seed=seed,
            )

        return SynthesisResult(
            output_path=output_path,
            wall_seconds=float(data.get("wall_seconds", 0.0)),
            audio_seconds=float(data.get("audio_seconds", 0.0)),
            sample_rate=int(data.get("sample_rate", 44100)),
            frames=data.get("frames"),
            rtf=data.get("rtf"),
            rms=data.get("rms"),
            reached_limit=bool(data.get("reached_limit", False)),
            model=str(data.get("model", model_id)),
            ttft_ms=data.get("ttft_ms"),
            saved_take_name=save_take if saved_take_path else None,
            saved_take_path=saved_take_path,
        )

    def install_lora(
        self,
        adapter_dir: Path,
        *,
        alias: str,
        session_name: Optional[str] = None,
        on_line: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        adapter_id, descriptor = self.loras.validate_adapter_dir(adapter_dir)
        name = self.ensure_session_active(session_name, on_line=on_line)
        remote_dir = f"{REMOTE_LORAS_DIR}/{adapter_id}"
        if on_line:
            on_line(f"Uploading Drama 3 tower LoRA '{alias}' ({adapter_id[:12]}...)...")
        self.bridge.exec_python(
            name,
            PREPARE_PATHS_SCRIPT,
            env={"DRAMA3_PREPARE_SPEC": json.dumps({"dirs": [remote_dir], "check_files": []})},
            timeout=60,
            stream=False,
        )
        self.bridge.upload(name, adapter_dir / "adapter.json", f"{remote_dir}/adapter.json")
        self.bridge.upload(name, adapter_dir / "adapter.safetensors", f"{remote_dir}/adapter.safetensors")
        return self.loras.register(
            alias,
            adapter_id=adapter_id,
            descriptor=descriptor,
            source_dir=adapter_dir,
        )
