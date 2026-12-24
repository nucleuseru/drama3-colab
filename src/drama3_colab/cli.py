"""Command-line interface for Fish Audio Drama 3 with Google Colab GPU offloading."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .audio_utils import find_audio_player, play_audio
from .client import Drama3Client, SynthesisResult
from .colab import ColabBridge, ColabError
from .config import (
    CliConfig,
    MODEL_PRESETS,
    get_config_path,
    load_config,
    save_config,
)
from .script_utils import (
    SYNTAX_CHEATSHEET,
    format_directed_text,
    parse_dialogue_script,
    parse_speaker_assignment,
)
from .store import LoraStore, TakeStore, VoiceStore

console = Console()
err_console = Console(stderr=True)

app = typer.Typer(
    name="drama3",
    help=(
        "Use Fish Audio Drama 3 locally while offloading GPU inference to "
        "Google Colab GPUs (L4, T4, A100, H100, G4) via `google-colab-cli`."
    ),
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)

voice_app = typer.Typer(help="Manage pre-encoded Drama 3 cloned voices (VQ codes).", no_args_is_help=True)
take_app = typer.Typer(help="Manage saved Drama 3 takes for editing and multi-turn revisions.", no_args_is_help=True)
lora_app = typer.Typer(help="Manage Drama 3 tower LoRA adapters on Colab.", no_args_is_help=True)
config_app = typer.Typer(help="Inspect or update saved local CLI defaults.", no_args_is_help=True)

app.add_typer(voice_app, name="voice")
app.add_typer(take_app, name="take")
app.add_typer(lora_app, name="lora")
app.add_typer(config_app, name="config")


def _progress(line: str) -> None:
    err_console.print(line, style="dim", markup=False)


def _fail(exc: Exception) -> None:
    err_console.print(f"[bold red]Error:[/bold red] {rich_escape(str(exc))}")
    if isinstance(exc, ColabError) and exc.hint:
        err_console.print(f"[yellow]Hint:[/yellow] {rich_escape(exc.hint)}")
    raise typer.Exit(code=1)


def _make_client(
    *,
    auth: Optional[str] = None,
    colab_config: Optional[str] = None,
) -> tuple[CliConfig, Drama3Client]:
    cfg = load_config()
    if auth:
        cfg.colab_auth = auth
    if colab_config:
        cfg.colab_config = colab_config
    return cfg, Drama3Client(cfg)


def _read_text_input(text: Optional[str], text_file: Optional[Path]) -> str:
    if text is not None and text_file is not None:
        raise ValueError("Provide either TEXT or --text-file, not both.")
    if text_file is not None:
        if not text_file.is_file():
            raise FileNotFoundError(f"Text file not found: {text_file}")
        return text_file.read_text(encoding="utf-8").strip()
    if text is not None:
        return text
    if not sys.stdin.isatty():
        piped = sys.stdin.read().strip()
        if piped:
            return piped
    raise ValueError("No text provided. Pass TEXT, --text-file FILE, or pipe stdin.")


def _print_synthesis_result(res: SynthesisResult, *, as_json: bool = False) -> None:
    if as_json:
        payload = {
            "output_path": str(res.output_path.resolve()),
            "audio_seconds": res.audio_seconds,
            "wall_seconds": res.wall_seconds,
            "sample_rate": res.sample_rate,
            "frames": res.frames,
            "rtf": res.rtf,
            "rms": res.rms,
            "reached_limit": res.reached_limit,
            "model": res.model,
            "ttft_ms": res.ttft_ms,
            "saved_take_name": res.saved_take_name,
            "saved_take_path": str(res.saved_take_path) if res.saved_take_path else None,
        }
        console.print_json(json.dumps(payload))
        return

    rtf_str = f" | RTF {res.rtf:.2f}x" if res.rtf is not None else ""
    ttft_str = f" | TTFA {res.ttft_ms:.0f}ms" if res.ttft_ms is not None else ""
    frames_str = f" | {res.frames} frames" if res.frames is not None else ""
    console.print(
        f"[bold green]Saved:[/bold green] {res.output_path} "
        f"([cyan]{res.audio_seconds:.2f}s[/cyan] @ {res.sample_rate} Hz | "
        f"wall {res.wall_seconds:.2f}s{rtf_str}{ttft_str}{frames_str})"
    )
    if res.saved_take_name:
        console.print(
            f"[dim]Take artifact saved as '{res.saved_take_name}' — "
            f"revise with `drama3 revise --from-take {res.saved_take_name} --note \"...\"` "
            f"or edit with `drama3 edit --from-take {res.saved_take_name} \"...\"`[/dim]"
        )
    if res.reached_limit:
        err_console.print(
            "[yellow]Warning:[/yellow] Generation reached the frame limit (`--max-tokens`). "
            "If the ending was clipped, raise `--max-tokens` or lower `--chunk-size`."
        )


def _maybe_play(path: Path, should_play: bool) -> None:
    if not should_play:
        return
    if not play_audio(path):
        err_console.print(
            "[yellow]Warning:[/yellow] No local audio player found (`ffplay`, `paplay`, `aplay`, or `afplay`)."
        )


# ---------------------------------------------------------------------------
# Lifecycle & Operations Commands
# ---------------------------------------------------------------------------


@app.command()
def version() -> None:
    """Print the CLI version."""
    console.print(f"drama3-colab {__version__}")


@app.command()
def models() -> None:
    """List available Fish Audio Drama 3 GGUF presets and GPU offload defaults."""
    cfg = load_config()
    table = Table(title="Fish Audio Drama 3 GGUF Presets (Default GPU: L4 — 24 GB VRAM / 53 GB RAM)")
    table.add_column("Quant", style="bold cyan")
    table.add_column("Size", justify="right")
    table.add_column("L4 CPU Layers", justify="right")
    table.add_column("Hugging Face Repo / File")
    table.add_column("Notes")
    for preset in MODEL_PRESETS.values():
        marker = " *" if preset.key == cfg.quant else ""
        table.add_row(
            f"{preset.key}{marker}",
            f"{preset.size_gib:.2f} GiB",
            str(preset.l4_cpu_expert_layers),
            f"{preset.repo_id}\n[dim]{preset.filename}[/dim]",
            preset.description,
        )
    console.print(table)
    console.print("[dim]* current default preset (change with `drama3 config set --quant ...`)[/dim]")


@app.command()
def syntax() -> None:
    """Show the Fish Audio Drama 3 prompting, direction, and speaker syntax guide."""
    console.print(Panel(rich_escape(SYNTAX_CHEATSHEET), title="Drama 3 Prompting Guide", border_style="cyan"))


@app.command()
def doctor(
    auth: Annotated[Optional[str], typer.Option("--auth", help="Override colab auth strategy (oauth2|adc).")] = None,
) -> None:
    """Check local dependencies (`colab`, auth, `ffmpeg`, audio playback, SSH keys)."""
    cfg, _ = _make_client(auth=auth)
    bridge = ColabBridge(cfg)

    table = Table(title="Drama 3 Colab Environment Check")
    table.add_column("Check", style="bold")
    table.add_column("Status")
    table.add_column("Details")

    colab_path = shutil.which(bridge.executable)
    table.add_row(
        "google-colab-cli",
        "[green]OK[/green]" if colab_path else "[red]MISSING[/red]",
        colab_path or "Install via `uv tool install google-colab-cli`",
    )

    if colab_path:
        try:
            sessions = bridge.list_sessions()
            table.add_row(
                "Colab Auth",
                "[green]OK[/green]",
                f"Authenticated ({len(sessions)} active session(s))",
            )
            try:
                usage_txt = " | ".join(line.strip() for line in bridge.usage().splitlines() if line.strip())
                table.add_row("Colab Balance", "[green]OK[/green]", usage_txt or "Available")
            except ColabError as exc:
                table.add_row("Colab Balance", "[yellow]WARN[/yellow]", str(exc))
        except ColabError as exc:
            table.add_row("Colab Auth", "[red]FAIL[/red]", str(exc))

    ffmpeg_path = shutil.which("ffmpeg")
    table.add_row(
        "ffmpeg",
        "[green]OK[/green]" if ffmpeg_path else "[yellow]OPTIONAL[/yellow]",
        ffmpeg_path or "Install ffmpeg to auto-convert mp3/m4a/flac voice references",
    )

    player = find_audio_player()
    table.add_row(
        "Audio Player",
        "[green]OK[/green]" if player else "[yellow]OPTIONAL[/yellow]",
        " ".join(player) if player else "Install ffplay/paplay/aplay for `--play`",
    )

    ssh_dir = Path.home() / ".ssh"
    has_ssh_key = (ssh_dir / "id_ed25519.pub").is_file() or (ssh_dir / "id_ecdsa.pub").is_file()
    table.add_row(
        "SSH Key (proxy)",
        "[green]OK[/green]" if has_ssh_key else "[yellow]OPTIONAL[/yellow]",
        "Found ed25519/ecdsa key" if has_ssh_key else "Only needed for `drama3 proxy` (`ssh-keygen -t ed25519`)",
    )

    console.print(table)


@app.command()
def up(
    session: Annotated[Optional[str], typer.Option("-s", "--session", help="Colab session name.")] = None,
    gpu: Annotated[Optional[str], typer.Option("--gpu", help="Colab GPU type: L4 (default), T4, A100, H100, G4.")] = None,
    quant: Annotated[Optional[str], typer.Option("--quant", help="GGUF preset: q4, q4-f32, q4-bf16, q3, q2, q4-4bit, small.")] = None,
    cpu_expert_layers: Annotated[Optional[int], typer.Option("--cpu-expert-layers", min=0, max=40, help="Override MoE layers evaluated on CPU RAM.")] = None,
    context_length: Annotated[Optional[int], typer.Option("--context-length", min=512, max=8192, help="KV cache context length (prompt + reference + frames).")] = None,
    perf_mode: Annotated[Optional[str], typer.Option("--perf-mode", help="AR decode preset: cuda_perf or off.")] = None,
    cache_dir: Annotated[Optional[str], typer.Option("--cache-dir", help="Remote cache dir (e.g. /content/drive/MyDrive/drama3-colab) for faster restarts.")] = None,
    warmup: Annotated[bool, typer.Option("--warmup/--no-warmup", help="Load Drama 3 weights into GPU VRAM immediately during startup.")] = False,
    force_reinstall: Annotated[bool, typer.Option("--force-reinstall", help="Re-download audio.cpp binary even if already installed.")] = False,
    skip_setup: Annotated[bool, typer.Option("--skip-setup", help="Only provision the Colab VM without bootstrapping Drama 3.")] = False,
    high_mem: Annotated[bool, typer.Option("--high-mem", help="Request Colab high-RAM machine shape (ignored for L4).")] = False,
    auth: Annotated[Optional[str], typer.Option("--auth", help="Override colab auth strategy (oauth2|adc).")] = None,
) -> None:
    """Provision a Colab GPU runtime, install Drama 3, and start the warm GPU server."""
    try:
        cfg, client = _make_client(auth=auth)
        data = client.up(
            session_name=session,
            gpu=gpu,
            quant=quant,
            cpu_expert_layers=cpu_expert_layers,
            context_length=context_length,
            perf_mode=perf_mode,
            cache_dir=cache_dir,
            warmup=warmup,
            force_reinstall=force_reinstall,
            skip_setup=skip_setup,
            high_mem=high_mem,
            on_line=_progress,
        )
        if skip_setup:
            console.print(f"[bold green]Session ready:[/bold green] {data['session']}")
            return

        hw = data.get("hardware") or {}
        panel_lines = [
            f"[bold]Session:[/bold]      {data.get('session')}",
            f"[bold]GPU:[/bold]          {hw.get('gpu_name', 'unknown')} ({hw.get('vram_total_mib', '?')} MiB VRAM, sm_{hw.get('cuda_arch', '?')})",
            f"[bold]System RAM:[/bold]   {hw.get('ram_avail_gib', '?')} / {hw.get('ram_total_gib', '?')} GiB free",
            f"[bold]Model:[/bold]        {data.get('quant')} ({data.get('filename')})",
            f"[bold]MoE Offload:[/bold]  {data.get('cpu_expert_layers')} CPU layers | context={data.get('context_length')} | perf={data.get('perf_mode')}",
            f"[bold]Server:[/bold]       127.0.0.1:{data.get('port')} (pid={data.get('pid')}) — {data.get('version')}",
        ]
        if data.get("warmup"):
            w = data["warmup"]
            panel_lines.append(
                f"[bold]Warmup:[/bold]       Loaded into VRAM in {w.get('warmup_seconds')}s ({w.get('warmup_frames')} frames)"
            )
        panel_lines.append(
            f"\n[dim]Remember to run `drama3 down -s {data.get('session')}` when finished to stop compute billing.[/dim]"
        )
        gpu_title = hw.get("gpu_name") or (gpu or cfg.gpu)
        console.print(Panel("\n".join(panel_lines), title=f"Fish Audio Drama 3 Ready ({gpu_title})", border_style="green"))
    except Exception as exc:
        _fail(exc)


@app.command()
def down(
    session: Annotated[Optional[str], typer.Option("-s", "--session", help="Colab session name to stop.")] = None,
    all_sessions: Annotated[bool, typer.Option("--all", help="Stop all active Colab sessions.")] = False,
    auth: Annotated[Optional[str], typer.Option("--auth", help="Override colab auth strategy (oauth2|adc).")] = None,
) -> None:
    """Stop the Colab GPU runtime so idle GPUs stop consuming compute units."""
    try:
        _, client = _make_client(auth=auth)
        out = client.down(session_name=session, stop_all=all_sessions)
        console.print(f"[bold green]Stopped:[/bold green] {rich_escape(out) if out else 'Session terminated.'}")
    except Exception as exc:
        _fail(exc)


@app.command()
def status(
    session: Annotated[Optional[str], typer.Option("-s", "--session", help="Colab session name.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print status as JSON.")] = False,
    auth: Annotated[Optional[str], typer.Option("--auth", help="Override colab auth strategy (oauth2|adc).")] = None,
) -> None:
    """Show Colab session status, compute balance, GPU VRAM usage, and Drama 3 server health."""
    try:
        _, client = _make_client(auth=auth)
        info = client.status(session_name=session)
        if as_json:
            console.print_json(json.dumps(info))
            return

        active = info.get("active_session")
        if not active:
            console.print(
                f"[yellow]Session '{info['session_name']}' is not running.[/yellow] "
                f"Run `drama3 up -s {info['session_name']}` to start a GPU runtime."
            )
            if info.get("all_sessions"):
                console.print(f"[dim]Other active sessions: {', '.join(s['name'] for s in info['all_sessions'])}[/dim]")
            if info.get("usage"):
                console.print(f"\n[dim]{info['usage']}[/dim]")
            return

        remote = info.get("remote") or {}
        gpu = remote.get("gpu") or {}
        ram = remote.get("ram") or {}
        disk = remote.get("disk") or {}
        health = remote.get("health") or {}
        st = remote.get("state") or {}

        lines = [
            f"[bold]Session:[/bold]     {active['name']} ({active['endpoint']} | {active['hardware']} | {active['variant']})",
            f"[bold]GPU:[/bold]         {gpu.get('name', '?')} — VRAM {gpu.get('vram_used_mib', '?')}/{gpu.get('vram_total_mib', '?')} MiB "
            f"| Util {gpu.get('gpu_util_pct', '?')}% | {gpu.get('temp_c', '?')}°C",
            f"[bold]Host RAM:[/bold]    {ram.get('avail_gib', '?')} / {ram.get('total_gib', '?')} GiB free | Disk free: {disk.get('free_gib', '?')} GiB",
            f"[bold]Server:[/bold]      {'[green]RUNNING[/green]' if remote.get('server_alive') else '[red]STOPPED[/red]'} "
            f"(pid={remote.get('server_pid')}, status={health.get('status', 'down')})",
        ]
        if st:
            lines.append(
                f"[bold]Model:[/bold]       {st.get('quant')} ({st.get('filename')}) | "
                f"cpu_layers={st.get('cpu_expert_layers')} | ctx={st.get('context_length')} | perf={st.get('perf_mode')}"
            )
        if remote.get("loras"):
            lines.append(f"[bold]LoRAs:[/bold]       {len(remote['loras'])} installed")
        if info.get("usage"):
            lines.append(f"\n[dim]{info['usage']}[/dim]")

        hw_title = active.get("hardware") or "GPU"
        console.print(Panel("\n".join(lines), title=f"Drama 3 Colab {hw_title} Status", border_style="cyan"))
    except Exception as exc:
        _fail(exc)


@app.command()
def logs(
    session: Annotated[Optional[str], typer.Option("-s", "--session", help="Colab session name.")] = None,
    lines: Annotated[int, typer.Option("-n", "--lines", min=1, max=5000, help="Number of trailing log lines.")] = 60,
    build: Annotated[bool, typer.Option("--build", help="Show setup/build log instead of server log.")] = False,
    auth: Annotated[Optional[str], typer.Option("--auth", help="Override colab auth strategy (oauth2|adc).")] = None,
) -> None:
    """View remote Drama 3 server or bootstrap logs from Colab."""
    try:
        _, client = _make_client(auth=auth)
        text = client.logs(session_name=session, kind="build" if build else "server", lines=lines)
        if not text:
            console.print("[dim](log is empty)[/dim]")
        else:
            console.print(text, markup=False, end="")
    except Exception as exc:
        _fail(exc)


@app.command()
def proxy(
    session: Annotated[Optional[str], typer.Option("-s", "--session", help="Colab session name.")] = None,
    port: Annotated[int, typer.Option("-p", "--port", help="Local port to bind on 127.0.0.1.")] = 8035,
    identity: Annotated[Optional[str], typer.Option("-i", "--identity", help="SSH key path (ed25519 or ecdsa).")] = None,
    auth: Annotated[Optional[str], typer.Option("--auth", help="Override colab auth strategy (oauth2|adc).")] = None,
) -> None:
    """Forward the Colab Drama 3 HTTP API & WebUI to http://127.0.0.1:<port> over SSH."""
    try:
        cfg, client = _make_client(auth=auth)
        name = client.ensure_session_active(session)
        console.print(
            Panel(
                f"Forwarding Colab session [bold]{name}[/bold] (127.0.0.1:{cfg.server_port}) "
                f"-> [bold cyan]http://127.0.0.1:{port}[/bold cyan]\n\n"
                f"  • OpenAI-compatible TTS: [cyan]POST http://127.0.0.1:{port}/v1/audio/speech[/cyan]\n"
                f"  • Task API:              [cyan]POST http://127.0.0.1:{port}/v1/tasks/run[/cyan]\n"
                f"  • audio.cpp WebUI:       [cyan]http://127.0.0.1:{port}/[/cyan]\n\n"
                "[dim]Press Ctrl+C to close the tunnel.[/dim]",
                title="Drama 3 Local Tunnel",
                border_style="cyan",
            )
        )
        rc = client.bridge.open_ssh_tunnel(
            name, local_port=port, remote_port=cfg.server_port, identity=identity
        )
        if rc != 0:
            raise typer.Exit(code=rc)
    except Exception as exc:
        _fail(exc)


# ---------------------------------------------------------------------------
# Fish Audio Drama 3 Synthesis, Cloning, Dialogue, Editing & Revisions
# ---------------------------------------------------------------------------


@app.command()
def speak(
    text: Annotated[Optional[str], typer.Argument(help="Text to synthesize (supports [cues], <tags>, <|speaker:N|>, phonemes). Or pipe stdin.")] = None,
    output: Annotated[Path, typer.Option("-o", "--out", help="Output audio path (e.g. .mp3, .wav, .m4a; encoded with -ac 1 -b:a 128k).")] = Path("drama3_out.wav"),
    bitrate: Annotated[Optional[str], typer.Option("--bitrate", help="Output audio bitrate passed to ffmpeg `-b:a` (default: 128k).")] = None,
    text_file: Annotated[Optional[Path], typer.Option("-f", "--text-file", help="Read input text from a UTF-8 file.")] = None,
    direction: Annotated[Optional[str], typer.Option("-d", "--direction", help="Director's note (formats `Direction: ...\\nLine: ...`).")] = None,
    style: Annotated[Optional[str], typer.Option("--style", help="Opening inline style cue (prepends `[style]`).")] = None,
    language: Annotated[Optional[str], typer.Option("--lang", "--language", help="Language hint code (appends `[language: xx]`).")] = None,
    voice: Annotated[Optional[str], typer.Option("-v", "--voice", help="Saved voice name from `drama3 voice list`.")] = None,
    ref: Annotated[Optional[Path], typer.Option("--ref", help="Reference audio clip for voice cloning (wav/mp3/m4a/flac/ogg).")] = None,
    ref_text: Annotated[Optional[str], typer.Option("--ref-text", help="Exact transcript of --ref audio.")] = None,
    auto_transcribe: Annotated[bool, typer.Option("--auto-transcribe", help="Auto-transcribe --ref on Colab CPU if --ref-text is omitted.")] = False,
    seed: Annotated[Optional[int], typer.Option("--seed", min=0, help="Reproducible sampling seed.")] = None,
    temperature: Annotated[Optional[float], typer.Option("--temperature", min=0.0, max=2.0, help="Sampling temperature (default 1.0).")] = None,
    top_p: Annotated[Optional[float], typer.Option("--top-p", min=0.0, max=1.0, help="Nucleus top-p (default 0.9).")] = None,
    top_k: Annotated[Optional[int], typer.Option("--top-k", min=1, help="Top-k candidates (default 4097 = uncapped).")] = None,
    max_tokens: Annotated[Optional[int], typer.Option("--max-tokens", min=1, help="Max acoustic frames per chunk (~21.5 frames/sec).")] = None,
    duration: Annotated[Optional[float], typer.Option("--duration", min=0.1, help="Exact target output duration in seconds (pitch-preserving WSOLA/pad, offline only).")] = None,
    postprocess: Annotated[bool, typer.Option("--postprocess", help="Trim leading/trailing silence and apply 10 ms edge fades.")] = False,
    chunk_size: Annotated[Optional[int], typer.Option("--chunk-size", min=1, help="Max characters per long-form chunk (default 128).")] = None,
    chunk_mode: Annotated[Optional[str], typer.Option("--chunk-mode", help="Chunk mode: tag_aware, word_budget, japanese, endline.")] = None,
    skip_empty_chunks: Annotated[bool, typer.Option("--skip-empty-chunks", help="Skip chunks that emit EOS before audio.")] = False,
    stream: Annotated[bool, typer.Option("--stream", help="Use streaming generation mode (reports TTFA).")] = False,
    lora: Annotated[Optional[str], typer.Option("--lora", help="Tower LoRA alias or SHA-256 ID (switches to streaming mode).")] = None,
    save_take: Annotated[Optional[str], typer.Option("--save-take", help="Save acoustic token artifact locally under this name for `edit`/`revise`/`continue`.")] = None,
    play: Annotated[bool, typer.Option("--play", help="Play the generated WAV locally after download.")] = False,
    auto_up: Annotated[bool, typer.Option("--auto-up", help="Automatically run `drama3 up` if the Colab session is not running.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print generation metrics as JSON.")] = False,
    session: Annotated[Optional[str], typer.Option("-s", "--session", help="Colab session name.")] = None,
    auth: Annotated[Optional[str], typer.Option("--auth", help="Override colab auth strategy (oauth2|adc).")] = None,
) -> None:
    """Synthesize expressive, directable speech with Fish Audio Drama 3 on Colab GPU."""
    try:
        raw_text = _read_text_input(text, text_file)
        formatted = format_directed_text(raw_text, direction=direction, style=style, language=language)
        _, client = _make_client(auth=auth)
        res = client.synthesize(
            formatted,
            output,
            session_name=session,
            voice=voice,
            ref_audio=ref,
            ref_text=ref_text,
            auto_transcribe=auto_transcribe,
            save_take=save_take,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            duration_sec=duration,
            postprocess=postprocess,
            chunk_size=chunk_size,
            chunk_mode=chunk_mode,
            skip_empty_chunks=skip_empty_chunks,
            stream=stream,
            lora=lora,
            output_bitrate=bitrate,
            auto_up=auto_up,
            on_line=None if as_json else _progress,
        )
        _print_synthesis_result(res, as_json=as_json)
        _maybe_play(res.output_path, play)
    except Exception as exc:
        _fail(exc)


@app.command()
def clone(
    text: Annotated[Optional[str], typer.Argument(help="Text to speak in the cloned voice. Or pass --text-file / pipe stdin.")] = None,
    ref: Annotated[Path, typer.Option("--ref", help="Reference audio clip (10-30s clean speech recommended).")] = ...,
    ref_text: Annotated[Optional[str], typer.Option("--ref-text", help="Exact transcript of --ref audio.")] = None,
    auto_transcribe: Annotated[bool, typer.Option("--auto-transcribe", help="Auto-transcribe --ref on Colab CPU if --ref-text is omitted.")] = False,
    save_voice: Annotated[Optional[str], typer.Option("--save-voice", help="Also save the encoded voice under this name for fast reuse.")] = None,
    output: Annotated[Path, typer.Option("-o", "--out", help="Output audio path (e.g. .mp3, .wav, .m4a; encoded with -ac 1 -b:a 128k).")] = Path("drama3_clone.wav"),
    bitrate: Annotated[Optional[str], typer.Option("--bitrate", help="Output audio bitrate passed to ffmpeg `-b:a` (default: 128k).")] = None,
    text_file: Annotated[Optional[Path], typer.Option("-f", "--text-file", help="Read target text from file.")] = None,
    direction: Annotated[Optional[str], typer.Option("-d", "--direction", help="Director's note for the performance.")] = None,
    style: Annotated[Optional[str], typer.Option("--style", help="Opening inline style cue (e.g. 'warm and relaxed').")] = None,
    language: Annotated[Optional[str], typer.Option("--lang", "--language", help="Language hint code.")] = None,
    seed: Annotated[Optional[int], typer.Option("--seed", min=0)] = None,
    temperature: Annotated[Optional[float], typer.Option("--temperature", min=0.0, max=2.0)] = None,
    top_p: Annotated[Optional[float], typer.Option("--top-p", min=0.0, max=1.0)] = None,
    top_k: Annotated[Optional[int], typer.Option("--top-k", min=1)] = None,
    max_tokens: Annotated[Optional[int], typer.Option("--max-tokens", min=1)] = None,
    duration: Annotated[Optional[float], typer.Option("--duration", min=0.1)] = None,
    postprocess: Annotated[bool, typer.Option("--postprocess")] = False,
    save_take: Annotated[Optional[str], typer.Option("--save-take")] = None,
    play: Annotated[bool, typer.Option("--play")] = False,
    auto_up: Annotated[bool, typer.Option("--auto-up")] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
    session: Annotated[Optional[str], typer.Option("-s", "--session")] = None,
    auth: Annotated[Optional[str], typer.Option("--auth")] = None,
) -> None:
    """Clone a voice from a reference audio clip and synthesize speech."""
    try:
        raw_text = _read_text_input(text, text_file)
        formatted = format_directed_text(raw_text, direction=direction, style=style, language=language)
        _, client = _make_client(auth=auth)

        voice_arg: Optional[str] = None
        ref_arg: Optional[Path] = ref
        ref_text_arg: Optional[str] = ref_text

        if save_voice:
            client.ensure_session_active(session, auto_up=auto_up, on_line=None if as_json else _progress)
            saved_path, meta = client.encode_voice(
                save_voice,
                ref,
                ref_text=ref_text,
                auto_transcribe=auto_transcribe,
                session_name=session,
                on_line=None if as_json else _progress,
            )
            if not as_json:
                console.print(
                    f"[green]Saved reusable voice '{save_voice}'[/green] "
                    f"({meta['frames']} frames / ~{meta['approx_seconds']}s -> {saved_path})"
                )
            voice_arg = save_voice
            ref_arg = None
            ref_text_arg = None

        res = client.synthesize(
            formatted,
            output,
            session_name=session,
            voice=voice_arg,
            ref_audio=ref_arg,
            ref_text=ref_text_arg,
            auto_transcribe=auto_transcribe,
            save_take=save_take,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            duration_sec=duration,
            postprocess=postprocess,
            output_bitrate=bitrate,
            auto_up=auto_up,
            on_line=None if as_json else _progress,
        )
        _print_synthesis_result(res, as_json=as_json)
        _maybe_play(res.output_path, play)
    except Exception as exc:
        _fail(exc)


@app.command()
def dialogue(
    text: Annotated[Optional[str], typer.Argument(help="Inline multi-speaker script using <|speaker:0|>, <|speaker:1|>, ...")] = None,
    script: Annotated[Optional[Path], typer.Option("--script", "-f", help="Path to a .txt Drama 3 script or structured .json dialogue file.")] = None,
    speaker: Annotated[Optional[list[str]], typer.Option("--speaker", help="Map speaker to voice: `0=alice`, `narrator=alice`, or `1=bob.wav::Transcript`. Repeatable.")] = None,
    output: Annotated[Path, typer.Option("-o", "--out", help="Output audio path (e.g. .mp3, .wav, .m4a; encoded with -ac 1 -b:a 128k).")] = Path("drama3_dialogue.wav"),
    bitrate: Annotated[Optional[str], typer.Option("--bitrate", help="Output audio bitrate passed to ffmpeg `-b:a` (default: 128k).")] = None,
    auto_transcribe: Annotated[bool, typer.Option("--auto-transcribe", help="Auto-transcribe inline speaker WAVs if transcript is omitted.")] = False,
    seed: Annotated[Optional[int], typer.Option("--seed", min=0)] = None,
    temperature: Annotated[Optional[float], typer.Option("--temperature", min=0.0, max=2.0)] = None,
    top_p: Annotated[Optional[float], typer.Option("--top-p", min=0.0, max=1.0)] = None,
    top_k: Annotated[Optional[int], typer.Option("--top-k", min=1)] = None,
    max_tokens: Annotated[Optional[int], typer.Option("--max-tokens", min=1)] = None,
    chunk_size: Annotated[Optional[int], typer.Option("--chunk-size", min=1)] = None,
    chunk_mode: Annotated[Optional[str], typer.Option("--chunk-mode")] = None,
    skip_empty_chunks: Annotated[bool, typer.Option("--skip-empty-chunks")] = False,
    postprocess: Annotated[bool, typer.Option("--postprocess")] = False,
    save_take: Annotated[Optional[str], typer.Option("--save-take")] = None,
    play: Annotated[bool, typer.Option("--play")] = False,
    auto_up: Annotated[bool, typer.Option("--auto-up")] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
    session: Annotated[Optional[str], typer.Option("-s", "--session")] = None,
    auth: Annotated[Optional[str], typer.Option("--auth")] = None,
) -> None:
    """Render a multi-speaker Drama 3 scene (up to 16 distinct voices) in one pass."""
    try:
        inline_text = text
        if inline_text is None and script is None and not sys.stdin.isatty():
            inline_text = sys.stdin.read().strip() or None

        formatted_script, name_to_idx = parse_dialogue_script(
            script_file=script, inline_text=inline_text
        )
        speaker_refs = [parse_speaker_assignment(spec, name_to_idx) for spec in (speaker or [])]

        _, client = _make_client(auth=auth)
        res = client.synthesize(
            formatted_script,
            output,
            session_name=session,
            speaker_refs=speaker_refs or None,
            save_take=save_take,
            auto_transcribe=auto_transcribe,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            chunk_size=chunk_size,
            chunk_mode=chunk_mode,
            skip_empty_chunks=skip_empty_chunks,
            postprocess=postprocess,
            output_bitrate=bitrate,
            auto_up=auto_up,
            on_line=None if as_json else _progress,
        )
        _print_synthesis_result(res, as_json=as_json)
        _maybe_play(res.output_path, play)
    except Exception as exc:
        _fail(exc)


@app.command()
def edit(
    new_text: Annotated[str, typer.Argument(help="Updated transcript text for the edited take.")],
    from_take: Annotated[Optional[list[str]], typer.Option("--from-take", help="Prior saved take name(s) in chronological order (from `--save-take`).")] = None,
    prev_audio: Annotated[Optional[Path], typer.Option("--prev-audio", help="Alternative to --from-take: prior take WAV file.")] = None,
    prev_text: Annotated[Optional[str], typer.Option("--prev-text", help="Exact transcript of --prev-audio.")] = None,
    voice: Annotated[Optional[str], typer.Option("-v", "--voice", help="Optional saved voice reference to anchor speaker timbre.")] = None,
    direction: Annotated[Optional[str], typer.Option("-d", "--direction", help="Optional director's note for the edit.")] = None,
    output: Annotated[Path, typer.Option("-o", "--out", help="Output audio path (e.g. .mp3, .wav, .m4a; encoded with -ac 1 -b:a 128k).")] = Path("drama3_edit.wav"),
    bitrate: Annotated[Optional[str], typer.Option("--bitrate", help="Output audio bitrate passed to ffmpeg `-b:a` (default: 128k).")] = None,
    save_take: Annotated[Optional[str], typer.Option("--save-take", help="Save the edited take artifact for chained revisions.")] = None,
    seed: Annotated[Optional[int], typer.Option("--seed", min=0)] = None,
    temperature: Annotated[Optional[float], typer.Option("--temperature", min=0.0, max=2.0)] = None,
    top_p: Annotated[Optional[float], typer.Option("--top-p", min=0.0, max=1.0)] = None,
    top_k: Annotated[Optional[int], typer.Option("--top-k", min=1)] = None,
    max_tokens: Annotated[Optional[int], typer.Option("--max-tokens", min=1)] = None,
    duration: Annotated[Optional[float], typer.Option("--duration", min=0.1)] = None,
    postprocess: Annotated[bool, typer.Option("--postprocess")] = False,
    play: Annotated[bool, typer.Option("--play")] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
    session: Annotated[Optional[str], typer.Option("-s", "--session")] = None,
    auth: Annotated[Optional[str], typer.Option("--auth")] = None,
) -> None:
    """Edit a previous Drama 3 take (replace words/phrases while keeping exact voice & acoustic continuity)."""
    try:
        if not from_take and prev_audio is None:
            raise ValueError("Specify `--from-take NAME` or `--prev-audio FILE --prev-text '...'`.")
        formatted = format_directed_text(new_text, direction=direction)
        _, client = _make_client(auth=auth)
        res = client.synthesize(
            formatted,
            output,
            session_name=session,
            voice=voice,
            previous_takes=from_take,
            previous_audio=(prev_audio, prev_text or "") if prev_audio is not None else None,
            save_take=save_take,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            duration_sec=duration,
            postprocess=postprocess,
            output_bitrate=bitrate,
            on_line=None if as_json else _progress,
        )
        _print_synthesis_result(res, as_json=as_json)
        _maybe_play(res.output_path, play)
    except Exception as exc:
        _fail(exc)


@app.command()
def revise(
    note: Annotated[str, typer.Option("--note", "-n", help="Director's revision note (e.g. 'softer, warmer, and slightly slower').")] = ...,
    from_take: Annotated[str, typer.Option("--from-take", help="Saved take name to revise.")] = ...,
    text: Annotated[Optional[str], typer.Argument(help="Optional updated text; defaults to the original take's text.")] = None,
    voice: Annotated[Optional[str], typer.Option("-v", "--voice", help="Optional saved voice reference.")] = None,
    output: Annotated[Path, typer.Option("-o", "--out", help="Output audio path (e.g. .mp3, .wav, .m4a; encoded with -ac 1 -b:a 128k).")] = Path("drama3_revised.wav"),
    bitrate: Annotated[Optional[str], typer.Option("--bitrate", help="Output audio bitrate passed to ffmpeg `-b:a` (default: 128k).")] = None,
    save_take: Annotated[Optional[str], typer.Option("--save-take", help="Save the revised take artifact for further turns.")] = None,
    seed: Annotated[Optional[int], typer.Option("--seed", min=0)] = None,
    temperature: Annotated[Optional[float], typer.Option("--temperature", min=0.0, max=2.0)] = None,
    top_p: Annotated[Optional[float], typer.Option("--top-p", min=0.0, max=1.0)] = None,
    top_k: Annotated[Optional[int], typer.Option("--top-k", min=1)] = None,
    max_tokens: Annotated[Optional[int], typer.Option("--max-tokens", min=1)] = None,
    postprocess: Annotated[bool, typer.Option("--postprocess")] = False,
    play: Annotated[bool, typer.Option("--play")] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
    session: Annotated[Optional[str], typer.Option("-s", "--session")] = None,
    auth: Annotated[Optional[str], typer.Option("--auth")] = None,
) -> None:
    """Apply a multi-turn director's revision note to a previous take."""
    try:
        _, client = _make_client(auth=auth)
        prior = client.takes.load(from_take)
        target_text = text if text is not None else prior["text"]
        directed = format_directed_text(target_text, direction=note)
        res = client.synthesize(
            directed,
            output,
            session_name=session,
            voice=voice,
            previous_takes=[from_take],
            save_take=save_take,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            postprocess=postprocess,
            output_bitrate=bitrate,
            on_line=None if as_json else _progress,
        )
        _print_synthesis_result(res, as_json=as_json)
        _maybe_play(res.output_path, play)
    except Exception as exc:
        _fail(exc)


@app.command(name="continue")
def continue_take(
    text: Annotated[str, typer.Argument(help="Continuation text to speak seamlessly after prior take(s).")],
    from_take: Annotated[list[str], typer.Option("--from-take", help="Ordered prior take name(s) for acoustic continuity.")] = ...,
    voice: Annotated[Optional[str], typer.Option("-v", "--voice", help="Optional saved voice reference.")] = None,
    direction: Annotated[Optional[str], typer.Option("-d", "--direction")] = None,
    style: Annotated[Optional[str], typer.Option("--style")] = None,
    output: Annotated[Path, typer.Option("-o", "--out")] = Path("drama3_continue.wav"),
    bitrate: Annotated[Optional[str], typer.Option("--bitrate", help="Output audio bitrate passed to ffmpeg `-b:a` (default: 128k).")] = None,
    save_take: Annotated[Optional[str], typer.Option("--save-take")] = None,
    seed: Annotated[Optional[int], typer.Option("--seed", min=0)] = None,
    temperature: Annotated[Optional[float], typer.Option("--temperature", min=0.0, max=2.0)] = None,
    top_p: Annotated[Optional[float], typer.Option("--top-p", min=0.0, max=1.0)] = None,
    top_k: Annotated[Optional[int], typer.Option("--top-k", min=1)] = None,
    max_tokens: Annotated[Optional[int], typer.Option("--max-tokens", min=1)] = None,
    postprocess: Annotated[bool, typer.Option("--postprocess")] = False,
    play: Annotated[bool, typer.Option("--play")] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
    session: Annotated[Optional[str], typer.Option("-s", "--session")] = None,
    auth: Annotated[Optional[str], typer.Option("--auth")] = None,
) -> None:
    """Continue speaking seamlessly from one or more saved Drama 3 takes."""
    try:
        formatted = format_directed_text(text, direction=direction, style=style)
        _, client = _make_client(auth=auth)
        res = client.synthesize(
            formatted,
            output,
            session_name=session,
            voice=voice,
            previous_takes=from_take,
            save_take=save_take,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            postprocess=postprocess,
            output_bitrate=bitrate,
            on_line=None if as_json else _progress,
        )
        _print_synthesis_result(res, as_json=as_json)
        _maybe_play(res.output_path, play)
    except Exception as exc:
        _fail(exc)


@app.command()
def batch(
    manifest: Annotated[Path, typer.Argument(help="JSON array or JSONL file of synthesis jobs (`{id, text, voice?, direction?, seed?, duration_sec?, out?}`).")],
    out_dir: Annotated[Path, typer.Option("-o", "--out-dir", help="Directory to write generated WAVs and manifest_results.json.")] = Path("drama3_batch_out"),
    voice: Annotated[Optional[str], typer.Option("-v", "--voice", help="Default saved voice for entries that omit `voice`.")] = None,
    session: Annotated[Optional[str], typer.Option("-s", "--session")] = None,
    auth: Annotated[Optional[str], typer.Option("--auth")] = None,
) -> None:
    """Render a batch of lines/scenes against the warm Colab GPU server."""
    try:
        if not manifest.is_file():
            raise FileNotFoundError(f"Batch manifest not found: {manifest}")
        raw = manifest.read_text(encoding="utf-8").strip()
        if manifest.suffix.lower() == ".jsonl":
            entries = [json.loads(line) for line in raw.splitlines() if line.strip()]
        else:
            parsed = json.loads(raw)
            if not isinstance(parsed, list):
                raise ValueError("JSON batch manifest must be a list of job objects.")
            entries = parsed

        out_dir.mkdir(parents=True, exist_ok=True)
        _, client = _make_client(auth=auth)
        client.ensure_session_active(session)

        results: list[dict] = []
        for idx, item in enumerate(entries, start=1):
            item_id = str(item.get("id") or f"line_{idx:03d}")
            item_text = format_directed_text(
                str(item["text"]),
                direction=item.get("direction"),
                style=item.get("style"),
                language=item.get("language"),
            )
            out_file = Path(item["out"]) if item.get("out") else (out_dir / f"{item_id}.wav")
            console.print(f"[cyan][{idx}/{len(entries)}][/cyan] Rendering '{item_id}' -> {out_file.name}")
            res = client.synthesize(
                item_text,
                out_file,
                session_name=session,
                voice=item.get("voice") or voice,
                save_take=item.get("save_take"),
                previous_takes=item.get("previous_takes"),
                seed=item.get("seed"),
                temperature=item.get("temperature"),
                top_p=item.get("top_p"),
                top_k=item.get("top_k"),
                max_tokens=item.get("max_tokens"),
                duration_sec=item.get("duration_sec"),
                postprocess=bool(item.get("postprocess", False)),
                output_bitrate=item.get("bitrate"),
                on_line=_progress,
            )
            results.append(
                {
                    "id": item_id,
                    "output_path": str(res.output_path.resolve()),
                    "audio_seconds": res.audio_seconds,
                    "wall_seconds": res.wall_seconds,
                    "rtf": res.rtf,
                    "reached_limit": res.reached_limit,
                    "saved_take": res.saved_take_name,
                }
            )

        summary_path = out_dir / "manifest_results.json"
        summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        total_audio = sum(r["audio_seconds"] for r in results)
        total_wall = sum(r["wall_seconds"] for r in results)
        console.print(
            f"[bold green]Batch complete:[/bold green] {len(results)} files "
            f"({total_audio:.2f}s audio in {total_wall:.2f}s wall) -> {summary_path}"
        )
    except Exception as exc:
        _fail(exc)


# ---------------------------------------------------------------------------
# Voice Library Commands
# ---------------------------------------------------------------------------


@voice_app.command("encode")
def voice_encode(
    name: Annotated[str, typer.Argument(help="Friendly voice name (e.g. 'narrator', 'alice').")],
    ref: Annotated[Path, typer.Option("--ref", help="Reference audio clip (10-30s clean speech).")] = ...,
    ref_text: Annotated[Optional[str], typer.Option("--ref-text", help="Exact transcript of --ref audio.")] = None,
    auto_transcribe: Annotated[bool, typer.Option("--auto-transcribe", help="Auto-transcribe --ref on Colab CPU if --ref-text is omitted.")] = False,
    session: Annotated[Optional[str], typer.Option("-s", "--session")] = None,
    auth: Annotated[Optional[str], typer.Option("--auth")] = None,
) -> None:
    """Pre-encode a reference clip into reusable Drama 3 VQ acoustic tokens (a few KB locally)."""
    try:
        _, client = _make_client(auth=auth)
        saved_path, meta = client.encode_voice(
            name,
            ref,
            ref_text=ref_text,
            auto_transcribe=auto_transcribe,
            session_name=session,
            on_line=_progress,
        )
        console.print(
            f"[bold green]Voice '{meta['name']}' saved:[/bold green] "
            f"{meta['frames']} frames (~{meta['approx_seconds']}s, {meta['codebooks']} codebooks) -> {saved_path}\n"
            f"[dim]Use with: drama3 speak --voice {meta['name']} \"Hello world!\"[/dim]"
        )
    except Exception as exc:
        _fail(exc)


@voice_app.command("list")
def voice_list() -> None:
    """List locally saved Drama 3 cloned voices."""
    store = VoiceStore()
    entries = store.list_all()
    if not entries:
        console.print("[dim]No saved voices yet. Encode one with `drama3 voice encode <name> --ref clip.wav --ref-text '...'`.[/dim]")
        return
    table = Table(title="Saved Drama 3 Voices")
    table.add_column("Name", style="bold cyan")
    table.add_column("Duration", justify="right")
    table.add_column("Frames", justify="right")
    table.add_column("Transcript")
    table.add_column("Created", style="dim")
    for e in entries:
        snippet = e["text"][:60] + ("..." if len(e["text"]) > 60 else "")
        table.add_row(e["name"], f"~{e['approx_seconds']}s", str(e["frames"]), snippet, e["created_at"])
    console.print(table)


@voice_app.command("show")
def voice_show(name: Annotated[str, typer.Argument(help="Saved voice name.")]) -> None:
    """Show metadata and transcript for a saved voice."""
    try:
        data = VoiceStore().load(name)
        meta = {k: v for k, v in data.items() if k != "vq_codes"}
        console.print_json(json.dumps(meta))
    except Exception as exc:
        _fail(exc)


@voice_app.command("delete")
def voice_delete(name: Annotated[str, typer.Argument(help="Saved voice name.")]) -> None:
    """Delete a locally saved voice."""
    try:
        deleted = VoiceStore().delete(name)
        if deleted:
            console.print(f"[green]Deleted voice '{name}'.[/green]")
        else:
            console.print(f"[yellow]Voice '{name}' does not exist.[/yellow]")
    except Exception as exc:
        _fail(exc)


# ---------------------------------------------------------------------------
# Take Artifacts Library Commands
# ---------------------------------------------------------------------------


@take_app.command("list")
def take_list() -> None:
    """List locally saved Drama 3 takes (reusable for `edit`, `revise`, `continue`)."""
    entries = TakeStore().list_all()
    if not entries:
        console.print("[dim]No saved takes yet. Generate one with `drama3 speak --save-take intro \"...\"`.[/dim]")
        return
    table = Table(title="Saved Drama 3 Takes")
    table.add_column("Name", style="bold cyan")
    table.add_column("Duration", justify="right")
    table.add_column("Frames", justify="right")
    table.add_column("Seed", justify="right")
    table.add_column("Text")
    for e in entries:
        snippet = e["text"][:55] + ("..." if len(e["text"]) > 55 else "")
        dur = f"{e['audio_seconds']:.2f}s" if e.get("audio_seconds") is not None else "-"
        seed = str(e["seed"]) if e.get("seed") is not None else "-"
        table.add_row(e["name"], dur, str(e["frames"]), seed, snippet)
    console.print(table)


@take_app.command("show")
def take_show(name: Annotated[str, typer.Argument(help="Saved take name.")]) -> None:
    """Show details for a saved take."""
    try:
        data = TakeStore().load(name)
        meta = {k: v for k, v in data.items() if k not in ("vq_codes", "artifact")}
        console.print_json(json.dumps(meta))
    except Exception as exc:
        _fail(exc)


@take_app.command("delete")
def take_delete(name: Annotated[str, typer.Argument(help="Saved take name.")]) -> None:
    """Delete a saved take artifact."""
    try:
        if TakeStore().delete(name):
            console.print(f"[green]Deleted take '{name}'.[/green]")
        else:
            console.print(f"[yellow]Take '{name}' does not exist.[/yellow]")
    except Exception as exc:
        _fail(exc)


# ---------------------------------------------------------------------------
# Tower LoRA Commands
# ---------------------------------------------------------------------------


@lora_app.command("install")
def lora_install(
    adapter_dir: Annotated[Path, typer.Argument(help="Local directory containing adapter.json and adapter.safetensors.")],
    name: Annotated[str, typer.Option("--name", "-n", help="Friendly alias for this LoRA adapter.")] = ...,
    session: Annotated[Optional[str], typer.Option("-s", "--session")] = None,
    auth: Annotated[Optional[str], typer.Option("--auth")] = None,
) -> None:
    """Validate and upload a Drama 3 tower LoRA adapter to the Colab GPU runtime."""
    try:
        _, client = _make_client(auth=auth)
        entry = client.install_lora(adapter_dir, alias=name, session_name=session, on_line=_progress)
        console.print(
            f"[bold green]Installed LoRA '{entry['name']}'[/bold green] "
            f"(rank={entry['rank']}, alpha={entry['alpha']}, id={entry['lora_id'][:16]}...)\n"
            f"[dim]Use with: drama3 speak --lora {entry['name']} \"Hello!\"[/dim]"
        )
    except Exception as exc:
        _fail(exc)


@lora_app.command("list")
def lora_list() -> None:
    """List registered Drama 3 tower LoRA adapters."""
    entries = LoraStore().list_all()
    if not entries:
        console.print("[dim]No LoRA adapters registered. Install one with `drama3 lora install <dir> --name <alias>`.[/dim]")
        return
    table = Table(title="Drama 3 Tower LoRA Adapters")
    table.add_column("Alias", style="bold cyan")
    table.add_column("Rank", justify="right")
    table.add_column("Alpha", justify="right")
    table.add_column("SHA-256 ID")
    for e in entries:
        table.add_row(e["name"], str(e.get("rank", "?")), str(e.get("alpha", "?")), e["lora_id"])
    console.print(table)


# ---------------------------------------------------------------------------
# Local Configuration Commands
# ---------------------------------------------------------------------------


@config_app.command("show")
def config_show() -> None:
    """Show the current local Drama 3 Colab CLI configuration."""
    cfg = load_config()
    console.print(f"[dim]Config path: {get_config_path()}[/dim]")
    console.print_json(json.dumps(cfg.__dict__))


@config_app.command("set")
def config_set(
    session_name: Annotated[Optional[str], typer.Option("--session")] = None,
    gpu: Annotated[Optional[str], typer.Option("--gpu")] = None,
    quant: Annotated[Optional[str], typer.Option("--quant")] = None,
    colab_auth: Annotated[Optional[str], typer.Option("--auth", help="oauth2 or adc (empty string clears).")] = None,
    colab_config: Annotated[Optional[str], typer.Option("--colab-config")] = None,
    context_length: Annotated[Optional[int], typer.Option("--context-length", min=512, max=8192)] = None,
    cpu_expert_layers: Annotated[Optional[int], typer.Option("--cpu-expert-layers", min=-1, max=40, help="0..40, or -1 to restore auto preset default.")] = None,
    perf_mode: Annotated[Optional[str], typer.Option("--perf-mode", help="cuda_perf or off.")] = None,
    cache_dir: Annotated[Optional[str], typer.Option("--cache-dir", help="Remote cache dir, or empty string to clear.")] = None,
) -> None:
    """Update persistent CLI defaults."""
    try:
        cfg = load_config()
        if session_name is not None:
            cfg.session_name = session_name
        if gpu is not None:
            cfg.gpu = gpu.upper()
        if quant is not None:
            cfg.resolve_preset(quant)
            cfg.quant = quant.lower()
        if colab_auth is not None:
            if colab_auth == "":
                cfg.colab_auth = None
            elif colab_auth.lower() in ("oauth2", "adc"):
                cfg.colab_auth = colab_auth.lower()
            else:
                raise ValueError("--auth must be 'oauth2', 'adc', or empty string.")
        if colab_config is not None:
            cfg.colab_config = colab_config or None
        if context_length is not None:
            cfg.context_length = context_length
        if cpu_expert_layers is not None:
            cfg.cpu_expert_layers = None if cpu_expert_layers < 0 else cpu_expert_layers
        if perf_mode is not None:
            if perf_mode not in ("cuda_perf", "off"):
                raise ValueError("--perf-mode must be 'cuda_perf' or 'off'.")
            cfg.perf_mode = perf_mode
        if cache_dir is not None:
            cfg.cache_dir = cache_dir or None
        path = save_config(cfg)
        console.print(f"[green]Updated configuration:[/green] {path}")
    except Exception as exc:
        _fail(exc)


@config_app.command("reset")
def config_reset() -> None:
    """Reset local CLI defaults back to factory settings."""
    path = save_config(CliConfig())
    console.print(f"[green]Reset configuration to defaults:[/green] {path}")


if __name__ == "__main__":
    app()
