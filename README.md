# drama3-colab

A local CLI for **Fish Audio Drama 3** that runs on your computer while offloading GPU inference to **Google Colab GPUs** (`L4` default, plus `T4`, `A100`, `H100`, and `G4`) via [`google-colab-cli`](https://pypi.org/project/google-colab-cli/).

## How It Works

Fish Audio Drama 3 is a 35B-parameter Mixture-of-Experts TTS model (3B active parameters per token + 13-layer Codebook-MTP audio tower + 44.1 kHz Fish DAC codec).

`drama3` uses `colab` (`google-colab-cli`) to:
1. Provision a Google Colab GPU session (`colab new -s drama3 --gpu L4`, or `--gpu T4|A100|H100|G4`).
2. Download the prebuilt `0xShug0/audio.cpp` CUDA binary (compiled for `sm_75;80;86;89;90`, covering T4, A100, L4, and H100), verify SHA-256, and resolve CUDA 12 runtime shared libs automatically if Colab ships CUDA 13.
3. Download a quantized **Fish Audio Drama 3** GGUF checkpoint (`Jmica/Drama-3-GGUF`, V2 2026-10-29 weights, or `pentacoxian-dev/drama3-small-GGUF`).
4. Keep a warm `audiocpp_server` process bound strictly to `127.0.0.1:8035` inside the Colab VM (no public cloudflared tunnels exposed to the internet).
5. Transfer only tiny JSON job specs, voice references, WAV outputs, and reusable VQ token artifacts over Colab's authenticated session channel (`colab exec` / `colab upload` / `colab download`).

---

## Installation

### Prerequisites
- Python 3.10+
- [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) (`uv tool install google-colab-cli` or `pip install google-colab-cli`)
- Authenticated Colab session (`colab sessions` to verify)
- Optional: `ffmpeg` (auto-converts `.mp3`/`.m4a`/`.flac`/`.ogg` reference clips to 44.1 kHz mono PCM16 WAV) and `ffplay` / `paplay` / `aplay` / `afplay` (for `--play`)

### Install `drama3`
```bash
# Editable install in a local venv (recommended for development)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .

# Or install globally as a uv tool
uv tool install -e .
```

Verify your environment:
```bash
drama3 doctor
```

---

## Quick Start

```bash
# 1. Start a Colab GPU session (defaults to L4; also supports T4, A100, H100, G4)
drama3 up --quant q4 --warmup

# 2. Directable expressive speech
drama3 speak "[warm, relaxed] It has been a long week. [sighs] Ready to hear the plan?" -o hello.wav --play

# 3. Director's note + exact duration + save take artifact for editing/revisions
drama3 speak "The report is due on Wednesday." \
  --direction "calm, measured news anchor" \
  --save-take wed \
  -o wed.wav

# 4. Edit a word in the previous take (preserves exact voice & cadence)
drama3 edit --from-take wed "The report is due on Thursday." --save-take thu -o thu.wav

# 5. Multi-turn director revision
drama3 revise --from-take thu --note "softer, warmer, and slightly slower" -o rev.wav

# 6. Pre-encode a voice clip once into a tiny reusable local voice profile (few KB)
drama3 voice encode alice --ref ./alice_sample.mp3 --auto-transcribe

# 7. Reuse the cloned voice instantly (zero re-upload, zero re-encoding)
drama3 speak "[excited] We actually pulled it off!" --voice alice -o alice_line.wav

# 8. Multi-speaker dialogue scene (up to 16 distinct characters)
drama3 dialogue --script examples/scene.json --speaker narrator=alice -o scene.wav

# 9. Always stop your Colab GPU when done to stop compute-unit billing!
drama3 down
```

---

## Supported GPUs & Model Presets

`drama3 up --gpu <TYPE>` supports **`L4`** *(default)*, **`T4`**, **`A100`**, **`H100`**, and **`G4`**, automatically choosing MoE CPU-offload layers for each GPU (`0` on `A100`/`H100`, preset values below on `L4`, and higher offload on `T4`).

Inspect all presets anytime with `drama3 models`:

| Quant | Size | Default L4 CPU Expert Layers | Description |
|---|---:|---:|---|
| `q4` *(default)* | 22.91 GiB | 6 | Recommended Q4_K experts, Q8_0 backbone, FP16 tower/codec |
| `q4-f32` | 22.97 GiB | 6 | Q4_K experts + FP32 routers & shared-expert gates |
| `q4-bf16` | 23.87 GiB | 8 | Highest precision Q4: FP32 routers + BF16 embed/head |
| `q3` | 18.93 GiB | 0 | **100% in L4 VRAM** (0 CPU expert layers) |
| `q2` | 15.88 GiB | 0 | Fastest full 35B download, 100% in L4 VRAM |
| `q4-4bit` | 21.77 GiB | 4 | Compact 4-bit backbone + Q4_K experts |
| `small` | 9.74 GiB | 0 | `Drama3-small` IQ3_XXS — fastest startup & download |

> **Tip — Instant restarts with Google Drive:** If you mount Drive on your session (`colab drivemount -s drama3`), pass `--cache-dir /content/drive/MyDrive/drama3-colab` to `drama3 up` so the compiled binary and GGUF model are reused across sessions without re-downloading.

---

## Full Command Reference

### Lifecycle & Operations
- `drama3 up` — Provision Colab GPU (`--gpu L4` default), install `audio.cpp` + Drama 3 GGUF, start warm server (`--quant`, `--cpu-expert-layers`, `--context-length`, `--perf-mode`, `--cache-dir`, `--warmup`).
- `drama3 down` — Stop the Colab session (`--all` stops all sessions).
- `drama3 status` — Show Colab session, compute-unit balance, live GPU VRAM/temp/utilization, RAM, disk, and server status.
- `drama3 logs` — Tail remote server logs (`--build` for setup/build logs).
- `drama3 proxy` — Tunnel Colab's `127.0.0.1:8035` to local `http://127.0.0.1:8035` via `colab ssh --proxy-mode` (exposes OpenAI `/v1/audio/speech` and WebUI locally without public URLs; requires `~/.ssh/id_ed25519` or `id_ecdsa`).
- `drama3 doctor` — Check `colab`, auth, compute balance, `ffmpeg`, local audio player, and SSH key.
- `drama3 models` — List GGUF presets.
- `drama3 syntax` — Print the Fish Audio Drama 3 prompting syntax cheat sheet.
- `drama3 config show | set | reset` — Manage persistent defaults (`~/.config/drama3-colab/config.json`).

### Drama 3 Audio Generation & Direction
- `drama3 speak` — Directable TTS (`--direction`, `--style`, `--lang`, `--voice`, `--ref` / `--ref-text` / `--auto-transcribe`, `--duration`, `--postprocess`, `--chunk-size`, `--chunk-mode`, `--skip-empty-chunks`, `--seed`, `--temperature`, `--top-p`, `--top-k`, `--max-tokens`, `--stream`, `--lora`, `--save-take`, `--play`, `--json`).
- `drama3 clone` — Clone a voice from `--ref` (with optional `--save-voice <name>` to cache VQ codes simultaneously).
- `drama3 dialogue` — Multi-speaker scenes (up to 16 voices `<|speaker:0|>`..`<|speaker:15|>`) from inline text, `.txt` scripts, or structured `.json` scripts (`examples/scene.json`).
- `drama3 edit` — Acoustic editing/replacement using prior take artifact(s) (`--from-take`) or `--prev-audio` + `--prev-text`.
- `drama3 revise` — Multi-turn director's revision (`--from-take <name> --note "..."`).
- `drama3 continue` — Seamless acoustic continuation from one or more saved takes (`--from-take`).
- `drama3 batch` — Render a JSON or JSONL manifest (`examples/batch.json`) against the warm GPU server.

### Local Voice, Take & LoRA Libraries
- `drama3 voice encode | list | show | delete` — Manage locally saved VQ voice profiles (`~/.local/share/drama3-colab/voices/`).
- `drama3 take list | show | delete` — Manage locally saved acoustic-token takes (`~/.local/share/drama3-colab/takes/`).
- `drama3 lora install | list` — Validate and upload Drama 3 tower LoRA adapters (`adapter.json` + `adapter.safetensors`) to Colab for per-request switching.

---

## Development & Tests

```bash
.venv/bin/pytest -v
```

---

## License & Credits

- **CLI code:** [MIT License](LICENSE).
- **Model weights & outputs:** Fish Audio Drama 3 weights and generated outputs are subject to the [Fish Audio Community License](https://huggingface.co/fishaudio/drama-3). Do not clone an identifiable person's voice without their consent.
- Powered by [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3), [0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp), and [google-colab-cli](https://pypi.org/project/google-colab-cli/).
