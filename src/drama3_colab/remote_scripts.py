"""Remote Python scripts executed inside the Google Colab L4 VM via `colab exec`."""

from __future__ import annotations

from .colab import JSON_BEGIN, JSON_END

# ---------------------------------------------------------------------------
# 1. Bootstrap & start the warm local `audiocpp_server` on the Colab L4 VM.
# ---------------------------------------------------------------------------
BOOTSTRAP_SCRIPT = f'''
import contextlib
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

JSON_BEGIN = {JSON_BEGIN!r}
JSON_END = {JSON_END!r}

cfg = json.loads(os.environ["DRAMA3_BOOT_CONFIG"])

ROOT = Path("/content/drama3")
BIN_DIR = ROOT / "bin"
MODELS_DIR = ROOT / "models"
REFS_DIR = ROOT / "refs"
OUTPUTS_DIR = ROOT / "outputs"
ARTIFACTS_DIR = ROOT / "artifacts"
LORAS_DIR = ROOT / "loras"
CACHE_DIR = ROOT / "cache"
LOGS_DIR = ROOT / "logs"
JOBS_DIR = ROOT / "jobs"
CUDA12_LIBS_DIR = ROOT / "cuda12-libs"
SERVER_CONFIG_PATH = ROOT / "server.json"
SERVER_ENV_PATH = ROOT / "server_env.json"
SERVER_PID_PATH = ROOT / "server.pid"
STATE_PATH = ROOT / "state.json"
SERVER_LOG = LOGS_DIR / "server.log"
BUILD_LOG = LOGS_DIR / "build.log"

for d in (
    ROOT, BIN_DIR, MODELS_DIR, REFS_DIR, OUTPUTS_DIR,
    ARTIFACTS_DIR, LORAS_DIR, CACHE_DIR, LOGS_DIR, JOBS_DIR,
):
    d.mkdir(parents=True, exist_ok=True)

PERSISTENT_CACHE = Path(cfg["cache_dir"]) if cfg.get("cache_dir") else None
if PERSISTENT_CACHE is not None:
    (PERSISTENT_CACHE / "bin").mkdir(parents=True, exist_ok=True)
    (PERSISTENT_CACHE / "models").mkdir(parents=True, exist_ok=True)

RELEASE_API_URL = "https://api.github.com/repos/0xShug0/audio.cpp/releases/latest"
PREBUILT_SUFFIX = "-bin-ubuntu-x64-cuda12.8-colab.tar.gz"
PREBUILT_CUDA_ARCHS = {{"75", "80", "86", "89", "90"}}

CUDA12_LIB_PACKAGES = {{
    "libcublas": "nvidia-cublas-cu12",
    "libcudart": "nvidia-cuda-runtime-cu12",
    "libcufft": "nvidia-cufft-cu12",
    "libcurand": "nvidia-curand-cu12",
    "libnvrtc": "nvidia-cuda-nvrtc-cu12",
}}


def log(msg: str) -> None:
    print(f"[drama3-gpu] {{msg}}", flush=True)


@contextlib.contextmanager
def heartbeat(label: str, interval: float = 15.0):
    stop_ev = threading.Event()
    started = time.monotonic()

    def _beat() -> None:
        while not stop_ev.wait(interval):
            elapsed = int(time.monotonic() - started)
            log(f"{{label}}... ({{elapsed}}s elapsed)")

    t = threading.Thread(target=_beat, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop_ev.set()
        t.join(timeout=1.0)


def emit(payload: dict) -> None:
    print(JSON_BEGIN, flush=True)
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    print(JSON_END, flush=True)


def tail_file(path: Path, lines: int = 40) -> str:
    if not path.exists():
        return ""
    return "".join(path.read_text(encoding="utf-8", errors="replace").splitlines(True)[-lines:])


def run_logged(cmd, *, cwd=None, env=None, log_path: Path = BUILD_LOG) -> None:
    with log_path.open("a", encoding="utf-8") as fh:
        res = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({{res.returncode}}): {{' '.join(map(str, cmd))}}\\n{{tail_file(log_path)}}"
        )


def probe_hardware() -> dict:
    try:
        gpu_line = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,compute_cap", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines()[0].strip()
    except Exception as exc:
        raise RuntimeError(
            "No NVIDIA GPU detected on Colab runtime. Provision with `drama3 up --gpu L4`."
        ) from exc

    parts = [p.strip() for p in gpu_line.split(",")]
    gpu_name = parts[0]
    vram_total_mib = int(float(parts[1]))
    vram_free_mib = int(float(parts[2]))
    compute_cap = parts[3]
    cuda_arch = compute_cap.replace(".", "")

    mem_total_gib = 0.0
    mem_avail_gib = 0.0
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_total_gib = round(int(line.split()[1]) / (1024 * 1024), 2)
            elif line.startswith("MemAvailable:"):
                mem_avail_gib = round(int(line.split()[1]) / (1024 * 1024), 2)

    disk = shutil.disk_usage("/content")
    return {{
        "gpu_name": gpu_name,
        "vram_total_mib": vram_total_mib,
        "vram_free_mib": vram_free_mib,
        "compute_cap": compute_cap,
        "cuda_arch": cuda_arch,
        "ram_total_gib": mem_total_gib,
        "ram_avail_gib": mem_avail_gib,
        "disk_free_gib": round(disk.free / (1024 ** 3), 2),
        "cpu_count": os.cpu_count() or 2,
        "arch": platform.machine(),
    }}


def missing_shared_libs(binary: Path, env: dict) -> list[str]:
    res = subprocess.run(["ldd", str(binary)], env=env, capture_output=True, text=True)
    return sorted({{
        line.split("=>")[0].strip()
        for line in res.stdout.splitlines()
        if "not found" in line
    }})


def ensure_runtime_libs(binary: Path) -> dict[str, str]:
    env = os.environ.copy()
    if CUDA12_LIBS_DIR.exists():
        lib_dirs = sorted({{str(p.parent) for p in CUDA12_LIBS_DIR.rglob("lib*.so*")}})
        if lib_dirs:
            existing = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([existing] if existing else []))

    missing = missing_shared_libs(binary, env)
    if not missing:
        return env

    packages = set()
    unknown = []
    for lib in missing:
        stem = lib.split(".so")[0]
        pkg = next((p for prefix, p in CUDA12_LIB_PACKAGES.items() if stem.startswith(prefix)), None)
        if pkg is None:
            unknown.append(lib)
        else:
            packages.add(pkg)

    if unknown:
        raise RuntimeError(f"Unresolvable shared libraries for audiocpp_server: {{', '.join(unknown)}}")

    log(f"Installing CUDA 12 runtime shared libraries: {{', '.join(sorted(packages))}}...")
    CUDA12_LIBS_DIR.mkdir(parents=True, exist_ok=True)
    run_logged([
        sys.executable, "-m", "pip", "install", "--quiet", "--no-deps",
        "--target", str(CUDA12_LIBS_DIR), *sorted(packages),
    ])
    lib_dirs = sorted({{str(p.parent) for p in CUDA12_LIBS_DIR.rglob("lib*.so*")}})
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([existing] if existing else []))
    still_missing = missing_shared_libs(binary, env)
    if still_missing:
        raise RuntimeError(f"Still missing shared libs after install: {{', '.join(still_missing)}}")
    return env


def ensure_system_deps() -> None:
    need = [pkg for cmd, pkg in (("curl", "curl"), ("ffmpeg", "ffmpeg")) if shutil.which(cmd) is None]
    if need:
        log(f"Installing system tools: {{', '.join(need)}}...")
        run_logged(["apt-get", "update", "-qq"])
        run_logged(["apt-get", "install", "-y", "-qq", "ca-certificates", "libgomp1", "libssl3", *need])


def fetch_latest_colab_prebuilt() -> tuple[str, str, str]:
    req = urllib.request.Request(
        RELEASE_API_URL,
        headers={{"Accept": "application/vnd.github+json", "User-Agent": "drama3-colab-cli"}},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        rel = json.load(resp)
    tag = rel.get("tag_name", "unknown")
    matches = [a for a in rel.get("assets", []) if a["name"].endswith(PREBUILT_SUFFIX)]
    if len(matches) != 1:
        raise RuntimeError(f"Release {{tag}} does not have a unique {{PREBUILT_SUFFIX}} asset.")
    asset = matches[0]
    digest = asset.get("digest", "")
    sha = digest.removeprefix("sha256:") if digest.startswith("sha256:") else ""
    return tag, asset["browser_download_url"], sha


def install_prebuilt_server() -> tuple[Path, str]:
    tag, url, expected_sha = fetch_latest_colab_prebuilt()
    archive = ROOT / url.rsplit("/", 1)[-1]
    log(f"Downloading audio.cpp {{tag}} Colab CUDA prebuilt (supports sm_75..sm_90 including L4 sm_89)...")
    try:
        run_logged(["curl", "-L", "--fail", "--silent", "--show-error", url, "-o", str(archive)])
        if expected_sha:
            h = hashlib.sha256()
            with archive.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest() != expected_sha:
                raise RuntimeError("SHA-256 verification failed for audio.cpp prebuilt archive.")
        extract_dir = ROOT / "prebuilt_extract"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True)
        with tarfile.open(archive, "r:gz") as tar:
            dest = extract_dir.resolve()
            for member in tar.getmembers():
                member_path = (extract_dir / member.name).resolve()
                if dest not in member_path.parents and member_path != dest:
                    raise RuntimeError(f"Unsafe path in archive: {{member.name}}")
            tar.extractall(extract_dir, filter="data")
        bins = list(extract_dir.rglob("audiocpp_server"))
        if len(bins) != 1:
            raise RuntimeError(f"Expected 1 audiocpp_server binary in archive, found {{len(bins)}}")
        target = BIN_DIR / "audiocpp_server"
        shutil.copy2(bins[0], target)
        target.chmod(0o755)
        # Copy bundled model_specs next to binary if present.
        for specs_dir in extract_dir.rglob("model_specs"):
            if specs_dir.is_dir():
                dst_specs = BIN_DIR / "model_specs"
                if dst_specs.exists():
                    shutil.rmtree(dst_specs)
                shutil.copytree(specs_dir, dst_specs)
                break
        shutil.rmtree(extract_dir, ignore_errors=True)
        return target, tag
    finally:
        archive.unlink(missing_ok=True)


def build_from_source(cuda_arch: str) -> tuple[Path, str]:
    log(f"Building audio.cpp (fish_drama3 only, CUDA sm_{{cuda_arch}}) from source...")
    run_logged(["apt-get", "update", "-qq"])
    run_logged(["apt-get", "install", "-y", "-qq", "build-essential", "cmake", "ninja-build", "libssl-dev"])
    repo_dir = ROOT / "audio.cpp-src"
    if not (repo_dir / ".git").exists():
        run_logged(["git", "clone", "--depth=1", "https://github.com/0xShug0/audio.cpp.git", str(repo_dir)])
    build_dir = repo_dir / "build" / "l4-drama3"
    jobs = max(1, min(os.cpu_count() or 2, 8))
    run_logged(
        [
            "bash", "scripts/build_linux.sh",
            "--backend", "cuda",
            "--build-dir", str(build_dir),
            "--build-type", "Release",
            "--cuda-arch", cuda_arch,
            "--deployment-build",
            "--model-set", "custom",
            "--models", "fish_drama3",
            "--target", "audiocpp_server",
            "--jobs", str(jobs),
        ],
        cwd=repo_dir,
    )
    built = build_dir / "bin" / "audiocpp_server"
    target = BIN_DIR / "audiocpp_server"
    shutil.copy2(built, target)
    target.chmod(0o755)
    return target, "source"


def acquire_server_binary(hw: dict) -> tuple[Path, dict[str, str], str]:
    binary = BIN_DIR / "audiocpp_server"
    force = bool(cfg.get("force_reinstall", False))
    cached_bin = (PERSISTENT_CACHE / "bin" / "audiocpp_server") if PERSISTENT_CACHE else None

    source_tag = "existing"
    if force or not binary.exists():
        if not force and cached_bin is not None and cached_bin.exists():
            log(f"Reusing cached audiocpp_server from {{cached_bin}}...")
            shutil.copy2(cached_bin, binary)
            binary.chmod(0o755)
            source_tag = "cache"
        elif hw["cuda_arch"] in PREBUILT_CUDA_ARCHS and hw["arch"] == "x86_64":
            try:
                binary, source_tag = install_prebuilt_server()
            except Exception as exc:
                log(f"Prebuilt download/verify failed ({{exc}}); falling back to source build...")
                binary, source_tag = build_from_source(hw["cuda_arch"])
        else:
            binary, source_tag = build_from_source(hw["cuda_arch"])

        if cached_bin is not None:
            shutil.copy2(binary, cached_bin)
            cached_bin.chmod(0o755)

    env = ensure_runtime_libs(binary)
    ver_res = subprocess.run([str(binary), "--version"], env=env, capture_output=True, text=True)
    if ver_res.returncode != 0:
        raise RuntimeError(f"audiocpp_server --version failed: {{ver_res.stderr}} {{ver_res.stdout}}")
    version_str = (ver_res.stdout or ver_res.stderr).strip()
    log(f"Server binary ready: {{version_str}} ({{source_tag}})")
    return binary, env, version_str


def acquire_model() -> Path:
    repo_id = cfg["repo_id"]
    filename = cfg["filename"]
    revision = cfg.get("revision", "main")
    local_target = MODELS_DIR / filename

    if PERSISTENT_CACHE is not None:
        cached_model = PERSISTENT_CACHE / "models" / filename
        if cached_model.exists() and cached_model.stat().st_size > 100 * 1024 * 1024:
            log(f"Reusing cached model from {{cached_model}} ({{cached_model.stat().st_size / (1024**3):.2f}} GiB)...")
            if local_target.is_symlink() or local_target.exists():
                local_target.unlink()
            local_target.symlink_to(cached_model)
            return local_target

    if local_target.exists() and local_target.stat().st_size > 100 * 1024 * 1024:
        log(f"Model already present: {{local_target}} ({{local_target.stat().st_size / (1024**3):.2f}} GiB)")
        return local_target

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        log("Installing huggingface_hub...")
        run_logged([sys.executable, "-m", "pip", "install", "--quiet", "huggingface_hub"])
        from huggingface_hub import hf_hub_download

    download_dir = (PERSISTENT_CACHE / "models") if PERSISTENT_CACHE is not None else MODELS_DIR
    log(f"Downloading {{repo_id}}/{{filename}} (rev={{revision}}) into {{download_dir}}...")
    started = time.monotonic()
    hf_token = os.environ.get("HF_TOKEN") or False
    with heartbeat(f"Downloading {{filename}}"):
        downloaded = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                local_dir=str(download_dir),
                token=hf_token,
            )
        )
    elapsed = time.monotonic() - started
    size_gib = downloaded.stat().st_size / (1024 ** 3)
    speed = (size_gib * 1024) / max(elapsed, 0.1)
    log(f"Downloaded {{filename}} ({{size_gib:.2f}} GiB in {{elapsed:.1f}}s, {{speed:.1f}} MiB/s)")

    if downloaded.resolve() != local_target.resolve():
        if local_target.is_symlink() or local_target.exists():
            local_target.unlink()
        local_target.symlink_to(downloaded.resolve())
    return local_target


def stop_existing_server() -> None:
    if SERVER_PID_PATH.exists():
        try:
            pid = int(SERVER_PID_PATH.read_text().strip())
            os.kill(pid, signal.SIGTERM)
            for _ in range(20):
                try:
                    os.kill(pid, 0)
                    time.sleep(0.25)
                except ProcessLookupError:
                    break
            else:
                os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
        SERVER_PID_PATH.unlink(missing_ok=True)


def write_server_config(model_path: Path, hw: dict) -> dict:
    port = int(cfg.get("server_port", 8035))
    threads = max(1, min(int(cfg.get("threads", hw["cpu_count"])), 8))
    cpu_layers = int(cfg.get("cpu_expert_layers", 4))
    context_length = int(cfg.get("context_length", 2048))
    perf_mode = str(cfg.get("perf_mode", "cuda_perf"))
    codec_window = int(cfg.get("codec_window_frames", 32))
    codec_overlap = bool(cfg.get("codec_overlap", True))
    reuse_prefill = bool(cfg.get("reuse_prefill", True))
    reuse_ref_prefill = bool(cfg.get("reuse_reference_prefill", True))
    enable_lora_root = bool(cfg.get("enable_lora_root", True))
    lora_max_rank = int(cfg.get("lora_max_rank", 16))

    offline_opts = {{
        "moe_cpu_expert_layers": cpu_layers,
        "fish_drama3.context_length": context_length,
        "fish_drama3.perf_mode": perf_mode,
        "fish_drama3.reuse_prefill": reuse_prefill,
        "fish_drama3.reuse_reference_prefill": reuse_ref_prefill,
        "fish_drama3.reference_cache_dir": str(CACHE_DIR),
        "fish_drama3.prefill_cache_dir": str(CACHE_DIR),
        "fish_drama3.codec_window_frames": codec_window,
        "fish_drama3.codec_overlap": codec_overlap if codec_window > 0 else False,
        "fish_drama3.codec_encoder_chunk_samples": 65536,
    }}

    stream_opts = {{
        "moe_cpu_expert_layers": cpu_layers,
        "fish_drama3.context_length": context_length,
        "fish_drama3.perf_mode": perf_mode,
        "fish_drama3.codec_batch_frames": 4,
        "fish_drama3.codec_async_decode": True,
        "fish_drama3.reference_cache_dir": str(CACHE_DIR),
        "fish_drama3.codec_encoder_chunk_samples": 65536,
    }}
    if enable_lora_root:
        stream_opts["fish_drama3.lora_root"] = str(LORAS_DIR)
        stream_opts["fish_drama3.lora_max_rank"] = lora_max_rank

    server_cfg = {{
        "host": "127.0.0.1",
        "port": port,
        "backend": "cuda",
        "threads": threads,
        "lazy_load": True,
        "max_loaded_models": 1,
        "idle_unload_ms": 0,
        "ui": True,
        "models": [
            {{
                "id": "drama-3",
                "family": "fish_drama3",
                "path": str(model_path.resolve()),
                "task": "tts",
                "mode": "offline",
                "session_options": offline_opts,
                "default_request_options": {{"max_tokens": 1024}},
            }},
            {{
                "id": "drama-3-stream",
                "family": "fish_drama3",
                "path": str(model_path.resolve()),
                "task": "tts",
                "mode": "streaming",
                "session_options": stream_opts,
                "default_request_options": {{"max_tokens": 1024}},
            }},
        ],
    }}
    SERVER_CONFIG_PATH.write_text(json.dumps(server_cfg, indent=2) + "\\n", encoding="utf-8")
    return server_cfg


def start_server(binary: Path, env: dict[str, str], port: int) -> tuple[int, dict]:
    stop_existing_server()
    SERVER_LOG.write_text("", encoding="utf-8")
    save_env = {{"LD_LIBRARY_PATH": env.get("LD_LIBRARY_PATH", "")}}
    SERVER_ENV_PATH.write_text(json.dumps(save_env, indent=2), encoding="utf-8")

    log_fh = SERVER_LOG.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [
            str(binary),
            "--config", str(SERVER_CONFIG_PATH),
            "--log",
            "--log-file", str(SERVER_LOG),
        ],
        cwd=str(BIN_DIR),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    log_fh.close()
    SERVER_PID_PATH.write_text(str(proc.pid), encoding="utf-8")

    health_url = f"http://127.0.0.1:{{port}}/health"
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"audiocpp_server exited early ({{proc.returncode}}):\\n{{tail_file(SERVER_LOG)}}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    health = json.load(resp)
                    log(f"audiocpp_server listening on 127.0.0.1:{{port}} (pid={{proc.pid}})")
                    return proc.pid, health
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for audiocpp_server /health:\\n{{tail_file(SERVER_LOG)}}")


def warmup_model(port: int) -> dict:
    log("Warming up Drama 3 on GPU (cold weight load into VRAM)...")
    started = time.monotonic()
    req_body = json.dumps({{
        "model": "drama-3",
        "request": {{"text": "Ready.", "max_tokens": 64, "seed": 42}},
    }}).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{{port}}/v1/tasks/run",
        data=req_body,
        headers={{"Content-Type": "application/json"}},
    )
    try:
        with heartbeat("Loading Drama 3 weights into GPU VRAM"):
            with urllib.request.urlopen(req, timeout=600) as resp:
                result = json.load(resp)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Warmup HTTP {{exc.code}}: {{body}}\\n{{tail_file(SERVER_LOG)}}") from exc
    elapsed = round(time.monotonic() - started, 2)
    frames = (result.get("custom_schema_output") or {{}}).get("data", {{}}).get("frames", 0)
    log(f"Model warm in GPU VRAM ({{elapsed}}s cold load, {{frames}} warmup frames).")
    return {{"warmup_seconds": elapsed, "warmup_frames": frames}}


hw = probe_hardware()
log(
    f"GPU: {{hw['gpu_name']}} ({{hw['vram_total_mib']}} MiB VRAM, sm_{{hw['cuda_arch']}}) | "
    f"RAM: {{hw['ram_avail_gib']}}/{{hw['ram_total_gib']}} GiB | Disk free: {{hw['disk_free_gib']}} GiB"
)
ensure_system_deps()
binary, srv_env, version_str = acquire_server_binary(hw)
model_path = acquire_model()
port = int(cfg.get("server_port", 8035))
server_cfg = write_server_config(model_path, hw)
pid, health = start_server(binary, srv_env, port)

warmup_info = None
if cfg.get("warmup", False):
    warmup_info = warmup_model(port)

hw_after = probe_hardware()
state_payload = {{
    "status": "ready",
    "pid": pid,
    "port": port,
    "binary": str(binary),
    "version": version_str,
    "quant": cfg.get("quant"),
    "repo_id": cfg["repo_id"],
    "filename": cfg["filename"],
    "model_path": str(model_path.resolve()),
    "cpu_expert_layers": int(cfg.get("cpu_expert_layers", 4)),
    "context_length": int(cfg.get("context_length", 2048)),
    "perf_mode": str(cfg.get("perf_mode", "cuda_perf")),
    "health": health,
    "hardware": hw_after,
    "warmup": warmup_info,
}}
STATE_PATH.write_text(json.dumps(state_payload, indent=2) + "\\n", encoding="utf-8")
emit(state_payload)
'''

# ---------------------------------------------------------------------------
# 2. Run a Drama 3 inference / reference-encoding job against the warm server.
# ---------------------------------------------------------------------------
INFER_SCRIPT = f'''
import base64
import contextlib
import io
import json
import math
import os
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

JSON_BEGIN = {JSON_BEGIN!r}
JSON_END = {JSON_END!r}

ROOT = Path("/content/drama3")
BIN_DIR = ROOT / "bin"
OUTPUTS_DIR = ROOT / "outputs"
ARTIFACTS_DIR = ROOT / "artifacts"
LOGS_DIR = ROOT / "logs"
SERVER_CONFIG_PATH = ROOT / "server.json"
SERVER_ENV_PATH = ROOT / "server_env.json"
SERVER_PID_PATH = ROOT / "server.pid"
SERVER_LOG = LOGS_DIR / "server.log"

job_path = Path(os.environ["DRAMA3_JOB_PATH"])
job = json.loads(job_path.read_text(encoding="utf-8"))
port = int(job.get("port", 8035))
timeout_sec = float(job.get("timeout", 900))
job_id = str(job["job_id"])
model_id = str(job.get("model", "drama-3"))
use_stream = bool(job.get("stream", False))
request_payload = job["request"]


def log(msg: str) -> None:
    print(f"[drama3-gpu] {{msg}}", flush=True)


@contextlib.contextmanager
def heartbeat(label: str, interval: float = 15.0):
    stop_ev = threading.Event()
    started = time.monotonic()

    def _beat() -> None:
        while not stop_ev.wait(interval):
            elapsed = int(time.monotonic() - started)
            log(f"{{label}}... ({{elapsed}}s elapsed)")

    t = threading.Thread(target=_beat, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop_ev.set()
        t.join(timeout=1.0)


def emit(payload: dict) -> None:
    print(JSON_BEGIN, flush=True)
    print(json.dumps(payload, ensure_ascii=False), flush=True)
    print(JSON_END, flush=True)


def tail_log(lines: int = 30) -> str:
    if not SERVER_LOG.exists():
        return ""
    return "".join(SERVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines(True)[-lines:])


def ensure_server_running() -> None:
    health_url = f"http://127.0.0.1:{{port}}/health"
    try:
        with urllib.request.urlopen(health_url, timeout=2) as resp:
            if resp.status == 200:
                return
    except Exception:
        pass

    binary = BIN_DIR / "audiocpp_server"
    if not binary.exists() or not SERVER_CONFIG_PATH.exists():
        raise RuntimeError(
            "Drama 3 server is not set up on this Colab VM. Run `drama3 up` first."
        )
    log("audiocpp_server not responding; restarting automatically...")
    env = os.environ.copy()
    if SERVER_ENV_PATH.exists():
        saved = json.loads(SERVER_ENV_PATH.read_text(encoding="utf-8"))
        if saved.get("LD_LIBRARY_PATH"):
            env["LD_LIBRARY_PATH"] = saved["LD_LIBRARY_PATH"]
    log_fh = SERVER_LOG.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [str(binary), "--config", str(SERVER_CONFIG_PATH), "--log", "--log-file", str(SERVER_LOG)],
        cwd=str(BIN_DIR),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    log_fh.close()
    SERVER_PID_PATH.write_text(str(proc.pid), encoding="utf-8")
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Failed to restart audiocpp_server:\\n{{tail_log()}}")


def inspect_wav(wav_bytes: bytes) -> dict:
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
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
    return {{
        "sample_rate": rate,
        "channels": channels,
        "audio_seconds": round(duration, 3),
        "rms": round(rms, 5),
        "wav_bytes": len(wav_bytes),
    }}


ensure_server_running()

started = time.monotonic()
endpoint = "/v1/tasks/stream" if use_stream else "/v1/tasks/run"
body = {{"model": model_id, "request": request_payload}}
if use_stream:
    body["stream_format"] = "sse"

data = json.dumps(body, ensure_ascii=False).encode("utf-8")
req = urllib.request.Request(
    f"http://127.0.0.1:{{port}}{{endpoint}}",
    data=data,
    headers={{"Content-Type": "application/json"}},
)

result = None
ttft_ms = None
chunks_received = 0
try:
    with heartbeat(f"Running {{model_id}} on Colab GPU"):
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if use_stream:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    payload_str = line[6:]
                    if payload_str == "[DONE]":
                        break
                    ev = json.loads(payload_str)
                    ev_type = ev.get("type")
                    if ev_type == "error":
                        msg = (ev.get("error") or {{}}).get("message") or str(ev)
                        raise RuntimeError(f"Drama 3 stream error: {{msg}}")
                    if ev_type == "task.stream.event":
                        if (ev.get("event") or {{}}).get("audio"):
                            chunks_received += 1
                            if ttft_ms is None:
                                ttft_ms = round((time.monotonic() - started) * 1000, 1)
                                log(f"First audio chunk arrived in {{ttft_ms}} ms")
                    elif ev_type == "task.stream.done":
                        result = ev.get("result")
            else:
                result = json.load(resp)
except urllib.error.HTTPError as exc:
    err_body = exc.read().decode("utf-8", errors="replace")
    raise RuntimeError(f"Server returned HTTP {{exc.code}}: {{err_body}}\\n{{tail_log(15)}}") from exc

wall_seconds = round(time.monotonic() - started, 3)
if result is None:
    raise RuntimeError(f"Server did not return a task result.\\n{{tail_log(20)}}")

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

out_wav_remote = None
wav_meta = {{}}
if result.get("audio"):
    wav_bytes = base64.b64decode(result["audio"])
    wav_path = OUTPUTS_DIR / f"{{job_id}}.wav"
    wav_path.write_bytes(wav_bytes)
    out_wav_remote = str(wav_path)
    wav_meta = inspect_wav(wav_bytes)

take_remote = None
ref_remote = None
for art in result.get("artifacts") or []:
    art_id = art.get("id", "")
    if art_id == "drama3_take" and art.get("payload"):
        decoded = json.loads(base64.b64decode(art["payload"]).decode("utf-8"))
        take_file = ARTIFACTS_DIR / f"{{job_id}}.take.json"
        take_file.write_text(
            json.dumps({{"artifact": art, "decoded": decoded}}, ensure_ascii=False),
            encoding="utf-8",
        )
        take_remote = str(take_file)
    elif art_id.startswith("drama3_reference_") and art.get("payload"):
        decoded = json.loads(base64.b64decode(art["payload"]).decode("utf-8"))
        ref_file = ARTIFACTS_DIR / f"{{job_id}}.ref.json"
        ref_file.write_text(
            json.dumps({{"artifact": art, "decoded": decoded}}, ensure_ascii=False),
            encoding="utf-8",
        )
        ref_remote = str(ref_file)

gen_data = (result.get("custom_schema_output") or {{}}).get("data") or {{}}
audio_secs = wav_meta.get("audio_seconds", 0.0)
rtf = round(wall_seconds / audio_secs, 3) if audio_secs > 0 else None

emit({{
    "ok": True,
    "model": model_id,
    "wall_seconds": wall_seconds,
    "ttft_ms": ttft_ms,
    "chunks_received": chunks_received,
    "rtf": rtf,
    "frames": gen_data.get("frames"),
    "reached_limit": bool(gen_data.get("reached_limit", False)),
    "output_wav_remote": out_wav_remote,
    "take_artifact_remote": take_remote,
    "ref_artifact_remote": ref_remote,
    **wav_meta,
}})
'''

# ---------------------------------------------------------------------------
# 3. Inspect remote Colab L4 GPU, RAM, disk, server health, and loaded models.
# ---------------------------------------------------------------------------
STATUS_SCRIPT = f'''
import json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

JSON_BEGIN = {JSON_BEGIN!r}
JSON_END = {JSON_END!r}

ROOT = Path("/content/drama3")
STATE_PATH = ROOT / "state.json"
SERVER_PID_PATH = ROOT / "server.pid"
LORAS_DIR = ROOT / "loras"
port = int(os.environ.get("DRAMA3_PORT", "8035"))

gpu_info = None
try:
    line = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,compute_cap",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()[0].strip()
    parts = [p.strip() for p in line.split(",")]
    gpu_info = {{
        "name": parts[0],
        "vram_used_mib": int(float(parts[1])),
        "vram_total_mib": int(float(parts[2])),
        "gpu_util_pct": int(float(parts[3])),
        "temp_c": int(float(parts[4])),
        "compute_cap": parts[5],
    }}
except Exception as exc:
    gpu_info = {{"error": str(exc)}}

ram = {{}}
if Path("/proc/meminfo").exists():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            ram["total_gib"] = round(int(line.split()[1]) / (1024 * 1024), 2)
        elif line.startswith("MemAvailable:"):
            ram["avail_gib"] = round(int(line.split()[1]) / (1024 * 1024), 2)

disk = shutil.disk_usage("/content")
disk_info = {{
    "total_gib": round(disk.total / (1024 ** 3), 2),
    "free_gib": round(disk.free / (1024 ** 3), 2),
}}

pid = None
pid_alive = False
if SERVER_PID_PATH.exists():
    try:
        pid = int(SERVER_PID_PATH.read_text().strip())
        os.kill(pid, 0)
        pid_alive = True
    except Exception:
        pid_alive = False

health = None
models = None
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{{port}}/health", timeout=3) as resp:
        health = json.load(resp)
    with urllib.request.urlopen(
        f"http://127.0.0.1:{{port}}/v1/models?include_session_options=true", timeout=3
    ) as resp:
        models = json.load(resp)
except Exception as exc:
    health = {{"error": str(exc)}}

state = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else None
loras = sorted([p.name for p in LORAS_DIR.iterdir() if p.is_dir()]) if LORAS_DIR.exists() else []

print(JSON_BEGIN, flush=True)
print(json.dumps({{
    "gpu": gpu_info,
    "ram": ram,
    "disk": disk_info,
    "server_pid": pid,
    "server_alive": pid_alive,
    "health": health,
    "models": models,
    "state": state,
    "loras": loras,
}}, ensure_ascii=False), flush=True)
print(JSON_END, flush=True)
'''

# ---------------------------------------------------------------------------
# 4. Read remote server / build logs.
# ---------------------------------------------------------------------------
LOGS_SCRIPT = f'''
import json
import os
from pathlib import Path

JSON_BEGIN = {JSON_BEGIN!r}
JSON_END = {JSON_END!r}

which = os.environ.get("DRAMA3_LOG_KIND", "server")
n_lines = int(os.environ.get("DRAMA3_LOG_LINES", "60"))
path = Path("/content/drama3/logs") / ("build.log" if which == "build" else "server.log")
text = ""
if path.exists():
    text = "".join(path.read_text(encoding="utf-8", errors="replace").splitlines(True)[-n_lines:])

print(JSON_BEGIN, flush=True)
print(json.dumps({{"path": str(path), "exists": path.exists(), "text": text}}, ensure_ascii=False), flush=True)
print(JSON_END, flush=True)
'''

# ---------------------------------------------------------------------------
# 5. Ensure remote directories exist and report which cached files exist.
# ---------------------------------------------------------------------------
PREPARE_PATHS_SCRIPT = f'''
import json
import os
from pathlib import Path

JSON_BEGIN = {JSON_BEGIN!r}
JSON_END = {JSON_END!r}

spec = json.loads(os.environ["DRAMA3_PREPARE_SPEC"])
for d in spec.get("dirs", []):
    Path(d).mkdir(parents=True, exist_ok=True)
exists = {{p: Path(p).is_file() and Path(p).stat().st_size > 0 for p in spec.get("check_files", [])}}

print(JSON_BEGIN, flush=True)
print(json.dumps({{"exists": exists}}, ensure_ascii=False), flush=True)
print(JSON_END, flush=True)
'''

# ---------------------------------------------------------------------------
# 6. Auto-transcribe a reference audio clip on Colab CPU (zero GPU VRAM used).
# ---------------------------------------------------------------------------
TRANSCRIBE_SCRIPT = f'''
import json
import os
import subprocess
import sys

JSON_BEGIN = {JSON_BEGIN!r}
JSON_END = {JSON_END!r}

audio_path = os.environ["DRAMA3_AUDIO_PATH"]
model_size = os.environ.get("DRAMA3_ASR_MODEL", "base")

try:
    from faster_whisper import WhisperModel
except ImportError:
    print("[drama3-gpu] Installing faster-whisper for CPU reference auto-transcription...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "faster-whisper"], check=True)
    from faster_whisper import WhisperModel

import numpy as np

# Decode to 16 kHz mono float32 via ffmpeg so faster-whisper bypasses PyAV
# (av.open on some Colab images rejects metadata_errors="ignore").
pcm_bytes = subprocess.check_output(
    [
        "ffmpeg", "-nostdin", "-loglevel", "error",
        "-i", audio_path,
        "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", "16000",
        "pipe:1",
    ]
)
audio_np = np.frombuffer(pcm_bytes, dtype=np.float32)

print(f"[drama3-gpu] Auto-transcribing reference audio with faster-whisper ({{model_size}}, CPU)...", flush=True)
model = WhisperModel(model_size, device="cpu", compute_type="int8")
segments, info = model.transcribe(audio_np, beam_size=5)
text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

print(JSON_BEGIN, flush=True)
print(json.dumps({{"text": text, "language": getattr(info, "language", None)}}, ensure_ascii=False), flush=True)
print(JSON_END, flush=True)
'''
