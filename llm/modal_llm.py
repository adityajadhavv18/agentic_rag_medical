"""Phase 7: two self-hosted LLM servers on Modal (vLLM, OpenAI-compatible API), from different model families so the
judge never grades its own answers.

  qwen     Qwen/Qwen3-32B-FP8, 1x L40S   KG triples (Phase 8), contextual notes (Phase 9), eval JUDGE (fixed)
           non-thinking mode set on the server (every request gets enable_thinking=False); callers use temp 0
  gptoss   openai/gpt-oss-20b, 1x L4     ANSWER model (eval + live app); callers send reasoning_effort="low", temp 0
           (GPTOSS_GPU=L40S at deploy time if the L4 can't serve it)

Both revisions are pinned. Weights live on the Modal Volume `mbbs-llm` (downloaded once by a CPU-only job, so no GPU
is billed for the download). Every request needs the server's API key (vLLM --api-key, from the Modal Secret
`mbbs-llm-keys`); the same keys sit in the git-ignored agentic_rag_medical/.env. A server scales to zero after
SCALEDOWN idle seconds; at most one container per model, so two GPUs never run by accident.

GPU cost: each container writes its start, vLLM-ready and stop times to usage/<model>/<task_id>.json on the volume;
`usage` turns them into GPU seconds x Modal's list price. Cross-check with `modal billing report --for today`.

    uv run modal run llm/modal_llm.py::download --name qwen      # 1. weights -> volume (CPU only, once per model)
    uv run modal run llm/modal_llm.py::download --name gptoss
    uv run modal run llm/modal_llm.py::download --name qwen14     #    (fallback worker)
    uv run modal deploy llm/modal_llm.py                         # 2. deploy both servers (no GPU until a request)
    uv run llm/modal_llm.py urls                                 # 3. write QWEN_BASE_URL / GPTOSS_BASE_URL to .env
    uv run llm/modal_llm.py usage                                #    GPU seconds and $ per container so far
"""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

APP_NAME, VOL_NAME, MNT = "mbbs-llm", "mbbs-llm", "/vol"
VLLM_VERSION = "0.34.0"  # same as the OCR run
SCALEDOWN = 300  # seconds idle before a GPU container stops
GPU_USD_PER_H = {"L40S": 1.95, "L4": 0.80}  # `modal billing rates`, 2026-11-29 (GPU only; CPU/RAM extra, small)
MODELS = {
    "qwen": {
        "repo": "Qwen/Qwen3-32B-FP8", "revision": "aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df",
        "served": "qwen3-32b-fp8", "gpu": "L40S", "key_env": "QWEN_API_KEY",
        "args": ["--max-model-len", "16384", "--gpu-memory-utilization", "0.92",
                 "--default-chat-template-kwargs", json.dumps({"enable_thinking": False})],
    },
    # fallback worker for the bulk jobs (KG triples, notes): the 32B projected $31.7 on the L40S (KV-bound), so the
    # handoff's fallback applies. The judge stays qwen (32B). Same family, half the size, much more KV room.
    "qwen14": {
        "repo": "Qwen/Qwen3-14B-FP8", "revision": "9a283b4a5efbc09ce247e0ae5b02b744739e525a",
        "served": "qwen3-14b-fp8", "gpu": "L40S", "key_env": "QWEN_API_KEY",
        "args": ["--max-model-len", "16384", "--gpu-memory-utilization", "0.92",
                 "--default-chat-template-kwargs", json.dumps({"enable_thinking": False})],
    },
    "gptoss": {
        "repo": "openai/gpt-oss-20b", "revision": "6cee5e81ee83917806bbde320786a8fb61efebee",
        "served": "gpt-oss-20b", "gpu": os.environ.get("GPTOSS_GPU", "L4"), "key_env": "GPTOSS_API_KEY",
        "args": ["--max-model-len", "16384", "--gpu-memory-utilization", "0.90"],
    },
}

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
secret = modal.Secret.from_name("mbbs-llm-keys")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")  # Triton (inside vLLM) needs gcc at startup
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub", index_url="https://pypi.org/simple")
    .env({"HF_HOME": f"{MNT}/hf", "VLLM_CACHE_ROOT": f"{MNT}/vllm_cache"})  # compile cache reused across boots
)
# servers only read the pinned weights already on the volume; GPTOSS_GPU travels with the deploy so the container
# logs the GPU it really got the price for
serve_image = image.env({"HF_HUB_OFFLINE": "1", "GPTOSS_GPU": MODELS["gptoss"]["gpu"]})


@app.function(image=image, volumes={MNT: vol}, cpu=4, memory=8192, timeout=3600)
def download(name: str):
    """Pinned weights -> volume. Also reports whether this vLLM knows the flags we pass."""
    from huggingface_hub import snapshot_download
    m = MODELS[name]
    path = Path(snapshot_download(m["repo"], revision=m["revision"]))
    vol.commit()
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    helptext = subprocess.run(["vllm", "serve", "--help=all"], capture_output=True, text=True).stdout
    flags = {f: f in helptext for f in m["args"] if f.startswith("--")}
    print(json.dumps({"model": m["repo"], "revision": m["revision"], "path": str(path), "gb": round(size / 1e9, 2),
                      "vllm": VLLM_VERSION, "flags_known": flags}))


def _usage_path(name: str) -> Path:
    return Path(MNT) / "usage" / name / f"{os.environ.get('MODAL_TASK_ID', 'local')}.json"


def _write_usage(name: str, rec: dict):
    p = _usage_path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec))
    vol.commit()


class _Server:
    """vLLM in a subprocess on port 8000; Modal forwards the web endpoint to it."""
    name = ""

    @modal.enter()
    def boot(self):
        m = MODELS[self.name]
        self.rec = {"model": m["repo"], "revision": m["revision"], "gpu": m["gpu"], "vllm": VLLM_VERSION,
                    "args": m["args"], "start": time.time(), "ready": None, "stop": None}
        _write_usage(self.name, self.rec)

    def _launch(self):
        m = MODELS[self.name]
        cmd = ["vllm", "serve", m["repo"], "--revision", m["revision"], "--served-model-name", m["served"],
               "--host", "0.0.0.0", "--port", "8000", "--api-key", os.environ[m["key_env"]], *m["args"]]
        subprocess.Popen(cmd)
        threading.Thread(target=self._mark_ready, daemon=True).start()

    def _mark_ready(self):
        import urllib.request
        while True:
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
                self.rec["ready"] = time.time()
                _write_usage(self.name, self.rec)
                return
            except Exception:
                time.sleep(3)

    @modal.exit()
    def shutdown(self):
        self.rec["stop"] = time.time()
        _write_usage(self.name, self.rec)


@app.cls(image=serve_image, gpu=MODELS["qwen"]["gpu"], volumes={MNT: vol}, secrets=[secret],
         scaledown_window=SCALEDOWN, timeout=3600, max_containers=1)
@modal.concurrent(max_inputs=64)
class Qwen(_Server):
    name = "qwen"

    @modal.web_server(port=8000, startup_timeout=1500)
    def serve(self):
        self._launch()


@app.cls(image=serve_image, gpu=MODELS["qwen14"]["gpu"], volumes={MNT: vol}, secrets=[secret],
         scaledown_window=SCALEDOWN, timeout=3600, max_containers=1)
@modal.concurrent(max_inputs=128)
class Qwen14(_Server):
    name = "qwen14"

    @modal.web_server(port=8000, startup_timeout=1500)
    def serve(self):
        self._launch()


@app.cls(image=serve_image, gpu=MODELS["gptoss"]["gpu"], volumes={MNT: vol}, secrets=[secret],
         scaledown_window=SCALEDOWN, timeout=3600, max_containers=1)
@modal.concurrent(max_inputs=64)
class GptOss(_Server):
    name = "gptoss"

    @modal.web_server(port=8000, startup_timeout=1500)
    def serve(self):
        self._launch()


# ---------- local CLI ----------

ROOT = Path(__file__).resolve().parent.parent
ENV = ROOT / ".env"


def _set_env(updates: dict):
    lines = [l for l in ENV.read_text().splitlines() if l.split("=", 1)[0] not in updates] if ENV.exists() else []
    lines += [f"{k}={v}" for k, v in updates.items()]
    ENV.write_text("\n".join(lines) + "\n")
    ENV.chmod(0o600)


def urls():
    out = {}
    for name, cls in (("qwen", "Qwen"), ("qwen14", "Qwen14"), ("gptoss", "GptOss")):
        url = modal.Cls.from_name(APP_NAME, cls)().serve.get_web_url()
        out[f"{name.upper()}_BASE_URL"] = url.rstrip("/") + "/v1"
        out[f"{name.upper()}_MODEL"] = MODELS[name]["served"]
    _set_env(out)
    print("written to .env:", ", ".join(f"{k}={v}" for k, v in out.items()))


def usage(since: float = 0.0) -> list[dict]:
    """Per container: boot seconds, alive seconds, GPU $. A container still running counts up to now."""
    v = modal.Volume.from_name(VOL_NAME)
    rows = []
    for name in MODELS:
        try:
            entries = v.listdir(f"usage/{name}")
        except Exception:
            continue
        for e in entries:
            rec = json.loads(b"".join(v.read_file(e.path)))
            if rec["start"] < since:
                continue
            end = rec["stop"] or time.time()
            alive = end - rec["start"]
            rows.append({"model": name, "task": Path(e.path).stem, "gpu": rec["gpu"],
                         "boot_s": round(rec["ready"] - rec["start"]) if rec["ready"] else None,
                         "alive_s": round(alive), "running": rec["stop"] is None,
                         "gpu_usd": round(alive / 3600 * GPU_USD_PER_H[rec["gpu"]], 4), "start": rec["start"]})
    return sorted(rows, key=lambda r: r["start"])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "urls":
        urls()
    elif cmd == "usage":
        rows = usage(float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
        for r in rows:
            print(json.dumps({k: v for k, v in r.items() if k != "start"}))
        print(f"total GPU ${sum(r['gpu_usd'] for r in rows):.3f} over {len(rows)} containers")
    else:
        print(__doc__)
