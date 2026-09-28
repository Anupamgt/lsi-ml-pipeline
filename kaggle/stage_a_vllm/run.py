"""Kaggle batch kernel: serve Qwen2.5-VL-7B with vLLM on T4x2 and run Stage A.

Runs entirely inside the kernel: no tunnel, no public endpoint, no API key
(vLLM listens on 127.0.0.1 only). Inputs come from the private dataset
``lsi-vlm-bundle`` (a tarball of the committed feature/vlm tree plus the
stack GeoTIFF). Results are written to /kaggle/working/out for
``kaggle kernels output``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
VLLM_PIN = "vllm==0.10.2"
TRANSFORMERS_PIN = "transformers==4.56.2"
PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}/v1"
SERVER_READY_TIMEOUT_S = 40 * 60

# Experiment knobs (edit per run). RESPONSE_FORMAT: "score" (v1) or
# "probability" (evidence-first calibrated p). ABLATIONS: None = all in config.
RESPONSE_FORMAT = "probability"
ABLATIONS: list[str] | None = ["no_lsi_numbers", "no_lsi_image_only"]

WORK = Path("/kaggle/working")
REPO = WORK / "repo"
OUT = WORK / "out"
INPUT = Path("/kaggle/input")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], **kw) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True, **kw)


def unpack_bundle() -> None:
    tars = sorted(INPUT.rglob("lsi_vlm_bundle.tar.gz"))
    if tars:
        log(f"Extracting {tars[0]}")
        with tarfile.open(tars[0]) as tf:
            tf.extractall(REPO)
        return
    # Kaggle auto-extracts archives; the bundle root is where BUNDLE_COMMIT sits.
    roots = sorted(p.parent for p in INPUT.rglob("BUNDLE_COMMIT"))
    if not roots:
        raise FileNotFoundError(f"No bundle found under {INPUT}")
    log(f"Copying extracted bundle from {roots[0]}")
    shutil.copytree(roots[0], REPO, dirs_exist_ok=True)
    for required in ("lsi_vlm/__init__.py", "configs/vlm_stage_a.yaml",
                     "outputs_vlm/aizawl_stack.tif", "final_maps/Slope_FINAL.tif"):
        if not (REPO / required).exists():
            raise FileNotFoundError(f"Bundle is missing {required}")


def install_deps() -> None:
    run([
        # Kaggle's newer transformers rewrites Qwen2.5-VL rope_scaling into a form
        # vLLM 0.10.2 rejects ("rope_type=default" vs "type=mrope"); pin a
        # contemporaneous release.
        sys.executable, "-m", "pip", "install", "-q", VLLM_PIN, TRANSFORMERS_PIN,
        "pystac-client>=0.7", "planetary-computer>=1.0", "httpx>=0.27",
        "openai>=1.40", "rasterio>=1.3", "geopandas>=0.14", "pyyaml>=6.0",
        "Pillow>=10.0", "rich>=13.0",
    ])


def write_kaggle_config() -> Path:
    import yaml

    src = REPO / "configs" / "vlm_stage_a.yaml"
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    cfg["model"].update({
        "backend": "vllm",
        "name": MODEL,
        "vllm_base_url": BASE_URL,
        "dtype": "half",
        "gpu": "T4x2-16GB (tensor-parallel 2)",
    })
    cfg.setdefault("prompt", {})["response_format"] = RESPONSE_FORMAT
    if ABLATIONS is not None:
        cfg["eval"]["ablations"] = [
            a for a in cfg["eval"]["ablations"] if a["name"] in ABLATIONS
        ]
    log(f"response_format={RESPONSE_FORMAT} ablations="
        f"{[a['name'] for a in cfg['eval']['ablations']]}")
    dst = REPO / "configs" / "vlm_stage_a_kaggle.yaml"
    dst.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return dst


def start_server() -> subprocess.Popen:
    server_log = open(OUT / "vllm_server.log", "w", encoding="utf-8")
    cmd = [
        "vllm", "serve", MODEL,
        "--served-model-name", MODEL,
        "--host", "127.0.0.1", "--port", str(PORT),
        "--dtype", "half",               # T4 has no bf16
        "--tensor-parallel-size", "2",
        "--max-model-len", "8192",
        "--limit-mm-per-prompt", '{"image":2}',
        "--gpu-memory-utilization", "0.90",
        "--enforce-eager",               # avoid CUDA-graph memory spikes on T4
        "--seed", "1",
    ]
    log("$ " + " ".join(cmd))
    return subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT)


def wait_ready(proc: subprocess.Popen) -> None:
    t0 = time.time()
    while time.time() - t0 < SERVER_READY_TIMEOUT_S:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited early (code {proc.returncode}); see vllm_server.log")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/models", timeout=5) as r:
                ids = [m["id"] for m in json.load(r)["data"]]
            if MODEL in ids:
                log(f"vLLM ready after {time.time() - t0:.0f}s: {ids}")
                return
        except Exception:
            pass
        time.sleep(15)
    raise TimeoutError("vLLM did not become ready in time")


def collect_outputs() -> None:
    src = REPO / "outputs_vlm"
    for name in ("stage_a_results.md", "stage_a_results.json", "stage_a_examples.md"):
        if (src / name).exists():
            shutil.copy2(src / name, OUT / name)
    if (src / "cache").exists():
        shutil.copytree(src / "cache", OUT / "cache", dirs_exist_ok=True)
    if (src / "tiles").exists():
        shutil.make_archive(str(OUT / "tiles"), "zip", src / "tiles")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    run(["nvidia-smi"])
    unpack_bundle()
    log("Bundle commit: " + (REPO / "BUNDLE_COMMIT").read_text().strip()
        if (REPO / "BUNDLE_COMMIT").exists() else "Bundle commit: unknown")
    install_deps()
    versions = subprocess.run(
        [sys.executable, "-c", "import vllm, transformers, torch; "
         "print(f'vllm {vllm.__version__} | transformers {transformers.__version__} | torch {torch.__version__}')"],
        capture_output=True, text=True,
    )
    log(versions.stdout.strip() or versions.stderr.strip())
    (OUT / "VERSIONS.txt").write_text(versions.stdout, encoding="utf-8")
    cfg_path = write_kaggle_config()
    proc = start_server()
    code = 1
    try:
        wait_ready(proc)
        eval_log = open(OUT / "stage_a_eval.log", "w", encoding="utf-8")
        cmd = [
            sys.executable, "-m", "lsi_vlm.eval_stage_a",
            "--config", str(cfg_path.relative_to(REPO)),
            "--backend", "vllm", "--vllm-url", BASE_URL,
        ]
        log("$ " + " ".join(cmd))
        code = subprocess.run(cmd, cwd=REPO, stdout=eval_log, stderr=subprocess.STDOUT).returncode
        log(f"Stage A eval exit code: {code}")
    finally:
        collect_outputs()
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
    (OUT / "EXIT_CODE").write_text(str(code))
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback

        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "ERROR.txt").write_text(traceback.format_exc(), encoding="utf-8")
        traceback.print_exc()
        sys.exit(1)
