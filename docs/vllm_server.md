# Stage A vLLM server (Kaggle / Colab)

The laptop is Windows with a 4 GB RTX 3050 and no WSL, so vLLM cannot run
locally. Serve Qwen2.5-VL on a Colab or Kaggle GPU and expose the
OpenAI-compatible API over a tunnel. This repo is a **client only**.

## Canonical start: Colab notebook

**Use this notebook to start the server:**
[https://colab.research.google.com/drive/1UQ5OEqQoAy1L1kwEu0e1JkyZ-Rl-qk8V](https://colab.research.google.com/drive/1UQ5OEqQoAy1L1kwEu0e1JkyZ-Rl-qk8V)

That file needs a Google login, so this repo does not describe its cells.
Whatever is in the notebook, it **must**:

1. `pip install` a **pinned** vLLM that supports Qwen2.5-VL (see pin below).
2. Load the **model that fits the GPU** (table below).
3. Start `vllm serve` with **`--api-key`** (the cloudflared URL is public).
4. Open a **cloudflared** quick tunnel to port 8000 and print the URL.
5. Read **`HF_TOKEN` from Colab secrets** into the environment (never hard-code).

Copy the printed `https://….trycloudflare.com` URL into the client as
`--vllm-url https://….trycloudflare.com/v1`. **Never commit a tunnel URL.**

The copy-paste cells below are the **reference / fallback** if the notebook
is unavailable.

## Pinned vLLM and `--limit-mm-per-prompt`

Pin:

```text
pip install "vllm==0.10.2"
```

Qwen2.5-VL is supported in this line. Official vLLM docs (Qwen2.5-VL recipe
and the 0.19.x CLI) take `--limit-mm-per-prompt` as a **JSON object with a
quoted key**:

```text
--limit-mm-per-prompt '{"image":2}'
```

`{image:2}` is **not** valid JSON and will fail to parse. Stage A sends up
to two images (composite + satellite), so `"image": 2` is the right cap.
Equivalent and also documented: `'{"image":2,"video":0}'`.

## GPU → model

| GPU | Model | dtype |
|---|---|---|
| L4 24 GB (Colab) | `Qwen/Qwen2.5-VL-7B-Instruct` | bf16 (`--dtype auto` or `bfloat16`) |
| T4 16 GB (Kaggle / Colab) | `Qwen/Qwen2.5-VL-3B-Instruct` or 7B-AWQ | T4 has **no bf16** — use `--dtype half` |

The `--served-model-name` / loaded id **must** match `model.name` in
`configs/vlm_stage_a.yaml`.

## Fallback cells (if not using the Colab notebook)

```python
# Cell: install (pin)
%pip install -q "vllm==0.10.2"
```

```python
# Cell: secrets — HF_TOKEN from Colab/Kaggle secrets store, never hard-code
import os
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception:
    pass  # Kaggle: os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN") or userdata.get("HF_TOKEN")
assert os.environ.get("HF_TOKEN"), "Set HF_TOKEN in the notebook secrets UI"
assert os.environ.get("VLLM_API_KEY"), "Set VLLM_API_KEY (any string) in secrets; required when tunnelled"
```

```bash
# Cell: serve (L4 7B). Stage A needs 2 images.
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --dtype auto \
  --max-model-len 8192 \
  --limit-mm-per-prompt '{"image":2}' \
  --gpu-memory-utilization 0.90 \
  --api-key "$VLLM_API_KEY" \
  --port 8000
```

T4 16 GB variant:

```bash
vllm serve Qwen/Qwen2.5-VL-3B-Instruct \
  --dtype half \
  --max-model-len 8192 \
  --limit-mm-per-prompt '{"image":2}' \
  --gpu-memory-utilization 0.90 \
  --api-key "$VLLM_API_KEY" \
  --port 8000
```

```bash
# Cell: tunnel (always pair with --api-key)
cloudflared tunnel --url http://localhost:8000
# print the https://….trycloudflare.com URL
```

## Client (Windows laptop)

```text
set VLLM_API_KEY=<same key as the server>
python -m lsi_vlm.eval_stage_a --config configs/vlm_stage_a.yaml --backend vllm --vllm-url https://<tunnel>/v1
```

URL resolution: `--vllm-url` > env `VLLM_BASE_URL` > `model.vllm_base_url`.
An unreachable URL or a missing model id exits non-zero (no mock fallback).
