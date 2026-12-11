"""Kaggle batch kernel for B0: frozen-encoder embeddings for every B0 point.

Inputs (private dataset ``lsi-stage-b-b0``, auto-extracted by Kaggle):
  s2_composite.tif   early dry-season Sentinel-2 composite (lsi_vlm.stage_b.chips)
  b0_point_sets.csv  point sets (lsi_vlm.stage_b.points)
  chips.py           the chip cutter, so chips match the local manifest exactly
  BUNDLE_COMMIT      provenance stamp

Outputs in /kaggle/working/out: embeddings_prithvi.npz, embeddings_clay.npz
(point_id -> vector), VERSIONS.txt, encoder notes, ERROR.txt on failure.
No keys are needed: both checkpoints are public. HF_TOKEN from Kaggle Secrets
is used only if present.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "out"
INPUT = Path("/kaggle/input")
BATCH = 16

# Sentinel-2 wavelengths (micrometres) of the six stored bands, in stored order.
S2_WAVES = [0.493, 0.56, 0.665, 0.865, 1.61, 2.19]
CLAY_BAND_KEYS = ["blue", "green", "red", "nir08", "swir16", "swir22"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_input(name: str) -> Path:
    hits = sorted(INPUT.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {INPUT}")
    return hits[0]


def hf_token() -> str | None:
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def load_points_and_chips():
    import numpy as np
    import pandas as pd
    import rasterio

    spec = importlib.util.spec_from_file_location("chips", find_input("chips.py"))
    chips = importlib.util.module_from_spec(spec)
    sys.modules["chips"] = chips
    spec.loader.exec_module(chips)
    pts = pd.read_csv(find_input("b0_point_sets.csv")).drop_duplicates("point_id").reset_index(drop=True)
    arrs = []
    with rasterio.open(find_input("s2_composite.tif")) as src:
        for p in pts.itertuples():
            c = chips.cut_chip(src, p.x, p.y)[: len(chips.BANDS)].astype("float32")
            # Manifest allows >=95% valid; composite nodata is -1. Fill with 0 DN
            # so a few edge holes do not abort the encoder job.
            c[c < 0] = 0.0
            arrs.append(c)
    return pts, np.stack(arrs)  # (N, 6, 224, 224), reflectance x 10000


def batched(n: int):
    for i in range(0, n, BATCH):
        yield slice(i, min(i + BATCH, n))


def embed_prithvi(x, device):
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download

    repo = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M"
    tok = hf_token()
    cfg = json.load(open(hf_hub_download(repo, "config.json", token=tok)))["pretrained_cfg"]
    code = hf_hub_download(repo, "prithvi_mae.py", token=tok)
    ckpt = hf_hub_download(repo, "Prithvi_EO_V2_300M.pt", token=tok)
    spec = importlib.util.spec_from_file_location("prithvi_mae", code)
    pm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pm)

    enc = pm.PrithviViT(
        img_size=cfg["img_size"], patch_size=cfg["patch_size"], num_frames=1,
        in_chans=cfg["in_chans"], embed_dim=cfg["embed_dim"], depth=cfg["depth"],
        num_heads=cfg["num_heads"], mlp_ratio=cfg["mlp_ratio"],
        coords_encoding=cfg["coords_encoding"], coords_scale_learn=cfg["coords_scale_learn"],
    )
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    # As in the model's inference.py: drop fixed sin-cos pos_embed, keep encoder weights.
    enc_state = {k[len("encoder."):]: v for k, v in state.items()
                 if k.startswith("encoder.") and "pos_embed" not in k}
    missing, unexpected = enc.load_state_dict(enc_state, strict=False)
    log(f"Prithvi: missing={[m for m in missing if 'pos_embed' not in m]} unexpected={unexpected}")
    enc.eval().to(device)

    mean = torch.tensor(cfg["mean"]).view(1, -1, 1, 1)
    std = torch.tensor(cfg["std"]).view(1, -1, 1, 1)
    out = []
    with torch.no_grad():
        for sl in batched(len(x)):
            xb = (torch.from_numpy(x[sl]) - mean) / std
            feats = enc.forward_features(xb.to(device))[-1]  # (B, 1 + 196, 1024)
            out.append(feats[:, 1:, :].mean(dim=1).float().cpu().numpy())
    notes = {"repo": repo, "bands": cfg["bands"], "mean": cfg["mean"], "std": cfg["std"],
             "num_frames_used": 1, "coords_encoding": cfg["coords_encoding"],
             "pooling": "mean over patch tokens, cls excluded"}
    return np.concatenate(out), notes


def embed_clay(x, device):
    import numpy as np
    import torch
    import yaml
    from huggingface_hub import hf_hub_download

    from claymodel.module import ClayMAEModule

    tok = hf_token()
    ckpt = hf_hub_download("made-with-clay/Clay", "v1.5/clay-v1.5.ckpt", token=tok)
    meta_path = WORK / "clay_metadata.yaml"
    subprocess.run(["wget", "-q", "-O", str(meta_path),
                    "https://raw.githubusercontent.com/Clay-foundation/model/main/configs/metadata.yaml"],
                   check=True)
    meta = yaml.safe_load(open(meta_path))["sentinel-2-l2a"]
    # Architecture hyperparameters come from the checkpoint; override only what
    # inference needs (no masking, no shuffling, local metadata path).
    module = ClayMAEModule.load_from_checkpoint(
        ckpt, map_location="cpu", metadata_path=str(meta_path), mask_ratio=0.0, shuffle=False,
    )
    encoder = module.model.encoder
    encoder.mask_ratio = 0.0
    encoder.eval().to(device)
    mean = torch.tensor([meta["bands"]["mean"][k] for k in CLAY_BAND_KEYS]).view(1, -1, 1, 1)
    std = torch.tensor([meta["bands"]["std"][k] for k in CLAY_BAND_KEYS]).view(1, -1, 1, 1)
    waves = torch.tensor(S2_WAVES, device=device)
    out = []
    with torch.no_grad():
        for sl in batched(len(x)):
            xb = ((torch.from_numpy(x[sl]) - mean) / std).to(device)
            b = xb.shape[0]
            cube = {"pixels": xb, "time": torch.zeros(b, 4, device=device),
                    "latlon": torch.zeros(b, 4, device=device),
                    "gsd": torch.tensor(30.0, device=device), "waves": waves}
            encoded, *_ = encoder(cube)  # (B, 1 + L, D)
            out.append(encoded[:, 1:, :].mean(dim=1).float().cpu().numpy())
    notes = {"checkpoint": "made-with-clay/Clay v1.5", "band_keys": CLAY_BAND_KEYS,
             "waves_um": S2_WAVES, "gsd_m": 30.0, "time_latlon": "zeros (not used)",
             "pooling": "mean over patch tokens, cls excluded"}
    return np.concatenate(out), notes


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi"], check=False)
    commit = find_input("BUNDLE_COMMIT").read_text().strip()
    log(f"Bundle: {commit}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rasterio", "huggingface_hub",
                    "einops", "timm",
                    "git+https://github.com/Clay-foundation/model.git"], check=True)
    import numpy as np
    import torch

    versions = {"torch": torch.__version__, "cuda": torch.version.cuda, "bundle": commit}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pts, x = load_points_and_chips()
    log(f"{len(pts)} unique points, chips {x.shape}, device {device}")

    status = {}
    for name, fn in (("prithvi", embed_prithvi), ("clay", embed_clay)):
        t0 = time.time()
        try:
            emb, notes = fn(x, device)
            np.savez_compressed(OUT / f"embeddings_{name}.npz", point_id=pts.point_id.to_numpy(),
                                embedding=emb.astype("float32"))
            (OUT / f"encoder_{name}.json").write_text(json.dumps(notes, indent=2))
            status[name] = {"ok": True, "shape": list(emb.shape), "seconds": round(time.time() - t0)}
        except Exception as exc:  # keep the other encoder's result
            import traceback

            (OUT / f"ERROR_{name}.txt").write_text(traceback.format_exc())
            status[name] = {"ok": False, "error": str(exc)[:300]}
        log(f"{name}: {status[name]}")
        if device == "cuda":
            torch.cuda.empty_cache()
    (OUT / "VERSIONS.txt").write_text(json.dumps(versions, indent=2))
    (OUT / "STATUS.json").write_text(json.dumps(status, indent=2))
    return 0 if all(s["ok"] for s in status.values()) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback

        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "ERROR.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        sys.exit(1)
