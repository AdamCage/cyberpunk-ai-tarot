"""Start the local Klein Base inference engine, optionally preloading a LoRA."""

import argparse
import os
from pathlib import Path
import secrets
import subprocess
import sys

import yaml

from verify_flux3_weights import default_models_root, verify_weights
from flux3_gpu_session import flux3_gpu_session
from patch_flux3_sequential_cfg import install as install_sequential_cfg
from patch_flux3_text_offload import OPTION, install


ROOT = Path(__file__).resolve().parents[1]
TOOLKIT = ROOT / "vendor/ai-toolkit"
JOB_DIR = ROOT / "output/flux3_engine"


def run_engine(lora):
    model = {
        "arch": "flux3",
        "name_or_path": "black-forest-labs/flux-3-image-klein-base",
        "quantize": True, "qtype": "convrot8",
        "quantize_te": True, "qtype_te": "convrot8",
        "dtype": "bf16", "low_vram": False, "layer_offloading": False,
        "model_kwargs": {OPTION: True},
        "lora_mode": "hook",
    }
    if lora:
        model["loras"] = [{"path": str(lora.resolve(strict=True)), "strength": 1.0}]
    root = default_models_root().resolve()
    verify_weights(root)
    install(TOOLKIT)
    install_sequential_cfg(TOOLKIT)
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    engine = {
        "job_folder": str(JOB_DIR), "output_folder": str(JOB_DIR / "outputs"),
        "host": "127.0.0.1", "port": 8871,
        "token": os.environ.get("FLUX3_ENGINE_TOKEN") or secrets.token_urlsafe(),
        "dtype": "bf16", "default_model": model,
    }
    config = {"job": "extension", "config": {"name": "tarot_flux3_engine", "process": [
        {"type": "InferenceEngine", "device": "cuda:0", "engine": engine}
    ]}}
    path = JOB_DIR / "engine.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    env = dict(os.environ, MODELS_PATH=str(root), VIRTUAL_ENV=sys.prefix, PYTHONUNBUFFERED="1")
    subprocess.run([sys.executable, str(TOOLKIT / "run.py"), str(path)],
                   cwd=TOOLKIT, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lora", type=Path)
    args = parser.parse_args()
    try:
        with flux3_gpu_session():
            run_engine(args.lora)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
