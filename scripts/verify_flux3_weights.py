"""Verify the exact local components for Klein Base or the distilled pilot."""

import argparse
import hashlib
import os
from pathlib import Path


# LFS object IDs from black-forest-labs/flux-3-image-klein-comfy,
# revision 09192d1abae1e57e1a2fcbc5b701cd1d9e2abd51.
SHARED_WEIGHTS = {
    "text_encoders/qwen3vl_4b_int8_convrot.safetensors":
        "32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c",
    "vae/flux2-vae.safetensors":
        "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
}
EXPECTED = {
    "diffusion_models/flux3-image-klein-base-int8-convrot.safetensors":
        "8949ecfc1bf3871b08be02cf43ec7276a4914e1a86eade6b5eb8f4204426bc92",
    **SHARED_WEIGHTS,
}
DISTILLED_DIT = {
    "diffusion_models/flux3-image-klein-int8-convrot.safetensors":
        "847d8933548afd93df4af2cac2498e70891bf28d9dae06d695f536992e168fe2",
}


def default_models_root():
    return Path(os.environ.get("MODELS_PATH") or Path.home() / "Documents/comfy/ComfyUI/models")


def verify_weights(models_root, *, distilled=False):
    expected_files = {**DISTILLED_DIT, **SHARED_WEIGHTS} if distilled else EXPECTED
    verified = {}
    for relative, expected in expected_files.items():
        path = Path(models_root) / relative
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{path}: SHA-256 {actual}, expected {expected}")
        verified[relative] = actual
    return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, default=default_models_root())
    parser.add_argument("--distilled", action="store_true", help="Verify the legacy ComfyUI pilot weights")
    args = parser.parse_args()
    try:
        for name, digest in verify_weights(args.models_root, distilled=args.distilled).items():
            print(f"{digest}  {name}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
