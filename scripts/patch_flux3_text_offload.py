"""Install the local FLUX 3 text offload option on ai-toolkit 0.14.1."""

import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile


TOOLKIT = Path(__file__).resolve().parents[1] / "vendor" / "ai-toolkit"
MODEL = Path("extensions_built_in/diffusion_models/flux3/flux3.py")
VERSION = "0.14.1"
OPTION = "offload_text_after_encode"
CONTEXT = b'''
        alpha = self.model_config.model_kwargs.get("sample_alpha", None)
        alpha = float(alpha) if alpha is not None else None

        result = pipeline(
'''
OFFLOAD = f'''
        # Qwen is no longer needed after both prompts and their padding are encoded.
        if (
            self.model_config.model_kwargs.get("{OPTION}") is True
            and not self.model_config.layer_offloading
            and self.text_encoder is not None
            and not isinstance(self.text_encoder, FakeTextEncoder)
            and self.text_encoder.device.type == "cuda"
        ):
            self.text_encoder_to("cpu")
            flush()

'''.lstrip("\n").encode()


def require_version(toolkit):
    version_source = (toolkit / "version.py").read_text(encoding="utf-8")
    if not re.search(rf'^VERSION\s*=\s*["\']{re.escape(VERSION)}["\']\s*$', version_source, re.MULTILINE):
        raise ValueError(f"{toolkit}: expected ai-toolkit {VERSION}")


def patch_source(path, edits):
    original = path.read_bytes()
    newline = b"\r\n" if b"\r\n" in original else b"\n"
    source = original
    for old, new in edits:
        old = old.replace(b"\n", newline)
        new = new.replace(b"\n", newline)
        if source.count(new) == 1:
            continue
        if source.count(old) != 1 or new in source:
            raise ValueError(f"{path}: unexpected FLUX 3 generation code")
        source = source.replace(old, new, 1)
    if source == original:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staged = Path(handle.name)
    try:
        staged.write_bytes(source)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def install(toolkit=TOOLKIT):
    require_version(toolkit)
    patch_source(toolkit / MODEL, [(
        CONTEXT,
        CONTEXT.replace(b"        result = pipeline(", OFFLOAD + b"        result = pipeline("),
    )])


if __name__ == "__main__":
    try:
        install()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
