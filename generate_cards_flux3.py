# /// script
# requires-python = ">=3.11"
# dependencies = ["python-dotenv", "requests", "pillow"]
# ///
"""
Generate tarot art via ComfyUI FLUX 3 Klein.

Multi-ref mode reads an approved brief whose full_caption is the prompt. This
script does not rewrite that brief, does not load the Qwen3.5 9B prompt
upsampler, and does not fall back to FLUX.1.

Deck mode (--deck) uses the local AI Toolkit inference engine with one
Rider-Waite scan of the same position and an edit LoRA. Live generation
requires an approved deck brief and writes its revision candidate.

  uv run generate_cards_flux3.py --brief scripts/fixtures/flux3_brief_dry.json --dry-run
  uv run generate_cards_flux3.py --self-check
  uv run generate_cards_flux3.py --style-sample --card-id TarotCard_02_TheMagician \
      --brief pipeline/briefs/style_lora/r1.json --seed 42 --lora path/to/lora.safetensors
  uv run generate_cards_flux3.py --deck --preset high --seed 42 \
      --brief pipeline/briefs/cups_01/r0.json --lora path/to/lora.safetensors

The endpoint is http://127.0.0.1:8871. Set FLUX3_ENGINE_TOKEN to its token.
Verify the Base weights with scripts/verify_flux3_weights.py and start
scripts/run_flux3_engine.py. The low preset retains offline seed planning.
Style sampling requires generate and approve_spec for e2_pilot/style_lora.
It writes rN.png and run.json in data/generated/candidates/e2_pilot/style_lora.
The critic reviews that PNG. Deck generation checks the latest style approval,
the reviewed PNG hash, and the same LoRA hash and strength.

ComfyUI multi-ref defaults for RTX 4080 16 GB:
  diffusion  flux3-image-klein-int8-convrot.safetensors
             16 steps, KSampler cfg 1
  --base     flux3-image-klein-base-int8-convrot.safetensors
             50 steps, KSampler cfg 3.5
  text       qwen3vl_4b_int8_convrot.safetensors via CLIPLoader type flux3
  vae        flux2-vae.safetensors

ComfyUI 0.41+ node class types (API graph in workflows/flux3_multiref.json):
  UNETLoader, CLIPLoader, VAELoader, Flux3LayoutPrompt, CLIPTextEncode,
  LoadImage, ReferenceMultiLatent, EmptyFlux2LatentImage, KSampler,
  VAEDecode, SaveImage.

The graph follows the official FLUX 3 Image Klein edit prompt: reference slots
are ReferenceMultiLatent inputs images.image0 .. images.image3, the caption is
Flux3LayoutPrompt (empty element, so no layout table is appended), and that
string is linked into CLIPTextEncode. The Qwen3.5 upsampler branch is omitted,
which is the documented "send the layout prompt to the model as written" path.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import struct
import sys
import tempfile
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).parent
WORKFLOW_PATH = ROOT / "workflows" / "flux3_multiref.json"
WORKFLOW_REL = "workflows/flux3_multiref.json"
FIXTURE_PATH = ROOT / "scripts" / "fixtures" / "flux3_brief_dry.json"
ORIGINALS_DIR = ROOT / "data" / "originals"
APPROVED_DIR = ROOT / "data" / "approved-cards"
CANDIDATES_DIR = ROOT / "data" / "generated" / "candidates"

# INT8 convrot only. NVFP4 and BF16 are refused even if an env var names them.
DISTILLED_UNET = "flux3-image-klein-int8-convrot.safetensors"
BASE_UNET = "flux3-image-klein-base-int8-convrot.safetensors"
CLIP_NAME = "qwen3vl_4b_int8_convrot.safetensors"
VAE_NAME = "flux2-vae.safetensors"

DISTILLED_STEPS = 16
DISTILLED_CFG = 1.0
BASE_STEPS = 50
BASE_CFG = 3.5
ENGINE_MODEL = "black-forest-labs/flux-3-image-klein-base"
ENGINE_URL = "http://127.0.0.1:8871"
ENGINE_CFG = 4.0

# Portrait 1:2 canvas, multiple of 16, about 1.2 MP. Reference images are
# resized to 1 MP inside ReferenceMultiLatent, the Klein template's dial.
CANVAS_WIDTH = 768
CANVAS_HEIGHT = 1536
REF_MEGAPIXELS = 1.0

# Deck sweep. 320 and 640 are multiples of 16. Eight steps is the short length
# that stays above the 4-step noise this FLUX path produced. High reuses the
# base checkpoint's full step count and the 768x1536 canvas above.
DECK_LOW_WIDTH = 320
DECK_LOW_HEIGHT = 640
DECK_LOW_STEPS = 8
DECK_LOW_COUNT = 10
DECK_HIGH_WIDTH = CANVAS_WIDTH
DECK_HIGH_HEIGHT = CANVAS_HEIGHT
# Match the canvas and sampling schedule used to evaluate the trained LoRA.
INK_WIDTH, INK_HEIGHT, INK_STEPS = 512, 1024, 20
DECK_MAX_ITERATION = 20
CLASSIC_DIR = ROOT / "data" / "classic"
DECK_INDEX_PATH = ROOT / "data" / "deck.jsonl"

IMAGE_EXTS = {".png", ".webp", ".jpg", ".jpeg"}

# Official reference stems: majors (TarotCard_*), Phantom Liberty kings
# (Tarot_23..26), and the 2.5 murals Tarot_27_QueenOfSwords_CP207725 through
# Tarot_38_PageOfPentacles_CP207725. Middle titles of 28..37 are not pinned;
# the number range and the CP207725 suffix are.
OFFICIAL_STEM = re.compile(
    r"^(?:TarotCard_.+|Tarot_2[3-6]_.+|Tarot_(?:2[7-9]|3[0-8])_.+_CP207725)$"
)

RETIRED_IDS = frozenset(
    {
        "cups_page",
        "cups_knight",
        "cups_queen",
        "swords_page",
        "swords_knight",
        "swords_queen",
        "wands_page",
        "wands_knight",
        "wands_queen",
        "pentacles_page",
        "pentacles_knight",
        "pentacles_queen",
    }
)

# Titles the script requires. A missing title fails --self-check with this list.
EXPECTED_TITLES: tuple[tuple[str, str], ...] = (
    ("Load Diffusion Model", "UNETLoader"),
    ("Load CLIP", "CLIPLoader"),
    ("Load VAE", "VAELoader"),
    ("FLUX 3 Image Layout Prompt", "Flux3LayoutPrompt"),
    ("Positive Prompt", "CLIPTextEncode"),
    ("Negative Prompt", "CLIPTextEncode"),
    ("Reference Image 0", "LoadImage"),
    ("Reference Image 1", "LoadImage"),
    ("Reference Image 2", "LoadImage"),
    ("Reference Image 3", "LoadImage"),
    ("Set Reference Multi Latent", "ReferenceMultiLatent"),
    ("Empty Flux 2 Latent", "EmptyFlux2LatentImage"),
    ("KSampler", "KSampler"),
    ("VAE Decode", "VAEDecode"),
    ("Save Image", "SaveImage"),
)

ALLOWED_CLASS_TYPES = {class_type for _, class_type in EXPECTED_TITLES}
FORBIDDEN_SNIPPETS = (
    "nvfp4",
    "qwen3.5",
    "prompt_upsampler",
    "flux1-dev",
    "clip_l.safetensors",
    "t5xxl",
    "cliptextencodeflux",
    "dualcliploader",
    "textgenerate",
)

SAFE_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class GenerationExit(SystemExit):
    def __init__(self, messages: list[str]):
        super().__init__(1)
        self.reason = "\n".join(messages)


class EngineRequestPending(GenerationExit):
    """No definitive generation failure was observed."""


def engine_pending(message: str) -> None:
    print(f"[ERROR] {message}", file=sys.stderr)
    raise EngineRequestPending([message])


def die(messages: str | list[str]) -> None:
    if isinstance(messages, str):
        messages = [messages]
    for message in messages:
        print(f"[ERROR] {message}", file=sys.stderr)
    raise GenerationExit(messages)


def requests_module():
    try:
        import requests
    except ImportError:
        die(
            "The requests package is required to reach the inference service. "
            "Retry with: uv run generate_cards_flux3.py"
        )
    return requests


def name_refusal(chosen: str, allowed: str, label: str) -> str | None:
    if chosen == allowed:
        return None
    return (
        f"{label} must be {allowed} for the RTX 4080 16 GB INT8 path. "
        f"Got {chosen!r}. NVFP4, BF16, and the Qwen3.5 9B prompt upsampler are not used."
    )


def locked_name(env_key: str, allowed: str, label: str) -> str:
    raw = os.environ.get(env_key, "").strip()
    chosen = raw or allowed
    refusal = name_refusal(chosen, allowed, label)
    if refusal:
        die(f"{refusal} ({env_key})")
    return chosen


def bare_stem(value: str) -> str:
    name = Path(value).name
    if Path(name).suffix.lower() in IMAGE_EXTS:
        return Path(name).stem
    return name


def is_retired(value: str) -> bool:
    return bare_stem(value).casefold() in RETIRED_IDS


def is_official_stem(stem: str) -> bool:
    return OFFICIAL_STEM.fullmatch(stem) is not None


def is_path_ref(value: str) -> bool:
    if value.startswith(("/", "\\")):
        return True
    if "/" in value or "\\" in value:
        return True
    return len(value) >= 3 and value[1] == ":"


def inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def find_stem(directory: Path, stem: str) -> Path | None:
    if not directory.is_dir():
        return None
    for ext in IMAGE_EXTS:
        candidate = directory / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    return None


def load_json(path: Path) -> object:
    if not path.is_file():
        die(f"File not found: {path}")
    try:
        with path.open(encoding="utf-8-sig") as handle:
            return json.load(handle)
    except json.JSONDecodeError as exc:
        die(f"Invalid JSON in {path}: {exc}")
    raise AssertionError("unreachable")


def brief_errors(brief: object, *, deck: bool = False) -> list[str]:
    if not isinstance(brief, dict):
        return ["Brief must be a JSON object."]
    errors: list[str] = []
    required = (
        "card_id",
        "revision",
        "stage",
        "scene",
        "objects",
        "palette",
        "references",
        "negatives",
        "full_caption",
    )
    missing = [key for key in required if key not in brief]
    if missing:
        errors.append("Brief is missing fields: " + ", ".join(missing))
        return errors

    card_id = brief["card_id"]
    stage = brief["stage"]
    if not isinstance(card_id, str) or SAFE_SEGMENT.fullmatch(card_id) is None:
        errors.append(f"card_id must be a safe path segment, got {card_id!r}.")
    elif is_retired(card_id):
        errors.append(f"card_id is a retired generation id: {card_id}")
    if not isinstance(stage, str) or SAFE_SEGMENT.fullmatch(stage) is None:
        errors.append(f"stage must be a safe path segment, got {stage!r}.")

    revision = brief["revision"]
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        errors.append(f"revision must be an integer >= 0, got {revision!r}.")

    if not isinstance(brief["scene"], str) or not brief["scene"].strip():
        errors.append("scene must be a non-empty string.")
    palette = brief["palette"]
    if isinstance(palette, str):
        if not palette.strip():
            errors.append("palette must be a non-empty string.")
    elif isinstance(palette, list):
        if not palette or not all(isinstance(item, str) and item.strip() for item in palette):
            errors.append("palette must be a non-empty list of strings.")
    else:
        errors.append("palette must be a non-empty string or a list of strings.")
    if not isinstance(brief["full_caption"], str) or not brief["full_caption"].strip():
        errors.append("full_caption must be a non-empty string.")

    negatives = brief["negatives"]
    if isinstance(negatives, str):
        pass
    elif isinstance(negatives, list):
        if not all(isinstance(item, str) for item in negatives):
            errors.append("negatives list must contain only strings.")
    else:
        errors.append("negatives must be a string or a list of strings.")

    objects = brief["objects"]
    if not isinstance(objects, list) or not objects:
        errors.append("objects must be a non-empty list.")
    else:
        for index, obj in enumerate(objects):
            if not isinstance(obj, dict):
                errors.append(f"objects[{index}] must be an object.")
                continue
            for key in ("name", "count", "placement"):
                if key not in obj:
                    errors.append(f"objects[{index}] missing {key}.")
            name = obj.get("name")
            if "name" in obj and (not isinstance(name, str) or not name.strip()):
                errors.append(f"objects[{index}].name must be a non-empty string.")
            count = obj.get("count")
            if "count" in obj and (
                isinstance(count, bool) or not isinstance(count, int) or count < 0
            ):
                errors.append(f"objects[{index}].count must be an integer >= 0.")
            placement = obj.get("placement")
            if "placement" in obj and (not isinstance(placement, str) or not placement.strip()):
                errors.append(f"objects[{index}].placement must be a non-empty string.")

    references = brief["references"]
    if not isinstance(references, list) or not all(isinstance(item, str) for item in references):
        errors.append("references must be a list of strings.")
    elif deck and len(references) != 1:
        errors.append(f"references must list exactly one classic scan, got {len(references)}.")
    elif not deck and len(references) not in (3, 4):
        errors.append(f"references must list 3 or 4 images, got {len(references)}.")
    return errors


def matches_revision(document: object, brief: dict) -> bool:
    return (
        isinstance(document, dict)
        and type(document.get("revision")) is int
        and all(document.get(key) == brief[key] for key in ("stage", "card_id", "revision"))
    )


def require_generation_approval(brief_path: Path, brief: dict) -> dict:
    stage, card_id, revision = (brief[key] for key in ("stage", "card_id", "revision"))
    pipeline = ROOT / "pipeline"
    state = load_json(pipeline / "state.json")
    if not matches_revision(state, brief) or state.get("blocked") is not False or state.get("phase") != "generate":
        die(f"Queue does not authorize generation for {stage}/{card_id}/r{revision}.")
    revision_file = f"r{revision}.json"
    expected_brief = pipeline / "briefs" / card_id / revision_file
    if brief_path.resolve() != expected_brief.resolve():
        die(f"Live generation requires the approved brief at {display_path(expected_brief)}.")
    if load_json(expected_brief) != brief:
        die("The approved brief changed while preparing generation.")
    verdict_path = pipeline / "verdicts" / card_id / revision_file
    verdict = load_json(verdict_path)
    if not (
        matches_revision(verdict, brief)
        and verdict.get("decision") == "approve_spec"
        and verdict.get("hard_fails") == []
        and verdict.get("deltas") == []
    ):
        die(f"Generation requires a matching approve_spec in {display_path(verdict_path)}.")
    candidate = CANDIDATES_DIR / stage / card_id / f"r{revision}.png"
    if candidate.exists():
        die(f"Candidate already exists at {display_path(candidate)}.")
    return state


def atomic_json(path: Path, data: dict) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def record_generation_result(
    brief_path: Path, brief: dict, model: str, seed: int, failure: str
) -> None:
    from scripts.apply_tarot_verdict import lock_state

    state_path = ROOT / "pipeline" / "state.json"
    with state_path.with_suffix(".lock").open("a+b") as lock:
        lock_state(lock)
        try:
            state = require_generation_approval(brief_path, brief)
        except GenerationExit:
            # A late failure cannot overwrite the result of a different attempt or revision.
            return
        directory = CANDIDATES_DIR / brief["stage"] / brief["card_id"]
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(directory / "run.json", {
            "card_id": brief["card_id"],
            "stage": brief["stage"],
            "revision": brief["revision"],
            "brief": display_path(brief_path),
            "model": model,
            "seed": seed,
            "references": brief["references"],
            "image": f"r{brief['revision']}.png",
            "error": failure,
        })
        state["last_error"] = failure
        atomic_json(state_path, state)


@contextmanager
def generation_attempt(brief_path: Path, brief: dict, model: str, seed: int):
    try:
        yield
    except EngineRequestPending:
        raise
    except (GenerationExit, OSError) as exc:
        reason = exc.reason if isinstance(exc, GenerationExit) else str(exc)
        folded = reason.casefold()
        if "out of memory" in folded or "outofmemoryerror" in folded:
            prefix = "oom"
        elif "comfyui is not reachable" in folded:
            prefix = "comfyui_dead"
        elif "inference engine request failed" in folded:
            prefix = "inference_engine_error"
        else:
            prefix = "generation_failed"
        try:
            record_generation_result(brief_path, brief, model, seed, f"{prefix}: {reason}")
        except OSError as write_error:
            print(f"[ERROR] Could not record generation failure: {write_error}", file=sys.stderr)
        if isinstance(exc, GenerationExit):
            raise
        die(reason)


def require_style_approval() -> Path:
    directory = ROOT / "pipeline" / "verdicts" / "style_lora"
    revisions = {
        int(match[1]): path
        for path in directory.glob("r*.json")
        if (match := re.fullmatch(r"r(0|[1-9][0-9]*)\.json", path.name))
    }
    if not revisions:
        die("Deck generation requires an approved style_lora sample.")
    revision = max(revisions)
    path = revisions[revision]
    verdict = load_json(path)
    weights = {"style": 35, "symbolism": 25, "composition": 15, "expression": 15, "consistency": 10}
    scores = verdict.get("scores") if isinstance(verdict, dict) else None
    weighted = verdict.get("weighted") if isinstance(verdict, dict) else None
    if not (
        isinstance(verdict, dict)
        and verdict.get("card_id") == "style_lora"
        and verdict.get("stage") == "e2_pilot"
        and type(verdict.get("revision")) is int
        and verdict["revision"] == revision
        and verdict.get("decision") == "approve"
        and verdict.get("hard_fails") == []
        and verdict.get("deltas") == []
        and isinstance(scores, dict)
        and scores.keys() == weights.keys()
        and all(type(value) in (int, float) and 0 <= value <= 10 for value in scores.values())
        and type(weighted) in (int, float)
        and 85 <= weighted <= 100
        and math.isclose(weighted, sum(scores[axis] / 10 * weight for axis, weight in weights.items()))
    ):
        die(f"Deck generation requires a valid style_lora approve in {display_path(path)}.")
    return path


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require_approved_checkpoint(style_verdict: Path, lora_path: Path, strength: float) -> str:
    verdict = load_json(style_verdict)
    sample_dir = CANDIDATES_DIR / verdict["stage"] / "style_lora"
    revision = verdict["revision"]
    sample = sample_dir / f"r{revision}.png"
    receipt_path = sample_dir / "run.json"
    receipt = load_json(receipt_path)
    if not (
        matches_revision(receipt, verdict)
        and "error" in receipt
        and receipt["error"] is None
        and receipt.get("image") == sample.name
        and receipt.get("model") == ENGINE_MODEL
        and type(receipt.get("lora_scale")) in (int, float)
        and receipt.get("lora_scale") == strength
        and sample.is_file()
        and receipt.get("image_sha256") == file_sha256(sample)
        and receipt.get("lora_sha256") == file_sha256(lora_path)
    ):
        die(f"LoRA and style sample do not match {display_path(receipt_path)}.")
    return receipt["lora_sha256"]


def negatives_text(value: str | list[str]) -> str:
    if isinstance(value, str):
        return value
    return "\n".join(value)


def resolve_references(references: list[str]) -> tuple[list[Path], list[str]]:
    """Return resolved image paths in brief order, plus errors. Does not drop entries."""
    errors: list[str] = []
    paths: list[Path] = []
    for ref in references:
        if not ref.strip():
            errors.append("references must be non-empty strings.")
            continue
        if is_retired(ref):
            errors.append(f"reference uses a retired generation id: {bare_stem(ref)}")
            continue
        if is_path_ref(ref):
            raw = Path(ref)
            path = raw if raw.is_absolute() else ROOT / raw
            resolved = path.resolve()
            in_originals = inside(resolved, ORIGINALS_DIR)
            in_approved = inside(resolved, APPROVED_DIR)
            if not in_originals and not in_approved:
                errors.append(
                    "reference path is outside data/originals and data/approved-cards: "
                    f"{ref}"
                )
                continue
            if not resolved.is_file():
                errors.append(f"reference file not found: {ref}")
                continue
            if resolved.suffix.lower() not in IMAGE_EXTS:
                errors.append(f"reference is not an image file: {ref}")
                continue
            if is_retired(resolved.name):
                errors.append(f"reference uses a retired generation id: {resolved.stem}")
                continue
            if in_originals and not is_official_stem(resolved.stem):
                errors.append(
                    "reference in data/originals is not an official stem "
                    f"(TarotCard_*, Tarot_23..26, Tarot_27..38_*_CP207725): {ref}"
                )
                continue
            paths.append(resolved)
            continue

        stem = bare_stem(ref)
        original = find_stem(ORIGINALS_DIR, stem)
        approved = find_stem(APPROVED_DIR, stem)
        if is_official_stem(stem):
            found = original or approved
            if found is None:
                errors.append(
                    "official reference file not found in data/originals "
                    f"or data/approved-cards: {stem}"
                )
                continue
            paths.append(found)
            continue
        if approved is not None:
            paths.append(approved)
            continue
        if original is not None:
            errors.append(
                "reference stem is in data/originals but is not an official stem "
                f"(TarotCard_*, Tarot_23..26, Tarot_27..38_*_CP207725): {stem}"
            )
            continue
        errors.append(
            "reference stem is not an official original and was not found in "
            f"data/approved-cards: {stem}"
        )
    return paths, errors


def seed_for(stage: str, card_id: str, revision: int) -> int:
    payload = f"{stage}\0{card_id}\0{revision}".encode()
    value = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
    return value or 1


def load_workflow() -> dict:
    data = load_json(WORKFLOW_PATH)
    if not isinstance(data, dict) or "nodes" in data or "links" in data:
        die(
            f"{WORKFLOW_REL} must be a ComfyUI API graph (node id -> class_type), "
            "not a FLUX.1 UI workflow."
        )
    return data


def node_title(node: object) -> str:
    if not isinstance(node, dict):
        return ""
    meta = node.get("_meta") or {}
    if not isinstance(meta, dict):
        return ""
    title = meta.get("title")
    return title if isinstance(title, str) else ""


def index_titles(workflow: dict) -> tuple[dict[str, tuple[str, dict]], list[str]]:
    found: dict[str, tuple[str, dict]] = {}
    errors: list[str] = []
    for node_id, node in workflow.items():
        if not isinstance(node, dict) or "class_type" not in node:
            errors.append(f"Node {node_id} is not a ComfyUI node.")
            continue
        class_type = node.get("class_type")
        if class_type not in ALLOWED_CLASS_TYPES:
            errors.append(
                f"Node {node_id} has class_type {class_type!r}, which is not part of "
                "the FLUX 3 Klein graph."
            )
        title = node_title(node)
        if not title:
            errors.append(f"Node {node_id} ({class_type}) has no _meta.title.")
            continue
        if title in found:
            errors.append(f"Duplicate node title: {title}")
            continue
        found[title] = (str(node_id), node)
    return found, errors


def title_mismatch_message(found: dict[str, tuple[str, dict]]) -> str | None:
    expected = {title: class_type for title, class_type in EXPECTED_TITLES}
    missing = [title for title in expected if title not in found]
    extra = [title for title in found if title not in expected]
    class_errors = []
    for title, class_type in expected.items():
        if title in found and found[title][1].get("class_type") != class_type:
            actual = found[title][1].get("class_type")
            class_errors.append(f"{title} is {actual}, expected {class_type}")
    if not missing and not extra and not class_errors:
        return None
    lines = ["Workflow node titles do not match the titles this script patches."]
    if missing:
        lines.append("Missing:")
        lines.extend(f"  - {title} ({expected[title]})" for title in missing)
    if extra:
        lines.append("Unexpected:")
        lines.extend(f"  - {title}" for title in extra)
    if class_errors:
        lines.append("Class mismatch:")
        lines.extend(f"  - {item}" for item in class_errors)
    lines.append("Expected:")
    lines.extend(f"  - {title} ({class_type})" for title, class_type in EXPECTED_TITLES)
    return "\n".join(lines)


def _link_is(value: object, node_id: str, slot: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and str(value[0]) == node_id
        and value[1] == slot
    )


def validate_template(workflow: dict) -> list[str]:
    raw = json.dumps(workflow).casefold()
    errors = [
        f"Workflow contains a forbidden FLUX.1 / NVFP4 / upsampler marker: {snippet}"
        for snippet in FORBIDDEN_SNIPPETS
        if snippet in raw
    ]
    found, structural = index_titles(workflow)
    errors.extend(structural)
    mismatch = title_mismatch_message(found)
    if mismatch:
        errors.append(mismatch)
        return errors

    def inputs(title: str) -> dict:
        return found[title][1]["inputs"]

    def node_id(title: str) -> str:
        return found[title][0]

    diffusion = inputs("Load Diffusion Model")
    if diffusion.get("unet_name") != DISTILLED_UNET:
        errors.append(
            "Load Diffusion Model must default to "
            f"{DISTILLED_UNET}, got {diffusion.get('unet_name')!r}."
        )
    if diffusion.get("weight_dtype") != "default":
        errors.append("Load Diffusion Model weight_dtype must be 'default' (pre-quantized INT8).")

    clip = inputs("Load CLIP")
    if clip.get("clip_name") != CLIP_NAME or clip.get("type") != "flux3":
        errors.append(
            f"Load CLIP must be {CLIP_NAME} with type flux3, got {clip.get('clip_name')!r} / {clip.get('type')!r}."
        )
    if inputs("Load VAE").get("vae_name") != VAE_NAME:
        errors.append(f"Load VAE must be {VAE_NAME}.")

    layout = inputs("FLUX 3 Image Layout Prompt")
    if layout.get("element") != []:
        errors.append(
            "FLUX 3 Image Layout Prompt element must be an empty list so the "
            "brief caption is not rewritten with a layout table."
        )
    if not _link_is(inputs("Positive Prompt").get("text"), node_id("FLUX 3 Image Layout Prompt"), 0):
        errors.append("Positive Prompt text must link to FLUX 3 Image Layout Prompt output 0.")
    if not _link_is(inputs("Positive Prompt").get("clip"), node_id("Load CLIP"), 0):
        errors.append("Positive Prompt clip must link to Load CLIP.")
    if not _link_is(inputs("Negative Prompt").get("clip"), node_id("Load CLIP"), 0):
        errors.append("Negative Prompt clip must link to Load CLIP.")

    multi = inputs("Set Reference Multi Latent")
    for index in range(4):
        title = f"Reference Image {index}"
        if not _link_is(multi.get(f"images.image{index}"), node_id(title), 0):
            errors.append(f"Set Reference Multi Latent images.image{index} must link to {title}.")
    if multi.get("resolution") != "resize" or float(multi.get("resolution.megapixels", -1)) != REF_MEGAPIXELS:
        errors.append(
            f"Set Reference Multi Latent must resize references to {REF_MEGAPIXELS} megapixels."
        )
    if not _link_is(multi.get("vae"), node_id("Load VAE"), 0):
        errors.append("Set Reference Multi Latent vae must link to Load VAE.")
    if not _link_is(multi.get("positive"), node_id("Positive Prompt"), 0):
        errors.append("Set Reference Multi Latent positive must link to Positive Prompt.")
    if not _link_is(multi.get("negative"), node_id("Negative Prompt"), 0):
        errors.append("Set Reference Multi Latent negative must link to Negative Prompt.")

    latent = inputs("Empty Flux 2 Latent")
    if latent.get("width") != CANVAS_WIDTH or latent.get("height") != CANVAS_HEIGHT:
        errors.append(
            f"Empty Flux 2 Latent must be {CANVAS_WIDTH}x{CANVAS_HEIGHT}, "
            f"got {latent.get('width')}x{latent.get('height')}."
        )
    if latent.get("batch_size") != 1:
        errors.append("Empty Flux 2 Latent batch_size must be 1.")

    sampler = inputs("KSampler")
    if not _link_is(sampler.get("model"), node_id("Load Diffusion Model"), 0):
        errors.append("KSampler model must link to Load Diffusion Model.")
    if not _link_is(sampler.get("positive"), node_id("Set Reference Multi Latent"), 0):
        errors.append("KSampler positive must link to Set Reference Multi Latent output 0.")
    if not _link_is(sampler.get("negative"), node_id("Set Reference Multi Latent"), 1):
        errors.append("KSampler negative must link to Set Reference Multi Latent output 1.")
    if not _link_is(sampler.get("latent_image"), node_id("Empty Flux 2 Latent"), 0):
        errors.append("KSampler latent_image must link to Empty Flux 2 Latent, not a FLUX.1 latent.")
    if sampler.get("steps") != DISTILLED_STEPS or float(sampler.get("cfg", -1)) != DISTILLED_CFG:
        errors.append(
            f"KSampler template must default to distilled settings: {DISTILLED_STEPS} steps, cfg {DISTILLED_CFG}."
        )
    if sampler.get("sampler_name") != "euler" or sampler.get("scheduler") != "simple":
        errors.append("KSampler must use euler / simple, the FLUX 3 Klein template sampler.")
    if float(sampler.get("denoise", -1)) != 1.0:
        errors.append("KSampler denoise must be 1.")

    decode = inputs("VAE Decode")
    if not _link_is(decode.get("samples"), node_id("KSampler"), 0):
        errors.append("VAE Decode samples must link to KSampler.")
    if not _link_is(decode.get("vae"), node_id("Load VAE"), 0):
        errors.append("VAE Decode vae must link to Load VAE.")
    if not _link_is(inputs("Save Image").get("images"), node_id("VAE Decode"), 0):
        errors.append("Save Image images must link to VAE Decode.")
    return errors


def patch_workflow(
    workflow: dict,
    *,
    caption: str,
    negative: str,
    seed: int,
    steps: int,
    cfg: float,
    checkpoint: str,
    clip_name: str,
    vae_name: str,
    ref_filenames: list[str],
    filename_prefix: str,
) -> dict:
    if len(ref_filenames) not in (3, 4):
        die(f"internal: expected 3 or 4 reference filenames, got {len(ref_filenames)}.")
    graph = copy.deepcopy(workflow)
    found, structural = index_titles(graph)
    mismatch = title_mismatch_message(found)
    if structural or mismatch:
        die(structural + ([mismatch] if mismatch else []))

    def inputs(title: str) -> dict:
        return found[title][1]["inputs"]

    inputs("Load Diffusion Model")["unet_name"] = checkpoint
    inputs("Load Diffusion Model")["weight_dtype"] = "default"
    inputs("Load CLIP")["clip_name"] = clip_name
    inputs("Load CLIP")["type"] = "flux3"
    inputs("Load CLIP")["device"] = "default"
    inputs("Load VAE")["vae_name"] = vae_name

    # Verbatim brief caption. ComfyUI treats a bare list as a node link, so an
    # empty layout element has to be wrapped. Flux3LayoutPrompt returns the
    # prompt unchanged when that list is empty.
    inputs("FLUX 3 Image Layout Prompt")["prompt"] = caption
    inputs("FLUX 3 Image Layout Prompt")["element"] = {"__value__": []}
    inputs("Negative Prompt")["text"] = negative

    sampler = inputs("KSampler")
    sampler["seed"] = seed
    sampler["steps"] = steps
    sampler["cfg"] = cfg
    sampler["sampler_name"] = "euler"
    sampler["scheduler"] = "simple"
    sampler["denoise"] = 1.0
    inputs("Save Image")["filename_prefix"] = filename_prefix
    latent = inputs("Empty Flux 2 Latent")
    latent["width"] = CANVAS_WIDTH
    latent["height"] = CANVAS_HEIGHT
    latent["batch_size"] = 1

    for index, filename in enumerate(ref_filenames):
        inputs(f"Reference Image {index}")["image"] = filename
    for index in range(len(ref_filenames), 4):
        dropped_id = found[f"Reference Image {index}"][0]
        inputs("Set Reference Multi Latent").pop(f"images.image{index}", None)
        graph.pop(dropped_id, None)

    return graph


def check_comfyui(url: str) -> bool:
    requests = requests_module()
    try:
        response = requests.get(f"{url}/system_stats", timeout=5)
    except requests.exceptions.RequestException:
        return False
    return response.status_code == 200


def upload_image(url: str, path: Path, filename: str, timeout: int) -> str:
    requests = requests_module()
    try:
        with path.open("rb") as handle:
            response = requests.post(
                f"{url}/upload/image",
                files={"image": (filename, handle, "application/octet-stream")},
                data={"overwrite": "true", "type": "input"},
                timeout=timeout,
            )
    except requests.exceptions.RequestException as exc:
        die(f"ComfyUI image upload failed: {exc}")
    if response.status_code != 200:
        die(f"ComfyUI image upload failed ({response.status_code}): {response.text}")
    try:
        payload = response.json()
    except ValueError:
        die(f"ComfyUI image upload returned non-JSON: {response.text}")
    name = payload.get("name")
    if not name:
        die(f"ComfyUI image upload returned no filename: {payload}")
    subfolder = payload.get("subfolder") or ""
    if subfolder:
        return f"{subfolder}/{name}"
    return str(name)


def submit_prompt(url: str, workflow: dict, client_id: str) -> str:
    requests = requests_module()
    try:
        response = requests.post(
            f"{url}/prompt",
            json={"prompt": workflow, "client_id": client_id},
            timeout=60,
        )
    except requests.exceptions.RequestException as exc:
        die(f"ComfyUI /prompt failed: {exc}")
    try:
        data = response.json()
    except ValueError:
        die(f"ComfyUI /prompt returned non-JSON ({response.status_code}): {response.text}")
    if response.status_code != 200 or data.get("error") or data.get("node_errors"):
        die(
            "ComfyUI rejected the FLUX 3 workflow "
            f"({response.status_code}): {json.dumps(data, ensure_ascii=False)}"
        )
    prompt_id = data.get("prompt_id")
    if not prompt_id:
        die(f"ComfyUI /prompt returned no prompt_id: {data}")
    return str(prompt_id)


def wait_for_result(url: str, prompt_id: str, timeout: int) -> dict:
    requests = requests_module()
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(2)
        try:
            response = requests.get(f"{url}/history/{prompt_id}", timeout=10)
        except requests.exceptions.RequestException:
            continue
        if response.status_code != 200:
            continue
        try:
            history = response.json()
        except ValueError:
            continue
        if prompt_id not in history:
            continue
        entry = history[prompt_id]
        status = entry.get("status") or {}
        if status.get("status_str") == "error":
            die(f"ComfyUI error: {status.get('messages')}")
        outputs = entry.get("outputs") or {}
        if outputs:
            return outputs
    die(f"Timeout after {timeout}s waiting for ComfyUI prompt_id={prompt_id}")
    raise AssertionError("unreachable")


def download_image(url: str, outputs: dict, save_path: Path) -> bool:
    requests = requests_module()
    for node_output in outputs.values():
        if not isinstance(node_output, dict):
            continue
        for image in node_output.get("images") or []:
            params = {
                "filename": image["filename"],
                "type": image.get("type", "output"),
            }
            subfolder = image.get("subfolder") or ""
            if subfolder:
                params["subfolder"] = subfolder
            try:
                response = requests.get(f"{url}/view", params=params, timeout=60)
            except requests.exceptions.RequestException:
                continue
            if response.status_code == 200 and response.content:
                save_path.write_bytes(response.content)
                return True
    return False


def mode_settings(use_base: bool) -> tuple[str, int, float, str, str]:
    if use_base:
        checkpoint = locked_name("FLUX3_DIFFUSION_BASE", BASE_UNET, "Base checkpoint")
        steps = BASE_STEPS
        cfg = BASE_CFG
    else:
        checkpoint = locked_name("FLUX3_DIFFUSION", DISTILLED_UNET, "Distilled checkpoint")
        steps = DISTILLED_STEPS
        cfg = DISTILLED_CFG
    clip_name = locked_name("FLUX3_CLIP", CLIP_NAME, "Text encoder")
    vae_name = locked_name("FLUX3_VAE", VAE_NAME, "VAE")
    return checkpoint, steps, cfg, clip_name, vae_name


def print_dry_run(
    *,
    caption: str,
    references: list[str],
    paths: list[Path],
    steps: int,
    checkpoint: str,
    cfg: float,
    seed: int,
) -> None:
    print(f"checkpoint: {checkpoint}")
    print(f"steps: {steps}")
    print(f"cfg: {cfg}")
    print(f"seed: {seed}")
    print("refs:")
    for index, (ref, path) in enumerate(zip(references, paths)):
        print(f"  {index} {ref} -> {display_path(path)}")
    print("caption:")
    print(caption)


STOPWORDS = frozenset(
    {
        "rws",
        "rider",
        "waite",
        "smith",
        "pamela",
        "colman",
        "tarot",
        "card",
        "cards",
        "deck",
        "the",
        "of",
        "a",
        "an",
        "classic",
        "image",
        "scan",
        "pd",
        "jpg",
        "jpeg",
        "png",
        "webp",
    }
)
SUIT_TOKEN = {
    "cup": "cups",
    "cups": "cups",
    "sword": "swords",
    "swords": "swords",
    "wand": "wands",
    "wands": "wands",
    "pentacle": "pentacles",
    "pentacles": "pentacles",
    "pent": "pentacles",
    "pents": "pentacles",
    "coin": "pentacles",
    "coins": "pentacles",
}
WORD_RANK = {
    "ace": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "page": 11,
    "knight": 12,
    "queen": 13,
    "king": 14,
}
COURT_RANK = {"page": 11, "knight": 12, "queen": 13, "king": 14}
_DECK_CACHE: dict[str, dict] | None = None


def load_deck() -> dict[str, dict]:
    global _DECK_CACHE
    if _DECK_CACHE is not None:
        return _DECK_CACHE
    if not DECK_INDEX_PATH.is_file():
        die(f"File not found: {DECK_INDEX_PATH}")
    index: dict[str, dict] = {}
    for lineno, line in enumerate(DECK_INDEX_PATH.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            die(f"Invalid JSON in {DECK_INDEX_PATH} line {lineno}: {exc}")
        card_id = entry.get("card_id") if isinstance(entry, dict) else None
        if not isinstance(card_id, str):
            die(f"Invalid deck row in {DECK_INDEX_PATH} line {lineno}.")
        index[card_id] = entry
    _DECK_CACHE = index
    return index


def filename_tokens(stem: str) -> list[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", stem)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    spaced = re.sub(r"([A-Za-z])(\d)", r"\1 \2", spaced)
    spaced = re.sub(r"(\d)([A-Za-z])", r"\1 \2", spaced)
    return re.findall(r"[a-z]+|\d+", spaced.lower())


def content_words(text: str) -> list[str]:
    return [token for token in filename_tokens(text) if token.isalpha() and token not in STOPWORDS]


def contains_phrase(words: list[str], phrase: tuple[str, ...]) -> bool:
    size = len(phrase)
    if size == 0 or size > len(words):
        return False
    return any(tuple(words[index : index + size]) == phrase for index in range(len(words) - size + 1))


def major_phrases() -> list[tuple[str, tuple[str, ...]]]:
    phrases: list[tuple[str, tuple[str, ...]]] = []
    for card_id, entry in load_deck().items():
        if entry.get("arcana") != "major":
            continue
        words = tuple(content_words(str(entry.get("title_en", ""))))
        phrases.append((card_id, words))
        if words == ("judgement",):
            phrases.append((card_id, ("judgment",)))
    phrases.sort(key=lambda item: len(item[1]), reverse=True)
    return phrases


def matching_majors(words: list[str]) -> list[str]:
    hits = [
        (card_id, phrase)
        for card_id, phrase in major_phrases()
        if phrase and contains_phrase(words, phrase)
    ]
    kept: list[str] = []
    for card_id, phrase in hits:
        covered = any(
            len(other) > len(phrase) and contains_phrase(list(other), phrase) for _, other in hits
        )
        if covered or card_id in kept:
            continue
        kept.append(card_id)
    return kept


def minor_rank_value(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and 1 <= value <= 14:
        return value
    if isinstance(value, str):
        return COURT_RANK.get(value.strip().lower())
    return None


def entry_identity(entry: dict) -> tuple | None:
    if entry.get("arcana") == "major":
        card_id = entry.get("card_id")
        if isinstance(card_id, str):
            return ("major", card_id)
        return None
    suit = entry.get("suit")
    rank = minor_rank_value(entry.get("rank"))
    if suit in {"cups", "swords", "wands", "pentacles"} and rank is not None:
        return ("minor", suit, rank)
    return None


def major_id_by_rank() -> dict[int, str]:
    found: dict[int, str] = {}
    for card_id, entry in load_deck().items():
        if entry.get("arcana") != "major":
            continue
        rank = entry.get("rank")
        if isinstance(rank, int) and not isinstance(rank, bool):
            found[rank] = card_id
    return found


def minor_identity(
    suits: list[str], word_ranks: list[int], num_ranks: list[int]
) -> tuple[tuple | None, str | None]:
    if not suits and not word_ranks:
        return None, None
    if len(suits) != 1:
        if not suits:
            return None, "filename has a rank but no suit"
        return None, "filename names more than one suit"
    if len(word_ranks) > 1:
        return None, "filename names more than one rank"
    if len(word_ranks) == 1:
        rank = word_ranks[0]
        if num_ranks and rank not in num_ranks:
            return None, "filename rank word and number disagree"
        return ("minor", suits[0], rank), None
    if len(num_ranks) == 1:
        return ("minor", suits[0], num_ranks[0]), None
    if len(num_ranks) > 1:
        return None, "filename contains more than one rank number"
    return None, "filename has a suit but no rank"


def classify_reference_name(filename: str) -> tuple[tuple | None, str | None]:
    """Identity of a Rider-Waite filename, or (None, reason).

    Majors match the English title (Judgment counts as Judgement). Numbered
    scans such as Cups01 or Pents14 match suit plus rank. A RWS index alone
    (00 Fool through 21 World) is used only when the name has no other words.
    """
    tokens = filename_tokens(Path(filename).stem)
    words = [token for token in tokens if token.isalpha() and token not in STOPWORDS]
    numbers = [int(token) for token in tokens if token.isdigit()]
    suits: list[str] = []
    for word in words:
        suit = SUIT_TOKEN.get(word)
        if suit and suit not in suits:
            suits.append(suit)
    word_ranks: list[int] = []
    for word in words:
        rank = WORD_RANK.get(word)
        if rank is not None and rank not in word_ranks:
            word_ranks.append(rank)
    num_ranks = []
    for number in numbers:
        if 1 <= number <= 14 and number not in num_ranks:
            num_ranks.append(number)

    majors = matching_majors(words)
    if len(majors) > 1:
        return None, "filename matches more than one major arcana"
    minor, minor_error = minor_identity(suits, word_ranks, num_ranks)
    major = ("major", majors[0]) if majors else None
    if major and minor:
        return None, "filename matches both a major and a minor card"
    if major and minor_error:
        return None, minor_error
    if major:
        return major, None
    if minor:
        return minor, None
    if minor_error:
        return None, minor_error
    if words:
        return None, "filename does not name a Rider-Waite card"
    rws = [number for number in numbers if 0 <= number <= 21]
    extras = [number for number in numbers if number > 21 and number not in (1909, 1910)]
    if len(rws) == 1 and not extras:
        card_id = major_id_by_rank().get(rws[0])
        if card_id:
            return ("major", card_id), None
    return None, "filename does not name a Rider-Waite card"


def describe_identity(identity: tuple) -> str:
    for card_id, entry in load_deck().items():
        if entry_identity(entry) == identity:
            title = entry.get("title_en", card_id)
            return f"{title} ({card_id})"
    return str(identity)


def same_card_errors(card_id: str, path: Path) -> list[str]:
    entry = load_deck()[card_id]
    wanted = entry_identity(entry)
    title = entry.get("title_en", card_id)
    if wanted is None:
        return [f"data/deck.jsonl has no usable identity for {card_id}."]
    got, reason = classify_reference_name(path.name)
    if got is None:
        detail = reason or "filename does not name a Rider-Waite card"
        return [
            f"reference {path.name} is not the Rider-Waite image of "
            f"{card_id} ({title}): {detail}."
        ]
    if got != wanted:
        return [
            f"reference {path.name} is {describe_identity(got)}, not {card_id} ({title})."
        ]
    return []


def resolve_lora(lora: str | None) -> tuple[Path | None, list[str]]:
    if lora is None or not str(lora).strip():
        return None, ["Deck mode requires a LoRA path."]
    raw = Path(str(lora).strip())
    path = raw if raw.is_absolute() else ROOT / raw
    resolved = path.resolve()
    if resolved.suffix.lower() != ".safetensors":
        return None, [f"LoRA path must be a .safetensors file, got {lora}"]
    if not resolved.is_file():
        return None, [f"LoRA file not found: {lora}"]
    return resolved, []


def resolve_deck_reference(ref: str, classic_root: Path) -> tuple[Path | None, list[str]]:
    if not ref.strip():
        return None, ["references must be non-empty strings."]
    if is_path_ref(ref):
        raw = Path(ref)
        resolved = (raw if raw.is_absolute() else ROOT / raw).resolve()
    else:
        found = find_stem(classic_root, bare_stem(ref))
        if found is None:
            return None, [
                "reference was not found under data/classic "
                f"(deck mode does not read cyberpunk murals): {ref}"
            ]
        resolved = found.resolve()
    if inside(resolved, ORIGINALS_DIR):
        return None, [
            "reference is under data/originals (cyberpunk mural); "
            "deck mode requires the Rider-Waite image under data/classic: "
            f"{ref}"
        ]
    if not inside(resolved, classic_root):
        return None, [
            "reference is outside data/classic; "
            "deck mode requires the Rider-Waite image of this card: "
            f"{ref}"
        ]
    if not resolved.is_file():
        return None, [f"reference file not found: {ref}"]
    if resolved.suffix.lower() not in IMAGE_EXTS:
        return None, [f"reference is not an image file: {ref}"]
    if is_official_stem(resolved.stem):
        return None, [
            "reference filename is an official cyberpunk mural stem, "
            f"not a Rider-Waite scan: {resolved.stem}"
        ]
    return resolved, []


def validate_deck(
    *,
    card_id: str | None,
    prompt: str | None,
    references: list[str],
    lora: str | None,
    preset: str | None,
    iteration: int | None,
    seed: int | None,
    lora_scale: float,
    classic_root: Path | None = None,
) -> tuple[list[str], Path | None, Path | None]:
    """Refusal rules for deck mode. Returns errors, the LoRA file, and the one reference."""
    classic = CLASSIC_DIR if classic_root is None else classic_root
    errors: list[str] = []
    card_ok = False
    if not isinstance(card_id, str) or not card_id.strip():
        errors.append("deck mode requires --card-id.")
    elif SAFE_SEGMENT.fullmatch(card_id) is None:
        errors.append(f"card_id must be a safe path segment, got {card_id!r}.")
    elif card_id not in load_deck():
        errors.append(f"unknown card_id: {card_id}. Expected an id from data/deck.jsonl.")
    else:
        card_ok = True

    if not isinstance(prompt, str) or not prompt.strip():
        errors.append("deck mode requires a prompt (--prompt or a brief full_caption).")
    if preset not in ("low", "high", "ink"):
        errors.append("deck mode requires --preset low or --preset high or --preset ink.")
    elif preset == "low":
        if iteration is None:
            errors.append(
                f"low preset requires --iteration from 1 to {DECK_MAX_ITERATION}."
            )
        elif isinstance(iteration, bool) or not isinstance(iteration, int) or not (
            1 <= iteration <= DECK_MAX_ITERATION
        ):
            errors.append(
                f"iteration must be an integer from 1 to {DECK_MAX_ITERATION}, got {iteration!r}."
            )
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
        ):
            errors.append(f"seed must be an integer >= 0, got {seed!r}.")
    elif preset in ("high", "ink"):
        if iteration is not None:
            errors.append("--iteration is only used with --preset low.")
        if seed is None:
            errors.append(f"{preset} preset requires an explicit --seed for the candidate.")
        elif isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            errors.append(f"seed must be an integer >= 0, got {seed!r}.")

    if (
        isinstance(lora_scale, bool)
        or not isinstance(lora_scale, (int, float))
        or not math.isfinite(lora_scale)
        or lora_scale <= 0
    ):
        errors.append(f"LoRA scale must be a number > 0, got {lora_scale!r}.")

    lora_path, lora_errors = resolve_lora(lora)
    errors.extend(lora_errors)

    ref_path: Path | None = None
    if not isinstance(references, list) or not all(isinstance(item, str) for item in references):
        errors.append("references must be a list of strings.")
    elif len(references) == 0:
        errors.append("deck mode requires exactly one Rider-Waite reference.")
    elif len(references) != 1:
        errors.append(f"deck mode requires exactly one reference, got {len(references)}.")
    else:
        ref_path, ref_errors = resolve_deck_reference(references[0], classic)
        errors.extend(ref_errors)
        if ref_path is not None and card_ok:
            errors.extend(same_card_errors(card_id, ref_path))
    if not errors and (lora_path is None or ref_path is None):
        errors.append("internal: deck validation passed without a LoRA and a reference.")
    return errors, lora_path, ref_path


def draw_deck_seeds(count: int, master: int | None) -> list[int]:
    rng = random.Random(master) if master is not None else random.SystemRandom()
    drawn: list[int] = []
    seen: set[int] = set()
    while len(drawn) < count:
        value = int(rng.randrange(1, 2**31))
        if value in seen:
            continue
        seen.add(value)
        drawn.append(value)
    return drawn


def build_deck_plan(
    *,
    card_id: str,
    prompt: str,
    negative: str,
    preset: str,
    iteration: int | None,
    seed: int | None,
    lora_path: Path,
    lora_scale: float,
    ref_path: Path,
) -> dict:
    if preset == "low":
        width, height, steps = DECK_LOW_WIDTH, DECK_LOW_HEIGHT, DECK_LOW_STEPS
        seeds = draw_deck_seeds(DECK_LOW_COUNT, seed) if seed is not None else None
    elif preset == "ink":
        width, height, steps = INK_WIDTH, INK_HEIGHT, INK_STEPS
        seeds = None
    else:
        width, height, steps = DECK_HIGH_WIDTH, DECK_HIGH_HEIGHT, BASE_STEPS
        seeds = None
    return {
        "card_id": card_id,
        "prompt": prompt,
        "negative": negative,
        "preset": preset,
        "iteration": iteration,
        "seed": seed,
        "seeds": seeds,
        "width": width,
        "height": height,
        "steps": steps,
        "lora_path": lora_path,
        "lora_display": display_path(lora_path),
        "lora_scale": lora_scale,
        "ref_path": ref_path,
        "ref_display": display_path(ref_path),
    }


def print_deck_dry_run(plan: dict) -> None:
    print("mode: deck")
    print(f"preset: {plan['preset']}")
    print(f"card_id: {plan['card_id']}")
    print(f"checkpoint: {ENGINE_MODEL}")
    print(f"steps: {plan['steps']}")
    print(f"cfg: {ENGINE_CFG}")
    print(f"size: {plan['width']}x{plan['height']}")
    print(f"lora: {plan['lora_display']}")
    print(f"lora_scale: {plan['lora_scale']}")
    if plan["preset"] == "low":
        print(f"iteration: {plan['iteration']}")
        if plan["seeds"] is None:
            print(f"seeds: {DECK_LOW_COUNT} random")
        else:
            print("seeds: " + " ".join(str(seed) for seed in plan["seeds"]))
    else:
        print(f"seed: {plan['seed']}")
    print(f"ref: {plan['ref_display']}")
    print("caption:")
    print(plan["prompt"])


def deck_request(plan: dict) -> dict:
    return {
        "model": {
            "arch": "flux3",
            "name_or_path": ENGINE_MODEL,
            "quantize": True,
            "qtype": "convrot8",
            "quantize_te": True,
            "qtype_te": "convrot8",
            "dtype": "bf16",
            "low_vram": False,
            "layer_offloading": False,
            "model_kwargs": {"offload_text_after_encode": True},
            "lora_mode": "hook",
            "loras": [{"path": str(plan["lora_path"]), "strength": plan["lora_scale"]}],
        },
        "sample": {
            "prompt": plan["prompt"],
            "negative_prompt": plan["negative"],
            "width": plan["width"],
            "height": plan["height"],
            "num_inference_steps": plan["steps"],
            "guidance_scale": ENGINE_CFG,
            "seed": plan["seed"],
            "ctrl_img": str(plan["ref_path"]),
            "output_ext": "png",
            **({"extra_kwargs": {"sequential_cfg": True}} if plan.get("preset") in ("high", "ink") else {}),
        },
        "wait": False,
        "stream": {"latents": "none"},
    }


def replay_engine_job(response, request_id: str, request: dict) -> list:
    """Validate the completed job's framed replay, independent of other jobs."""
    data = response.content
    results = []
    start = False
    offset = 0
    while offset < len(data):
        if len(data) - offset < 4:
            die(f"Truncated engine replay for {request_id}.")
        size = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        if not 0 < size <= 1024 * 1024 or len(data) - offset < size + 8:
            die(f"Invalid frame in engine replay for {request_id}.")
        frame = json.loads(data[offset:offset + size])
        offset += size
        payload_size = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
        if payload_size or not isinstance(frame, dict) or frame.get("request_id") != request_id:
            die(f"Unexpected payload or identity in engine replay for {request_id}.")
        kind = frame.get("type")
        if kind == "start":
            model, sample = frame.get("model"), frame.get("sample")
            # The engine resolves control files on the server. Its start frame
            # omits their paths, which the client binds to hashes in the journal.
            omitted = {"ctrl_img", "ctrl_img_1", "ctrl_img_2", "ctrl_img_3", "output_ext"}
            expected_sample = {k: v for k, v in request["sample"].items() if k not in omitted}
            expected_sample["prompt"] = expected_sample["prompt"].strip()
            if (
                start or not isinstance(model, dict) or not isinstance(sample, dict)
                or any(model.get(k) != v for k, v in request["model"].items())
                or any(sample.get(k) != v for k, v in expected_sample.items())
            ):
                die(f"Engine replay for {request_id} does not match the requested model or sample.")
            start = True
        elif kind == "result":
            if not start:
                die(f"Engine replay for {request_id} returned a result before starting.")
            results.append({k: v for k, v in frame.items() if k not in ("type", "request_id")})
        elif kind == "error":
            die(f"FLUX 3 inference engine job {request_id} failed: {frame.get('message')}")
        elif kind == "end":
            if frame.get("status") == "done" and start and offset == len(data):
                return results
            die(f"Engine replay for {request_id} did not complete successfully.")
    die(f"Engine replay for {request_id} has no terminal frame.")


def engine_job_id(requests, headers: dict, request: dict, journal: Path, inputs: dict,
                  requested_id: str | None) -> tuple[str, dict]:
    from scripts.apply_tarot_verdict import lock_state

    journal.parent.mkdir(parents=True, exist_ok=True)
    with journal.with_suffix(".lock").open("a+b") as lock:
        lock_state(lock)
        expected = {"engine": ENGINE_URL, "request": request, "inputs": inputs}
        if journal.exists():
            saved = load_json(journal)
            if not isinstance(saved, dict) or saved.get("engine") != ENGINE_URL or saved.get("inputs") != inputs:
                die("The recorded engine request differs from the current payload or input files.")
            recorded_request = saved.get("request")
            if recorded_request != request:
                # Resume jobs submitted before sequential CFG was introduced.
                sample = dict(request["sample"])
                if sample.pop("extra_kwargs", None) != {"sequential_cfg": True} or recorded_request != {
                    **request, "sample": sample,
                }:
                    die("The recorded engine request differs from the current payload or input files.")
            request_id = saved.get("request_id")
            if not isinstance(request_id, str) or not re.fullmatch(r"[a-f0-9]{12}", request_id):
                engine_pending("The prior POST may have been accepted without returning an ID. Refusing to resubmit.")
            if requested_id is not None and requested_id != request_id:
                die("The requested engine ID does not match this revision's recorded request.")
            return request_id, recorded_request
        if requested_id is not None:
            engine_pending(f"No client request record binds engine ID {requested_id} to this payload, "
                           "including its control image.")

        # Record the attempt before sending. If transport fails before the response headers
        # arrive, the server may already have queued the job. No retry can be made safely.
        atomic_json(journal, expected)
        try:
            with requests.post(
                f"{ENGINE_URL}/generate", headers=headers, json=request, timeout=15,
                stream=True, allow_redirects=False,
            ) as response:
                # The engine returns these statuses before submitting any work.
                if response.status_code in (400, 401):
                    journal.unlink()
                response.raise_for_status()
                request_id = response.headers.get("X-Request-Id", "")
                if response.status_code != 200 or not re.fullmatch(r"[a-f0-9]{12}", request_id):
                    engine_pending("Engine did not acknowledge the POST with a valid X-Request-Id. Refusing to resubmit.")
                atomic_json(journal, {**expected, "request_id": request_id})
        except getattr(requests, "Timeout", ()) as exc:
            engine_pending(f"Engine POST may have been accepted without returning an ID: {exc}. Refusing to resubmit.")
        print(f"Engine request ID: {request_id}", file=sys.stderr, flush=True)
        return request_id, request


def wait_engine_job(requests, headers: dict, request_id: str, request: dict, timeout: int) -> list:
    deadline = time.monotonic() + timeout
    last_error = ""
    while (remaining := deadline - time.monotonic()) > 0:
        options = dict(headers=headers, timeout=min(15, remaining), allow_redirects=False)
        try:
            response = requests.get(f"{ENGINE_URL}/queue", **options)
            response.raise_for_status()
            body = response.json()
            recent = body.get("recent") if isinstance(body, dict) else None
            queued = body.get("queued") if isinstance(body, dict) else None
            if not isinstance(recent, list) or not isinstance(queued, list):
                die("Malformed engine queue response.")
            job = next((item for item in recent + queued if isinstance(item, dict) and
                        item.get("request_id") == request_id), None)
            if job is None or job.get("status") in ("done", "cancelled", "error"):
                with requests.get(f"{ENGINE_URL}/stream/{request_id}", **options) as replay:
                    if replay.status_code == 404:
                        die(f"Engine no longer has request {request_id}. Refusing to resubmit.")
                    replay.raise_for_status()
                    if replay.headers.get("X-Request-Id") != request_id:
                        die(f"Engine replay headers do not match request {request_id}.")
                    results = replay_engine_job(replay, request_id, request)
                if job is not None and results != job.get("results"):
                    die(f"Engine queue and replay disagree for request {request_id}.")
                return results
            if job.get("status") not in ("queued", "running"):
                die(f"Unexpected status for engine request {request_id}: {job.get('status')!r}.")
        except requests.RequestException as exc:
            if getattr(exc, "response", None) is not None and exc.response.status_code in (401, 403):
                die(f"Engine denied access to request {request_id}: {exc}")
            last_error = f" Last connection error: {exc}."
        time.sleep(max(0, min(2, deadline - time.monotonic())))
    engine_pending(f"Engine request {request_id} is still unconfirmed after {timeout}s. "
                   f"Run the same command to reattach; no new POST will be sent.{last_error}")


def request_deck_png(args: argparse.Namespace, plan: dict, brief: dict, *, journal: Path | None = None) -> Path:
    from PIL import Image

    token = os.environ.get("FLUX3_ENGINE_TOKEN")
    if not token:
        die("Set FLUX3_ENGINE_TOKEN to the token of the running local inference engine.")
    requests = requests_module()
    headers = {"X-Engine-Token": token}
    request = deck_request(plan)
    if journal is None:
        journal = ROOT / "output" / "flux3_requests" / brief["stage"] / brief["card_id"] / f"r{brief['revision']}.json"
    inputs = {
        "brief": brief,
        "lora_sha256": file_sha256(plan["lora_path"]),
        "control_sha256": file_sha256(plan["ref_path"]),
    }
    try:
        request_id, recorded_request = engine_job_id(
            requests, headers, request, journal, inputs, args.resume_engine_id,
        )
        results = wait_engine_job(requests, headers, request_id, recorded_request, args.timeout)
    except (requests.RequestException, ValueError) as exc:
        die(f"FLUX 3 inference engine request failed: {exc}")
    if (
        len(results) != 1
        or results[0].get("ext") != "png"
        or not isinstance(results[0].get("path"), str)
        or not isinstance(results[0].get("relpath"), str)
        or any(results[0].get(key) != plan[key] for key in ("seed", "width", "height", "steps"))
    ):
        die("FLUX 3 inference engine did not return one PNG for the requested sample.")
    try:
        response = requests.get(
            f"{ENGINE_URL}/health", headers=headers, timeout=15, allow_redirects=False
        )
        response.raise_for_status()
        health = response.json()
    except (requests.RequestException, ValueError) as exc:
        die(f"Could not verify the active FLUX 3 LoRA: {exc}")
    active = health.get("active") if isinstance(health, dict) else None
    loras = active.get("loras") if isinstance(active, dict) else None
    if not (
        isinstance(loras, list)
        and len(loras) == 1
        and isinstance(loras[0], dict)
        and isinstance(loras[0].get("path"), str)
        and Path(loras[0]["path"]).resolve() == Path(plan["lora_path"]).resolve()
        and type(loras[0].get("strength")) in (int, float)
        and loras[0]["strength"] == plan["lora_scale"]
        and type(loras[0].get("modules")) is int
        and loras[0]["modules"] > 0
        and type(loras[0].get("unmatched")) is int
        and loras[0]["unmatched"] == 0
    ):
        die("Engine health does not confirm the requested LoRA path, strength and module matches.")

    source = Path(results[0]["path"])
    try:
        if (
            not source.is_absolute() or source.parent.name != request_id
            or Path(results[0]["relpath"]).parts != (request_id, source.name)
            or source.stat().st_size != results[0].get("bytes")
        ):
            die(f"Engine PNG does not match the recorded result for request {request_id}.")
        with Image.open(source) as image:
            if image.format != "PNG" or image.size != (plan["width"], plan["height"]):
                die("FLUX 3 inference engine returned an unexpected image format or size.")
            image.verify()
    except OSError as exc:
        die(f"FLUX 3 inference engine returned an unreadable PNG: {exc}")
    if (
        file_sha256(plan["ref_path"]) != inputs["control_sha256"]
        or file_sha256(plan["lora_path"]) != inputs["lora_sha256"]
    ):
        die("The classic control or LoRA changed during generation.")
    return source


def publish_candidate(source: Path, candidate: Path, record: dict, brief_path: Path, brief: dict) -> None:
    from scripts.apply_tarot_verdict import lock_state

    state_path = ROOT / "pipeline" / "state.json"
    with state_path.with_suffix(".lock").open("a+b") as lock:
        lock_state(lock)
        state = require_generation_approval(brief_path, brief)
        write_candidate(source, candidate, record)
        if "last_error" in state:
            del state["last_error"]
            atomic_json(state_path, state)


def write_candidate(source: Path, candidate: Path, record: dict) -> None:
    candidate.parent.mkdir(parents=True, exist_ok=True)
    run_path = candidate.parent / "run.json"
    try:
        with tempfile.TemporaryDirectory(dir=candidate.parent) as scratch:
            partial = Path(scratch) / candidate.name
            journal = Path(scratch) / run_path.name
            shutil.copyfile(source, partial)
            if file_sha256(partial) != record["image_sha256"]:
                die("The source PNG changed while publishing the candidate.")
            journal.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.link(partial, candidate)
            try:
                os.replace(journal, run_path)
            except OSError:
                candidate.unlink()
                raise
    except OSError as exc:
        die(f"Could not publish FLUX 3 candidate: {exc}")

    print(f"saved {display_path(candidate)}")
    print(f"saved {display_path(run_path)}")


def run_deck(args: argparse.Namespace, plan: dict, brief_path: Path, brief: dict, style_verdict: Path) -> None:
    source = request_deck_png(args, plan, brief)
    publish_deck_png(source, plan, brief_path, brief, style_verdict)


def publish_deck_png(source: Path, plan: dict, brief_path: Path, brief: dict, style_verdict: Path) -> None:
    # A queue transition during the request must not publish a stale candidate.
    require_generation_approval(brief_path, brief)
    if require_style_approval() != style_verdict:
        die("The style_lora approval changed during generation.")
    lora_sha256 = require_approved_checkpoint(style_verdict, plan["lora_path"], plan["lora_scale"])

    stage, card_id, revision = (brief[key] for key in ("stage", "card_id", "revision"))
    candidate = CANDIDATES_DIR / stage / card_id / f"r{revision}.png"
    record = {
        "card_id": card_id,
        "revision": revision,
        "stage": stage,
        "brief": display_path(brief_path),
        "model": ENGINE_MODEL,
        "lora": plan["lora_display"],
        "lora_scale": plan["lora_scale"],
        "lora_sha256": lora_sha256,
        "style_verdict": display_path(style_verdict),
        "preset": plan["preset"],
        "width": plan["width"],
        "height": plan["height"],
        "seed": plan["seed"],
        "steps": plan["steps"],
        "cfg": ENGINE_CFG,
        "references": brief["references"],
        "image": candidate.name,
        "image_sha256": file_sha256(source),
        "error": None,
    }
    publish_candidate(source, candidate, record, brief_path, brief)


def collect_deck_fields(args: argparse.Namespace) -> tuple[dict, list[str]]:
    errors: list[str] = []
    brief = None
    if args.brief is not None:
        brief_path = args.brief if args.brief.is_absolute() else ROOT / args.brief
        loaded = load_json(brief_path)
        if not isinstance(loaded, dict):
            errors.append("Brief must be a JSON object.")
        else:
            brief = loaded
    card_id = args.card_id
    prompt = args.prompt
    negative = args.negative
    references = list(args.ref) if args.ref else None
    if brief is not None:
        if card_id is None and isinstance(brief.get("card_id"), str):
            card_id = brief["card_id"]
        if prompt is None and isinstance(brief.get("full_caption"), str):
            prompt = brief["full_caption"]
        if negative is None and "negatives" in brief:
            value = brief["negatives"]
            if isinstance(value, str):
                negative = value
            elif isinstance(value, list) and all(isinstance(item, str) for item in value):
                negative = negatives_text(value)
            else:
                errors.append("negatives must be a string or a list of strings.")
        if references is None:
            value = brief.get("references")
            if value is None:
                references = []
            elif not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                errors.append("references must be a list of strings.")
                references = []
            else:
                references = list(value)
    if references is None:
        references = []
    if negative is None:
        negative = ""
    return {
        "card_id": card_id,
        "prompt": prompt,
        "negative": negative,
        "references": references,
    }, errors


def run_deck_command(args: argparse.Namespace) -> None:
    if not args.dry_run:
        if args.preset not in ("high", "ink") or args.brief is None:
            die("Live deck generation requires --preset high or ink and the approved --brief.")
        if any(value is not None for value in (args.card_id, args.prompt, args.negative, args.ref)):
            die("Live deck generation takes the card, prompt, negatives and reference from the approved brief.")
        brief_path = ROOT / args.brief
        brief = load_json(brief_path)
        errors = brief_errors(brief, deck=True)
        if errors:
            die(errors)
        if brief["stage"] != "deck":
            die("Live deck generation requires a brief for the deck stage.")
        if not re.search(r"\bLoraTrigger\b", brief["full_caption"]):
            die("The approved caption must contain the edit LoRA trigger LoraTrigger.")
        require_generation_approval(brief_path, brief)
        style_verdict = require_style_approval()
    fields, errors = collect_deck_fields(args)
    more, lora_path, ref_path = validate_deck(
        card_id=fields["card_id"],
        prompt=fields["prompt"],
        references=fields["references"],
        lora=args.lora,
        preset=args.preset,
        iteration=args.iteration,
        seed=args.seed,
        lora_scale=args.lora_scale,
    )
    errors.extend(more)
    if errors:
        die(errors)
    assert lora_path is not None and ref_path is not None
    assert isinstance(fields["prompt"], str)
    # The edit LoRA is trained on the base checkpoint. Deck mode does not
    # sample the distilled weights, with or without --base.
    plan = build_deck_plan(
        card_id=fields["card_id"],
        prompt=fields["prompt"],
        negative=fields["negative"],
        preset=args.preset,
        iteration=args.iteration,
        seed=args.seed,
        lora_path=lora_path,
        lora_scale=args.lora_scale,
        ref_path=ref_path,
    )
    if args.dry_run:
        print_deck_dry_run(plan)
        return
    if (fields["card_id"], fields["prompt"], fields["references"], fields["negative"]) != (
        brief["card_id"], brief["full_caption"], brief["references"], negatives_text(brief["negatives"])
    ):
        die("The approved brief changed while preparing generation.")
    if not ref_path.name.startswith("RWS Tarot 1910 - ") or ref_path.suffix.lower() != ".png":
        die("Live deck generation requires the downloaded RWS Tarot 1910 PNG for this position.")
    require_approved_checkpoint(style_verdict, lora_path, args.lora_scale)
    with generation_attempt(brief_path, brief, ENGINE_MODEL, plan["seed"]):
        run_deck(args, plan, brief_path, brief, style_verdict)


def run_style_sample_command(args: argparse.Namespace) -> None:
    if args.brief is None or any(
        value is not None for value in (args.ref, args.prompt, args.negative, args.iteration)
    ) or args.preset not in (None, "ink"):
        die("--style-sample requires a style_lora brief. Pass the classic position with --card-id.")
    brief_path = ROOT / args.brief
    brief = load_json(brief_path)
    errors = brief_errors(brief, deck=True)
    if errors:
        die(errors)
    if brief["stage"] != "e2_pilot" or brief["card_id"] != "style_lora":
        die("--style-sample requires an e2_pilot/style_lora brief.")
    if not re.search(r"\bLoraTrigger\b", brief["full_caption"]):
        die("The style caption must contain the edit LoRA trigger LoraTrigger.")
    errors, lora_path, ref_path = validate_deck(
        card_id=args.card_id,
        prompt=brief["full_caption"],
        references=brief["references"],
        lora=args.lora,
        preset="high",
        iteration=None,
        seed=args.seed,
        lora_scale=args.lora_scale,
    )
    if errors:
        die(errors)
    if not ref_path.name.startswith("RWS Tarot 1910 - ") or ref_path.suffix.lower() != ".png":
        die("Style sampling requires the downloaded RWS Tarot 1910 PNG for this position.")
    plan = {
        "prompt": brief["full_caption"],
        "negative": negatives_text(brief["negatives"]),
        "preset": args.preset,
        "width": INK_WIDTH,
        "height": INK_HEIGHT,
        "steps": INK_STEPS if args.preset == "ink" else BASE_STEPS,
        "seed": args.seed,
        "ref_path": ref_path,
        "lora_path": lora_path,
        "lora_scale": args.lora_scale,
    }
    if args.dry_run:
        print(json.dumps(deck_request(plan), indent=2, ensure_ascii=False))
        return
    require_generation_approval(brief_path, brief)
    lora_sha256 = file_sha256(lora_path)
    with generation_attempt(brief_path, brief, ENGINE_MODEL, args.seed):
        publish_style_sample(args, plan, brief_path, brief, lora_sha256)


def publish_style_sample(
    args: argparse.Namespace, plan: dict, brief_path: Path, brief: dict, lora_sha256: str
) -> None:
    lora_path = plan["lora_path"]
    source = request_deck_png(args, plan, brief)
    if file_sha256(lora_path) != lora_sha256:
        die("The LoRA checkpoint changed during style sampling.")
    require_generation_approval(brief_path, brief)
    revision = brief["revision"]
    directory = CANDIDATES_DIR / brief["stage"] / "style_lora"
    candidate = directory / f"r{revision}.png"
    receipt = {
        "card_id": brief["card_id"],
        "stage": brief["stage"],
        "revision": revision,
        "brief": display_path(brief_path),
        "model": ENGINE_MODEL,
        "lora": display_path(lora_path),
        "lora_scale": args.lora_scale,
        "lora_sha256": lora_sha256,
        "preset": args.preset or "high",
        "steps": plan["steps"],
        "cfg": ENGINE_CFG,
        "width": plan["width"],
        "height": plan["height"],
        "references": brief["references"],
        "seed": args.seed,
        "image": candidate.name,
        "image_sha256": file_sha256(source),
        "error": None,
    }
    publish_candidate(source, candidate, receipt, brief_path, brief)


def extra_deck_flags(args: argparse.Namespace) -> list[str]:
    flags: list[str] = []
    if args.preset is not None:
        flags.append("--preset")
    if args.lora is not None:
        flags.append("--lora")
    if args.ref:
        flags.append("--ref")
    if args.card_id is not None:
        flags.append("--card-id")
    if args.prompt is not None:
        flags.append("--prompt")
    if args.iteration is not None:
        flags.append("--iteration")
    if args.seed is not None:
        flags.append("--seed")
    if args.negative is not None:
        flags.append("--negative")
    if args.lora_scale != 1.0:
        flags.append("--lora-scale")
    return flags


def capture_main(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    code = 0
    try:
        sys.stdout = stdout
        sys.stderr = stderr
        try:
            main(argv)
        except SystemExit as exc:
            if exc.code is None:
                code = 0
            elif isinstance(exc.code, int):
                code = exc.code
            else:
                code = 1
    finally:
        sys.stdout = old_out
        sys.stderr = old_err
    return code, stdout.getvalue(), stderr.getvalue()


def _expect(problems: list[str], label: str, errors: list[str], snippet: str) -> None:
    if not any(snippet in item for item in errors):
        problems.append(f"{label}: expected {snippet!r} in {errors}")


def _expect_ok(problems: list[str], label: str, errors: list[str]) -> None:
    if errors:
        problems.append(f"{label}: unexpected errors: {errors}")


def deck_name_problems() -> list[str]:
    problems: list[str] = []
    if len(load_deck()) != 78:
        problems.append(f"data/deck.jsonl should list 78 cards, found {len(load_deck())}.")
    matches = (
        ("Cups01.jpg", "cups_01"),
        ("Cups10.jpg", "cups_10"),
        ("Swords07.jpg", "swords_07"),
        ("Swords01.jpg", "swords_01"),
        ("Seven of Swords.jpg", "swords_07"),
        ("Pents01.jpg", "pentacles_01"),
        ("Ace of Pentacles.jpg", "pentacles_01"),
        ("Coins14.jpg", "Tarot_24_KingOfPentacles_CP2077PL"),
        ("Page of Cups.jpg", "Tarot_37_PageOfCups_CP207725"),
        ("Cups11.jpg", "Tarot_37_PageOfCups_CP207725"),
        ("King of Cups.jpg", "Tarot_23_KingOfCups_CP2077PL"),
        ("RWS Tarot 00 Fool.jpg", "TarotCard_01_TheFool"),
        ("RWS_Tarot_01_Magician.jpg", "TarotCard_02_TheMagician"),
        ("RWS Tarot 02 High Priestess.jpg", "TarotCard_03_TheHighPriestess"),
        ("RWS Tarot 10 Wheel of Fortune.jpg", "TarotCard_11_WheelOfFortune"),
        ("RWS Tarot 20 Judgment.jpg", "TarotCard_21_Judgement"),
        ("RWS Tarot 08 Strength.jpg", "TarotCard_09_Strength"),
        ("RWS Tarot 1910 - 00 The Fool.png", "TarotCard_01_TheFool"),
        ("RWS Tarot 1910 - 02 The High Priestess.png", "TarotCard_03_TheHighPriestess"),
        ("RWS Tarot 1910 - 08 Strength.png", "TarotCard_09_Strength"),
        ("RWS Tarot 1910 - 10 Wheel of Fortune.png", "TarotCard_11_WheelOfFortune"),
        ("RWS Tarot 1910 - 20 Judgement.png", "TarotCard_21_Judgement"),
        ("RWS Tarot 1910 - Cups 01.png", "cups_01"),
        ("RWS Tarot 1910 - Cups 01 (Ace).png", "cups_01"),
        ("RWS Tarot 1910 - Cups 10.png", "cups_10"),
        ("RWS Tarot 1910 - Swords 07.png", "swords_07"),
        ("RWS Tarot 1910 - Pentacles 01.png", "pentacles_01"),
        ("RWS Tarot 1910 - Wands 10.png", "wands_10"),
        ("RWS Tarot 1910 - Swords 12 (Knight).png", "Tarot_31_KnightOfSwords_CP207725"),
        ("RWS Tarot 1910 - Cups 14 (King).png", "Tarot_23_KingOfCups_CP2077PL"),
        ("RWS Tarot 1910 - Pentacles 11 (Page).png", "Tarot_38_PageOfPentacles_CP207725"),
    )
    mismatches = (
        ("Cups01.jpg", "cups_10"),
        ("Cups10.jpg", "cups_01"),
        ("Swords01.jpg", "swords_10"),
        ("Swords10.jpg", "swords_01"),
        ("Cups01.jpg", "swords_01"),
        ("RWS Tarot 01 Magician.jpg", "TarotCard_01_TheFool"),
        ("Pents01.jpg", "cups_01"),
        ("RWS Tarot 1910 - 01 The Magician.png", "TarotCard_01_TheFool"),
        ("RWS Tarot 1910 - Cups 01.png", "cups_10"),
        ("RWS Tarot 1910 - Cups 10.png", "cups_01"),
        ("RWS Tarot 1910 - Swords 12 (Knight).png", "Tarot_35_PageOfSwords_CP207725"),
        ("RWS Tarot 1910 - Swords 12 (Knight).png", "cups_01"),
        ("RWS Tarot 1910 - 00 The Fool.png", "cups_01"),
    )
    for name, card_id in matches:
        got, reason = classify_reference_name(name)
        wanted = entry_identity(load_deck()[card_id])
        if got != wanted:
            problems.append(f"{name} should be {card_id}, got {got!r} ({reason}).")
    for name, card_id in mismatches:
        got, _reason = classify_reference_name(name)
        wanted = entry_identity(load_deck()[card_id])
        if got == wanted:
            problems.append(f"{name} was accepted as {card_id}.")
    return problems


def deck_rule_problems() -> list[str]:
    """Argument parsing and refusal rules. Does not call ComfyUI."""
    global check_comfyui, upload_image, submit_prompt, wait_for_result, download_image
    problems: list[str] = []
    if (DECK_LOW_WIDTH, DECK_LOW_HEIGHT, DECK_LOW_STEPS, DECK_LOW_COUNT) != (320, 640, 8, 10):
        problems.append("low preset is not 320x640, 8 steps, 10 seeds.")
    if DECK_LOW_STEPS <= 4:
        problems.append("low preset steps are in the 4-step noise range.")
    if (DECK_HIGH_WIDTH, DECK_HIGH_HEIGHT) != (768, 1536):
        problems.append("high preset is not 768x1536.")
    if BASE_STEPS != 50 or BASE_CFG != 3.5:
        problems.append("high preset is no longer the base checkpoint's 50 steps at cfg 3.5.")
    same = draw_deck_seeds(DECK_LOW_COUNT, 1)
    if same != draw_deck_seeds(DECK_LOW_COUNT, 1) or len(set(same)) != DECK_LOW_COUNT:
        problems.append("a master seed did not reproduce 10 distinct seeds.")
    if same == draw_deck_seeds(DECK_LOW_COUNT, 2):
        problems.append("different master seeds drew the same 10 seeds.")
    problems.extend(deck_name_problems())

    saved = {
        "check_comfyui": check_comfyui,
        "upload_image": upload_image,
        "submit_prompt": submit_prompt,
        "wait_for_result": wait_for_result,
        "download_image": download_image,
    }

    def refuse_gpu(*_args, **_kwargs):
        raise RuntimeError("GPU path was contacted")

    check_comfyui = refuse_gpu
    upload_image = refuse_gpu
    submit_prompt = refuse_gpu
    wait_for_result = refuse_gpu
    download_image = refuse_gpu
    created: list[Path] = []
    classic_existed = CLASSIC_DIR.exists()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            classic = root / "classic"
            classic.mkdir()
            lora = root / "style.safetensors"
            lora.write_bytes(b"not a real lora")
            names = (
                "Cups01.jpg",
                "Cups10.jpg",
                "Swords01.jpg",
                "Swords07.jpg",
                "Pents01.jpg",
                "RWS Tarot 00 Fool.jpg",
                "Page of Cups.jpg",
                "Cups14.jpg",
                "TarotCard_01_TheFool.webp",
            )
            for name in names:
                (classic / name).write_bytes(b"stub")

            def check(
                label: str,
                *,
                card_id: str | None,
                prompt: str | None,
                references: list[str],
                lora_value: str | None,
                preset: str | None,
                iteration: int | None,
                seed: int | None,
                snippet: str | None,
                classic_root: Path | None = None,
            ) -> None:
                errors, _lora_path, _ref_path = validate_deck(
                    card_id=card_id,
                    prompt=prompt,
                    references=references,
                    lora=lora_value,
                    preset=preset,
                    iteration=iteration,
                    seed=seed,
                    lora_scale=1.0,
                    classic_root=classic if classic_root is None else classic_root,
                )
                if snippet is None:
                    _expect_ok(problems, label, errors)
                else:
                    _expect(problems, label, errors, snippet)

            lora_s = str(lora)
            check(
                "cups01",
                card_id="cups_01",
                prompt="ace",
                references=[str(classic / "Cups01.jpg")],
                lora_value=lora_s,
                preset="low",
                iteration=1,
                seed=None,
                snippet=None,
            )
            check(
                "bare stem",
                card_id="cups_01",
                prompt="ace",
                references=["Cups01"],
                lora_value=lora_s,
                preset="low",
                iteration=1,
                seed=None,
                snippet=None,
            )
            check(
                "pentacles",
                card_id="pentacles_01",
                prompt="ace",
                references=[str(classic / "Pents01.jpg")],
                lora_value=lora_s,
                preset="high",
                iteration=None,
                seed=9,
                snippet=None,
            )
            check(
                "fool",
                card_id="TarotCard_01_TheFool",
                prompt="fool",
                references=[str(classic / "RWS Tarot 00 Fool.jpg")],
                lora_value=lora_s,
                preset="low",
                iteration=20,
                seed=None,
                snippet=None,
            )
            check(
                "no lora",
                card_id="cups_01",
                prompt="ace",
                references=[str(classic / "Cups01.jpg")],
                lora_value=None,
                preset="low",
                iteration=1,
                seed=None,
                snippet="requires a LoRA path",
            )
            check(
                "missing lora",
                card_id="cups_01",
                prompt="ace",
                references=[str(classic / "Cups01.jpg")],
                lora_value=str(root / "missing.safetensors"),
                preset="low",
                iteration=1,
                seed=None,
                snippet="LoRA file not found",
            )
            text_lora = root / "notes.txt"
            text_lora.write_text("nope", encoding="utf-8")
            check(
                "lora suffix",
                card_id="cups_01",
                prompt="ace",
                references=[str(classic / "Cups01.jpg")],
                lora_value=str(text_lora),
                preset="low",
                iteration=1,
                seed=None,
                snippet=".safetensors",
            )
            check(
                "no ref",
                card_id="cups_01",
                prompt="ace",
                references=[],
                lora_value=lora_s,
                preset="low",
                iteration=1,
                seed=None,
                snippet="exactly one Rider-Waite reference",
            )
            check(
                "two refs",
                card_id="cups_01",
                prompt="ace",
                references=[str(classic / "Cups01.jpg"), str(classic / "Cups10.jpg")],
                lora_value=lora_s,
                preset="low",
                iteration=1,
                seed=None,
                snippet="exactly one reference, got 2",
            )
            check(
                "wrong card",
                card_id="cups_01",
                prompt="ace",
                references=[str(classic / "Cups10.jpg")],
                lora_value=lora_s,
                preset="low",
                iteration=1,
                seed=None,
                snippet="not cups_01",
            )
            check(
                "wrong suit",
                card_id="cups_01",
                prompt="ace",
                references=[str(classic / "Swords01.jpg")],
                lora_value=lora_s,
                preset="low",
                iteration=1,
                seed=None,
                snippet="not cups_01",
            )
            check(
                "originals",
                card_id="TarotCard_01_TheFool",
                prompt="fool",
                references=[str(ORIGINALS_DIR / "TarotCard_01_TheFool.webp")],
                lora_value=lora_s,
                preset="low",
                iteration=1,
                seed=None,
                snippet="under data/originals",
            )
            tricky = CLASSIC_DIR / ".." / "originals" / "TarotCard_01_TheFool.webp"
            check(
                "originals traversal",
                card_id="cups_01",
                prompt="ace",
                references=[str(tricky)],
                lora_value=lora_s,
                preset="high",
                iteration=None,
                seed=1,
                snippet="under data/originals",
                classic_root=classic,
            )
            check(
                "outside",
                card_id="cups_01",
                prompt="ace",
                references=[str(ROOT / "README.md")],
                lora_value=lora_s,
                preset="low",
                iteration=1,
                seed=None,
                snippet="outside data/classic",
            )
            check(
                "mural stem in classic",
                card_id="TarotCard_01_TheFool",
                prompt="fool",
                references=[str(classic / "TarotCard_01_TheFool.webp")],
                lora_value=lora_s,
                preset="low",
                iteration=1,
                seed=None,
                snippet="official cyberpunk mural stem",
            )
            plain = root / "plain"
            plain.mkdir()
            (plain / "Cups01.jpg").write_bytes(b"stub")
            check(
                "bare mural stem",
                card_id="cups_01",
                prompt="ace",
                references=["TarotCard_01_TheFool"],
                lora_value=lora_s,
                preset="low",
                iteration=1,
                seed=None,
                snippet="not found under data/classic",
                classic_root=plain,
            )
            check(
                "missing file",
                card_id="cups_01",
                prompt="ace",
                references=[str(classic / "Cups01_missing.jpg")],
                lora_value=lora_s,
                preset="low",
                iteration=1,
                seed=None,
                snippet="reference file not found",
            )
            check(
                "iteration 0",
                card_id="cups_01",
                prompt="ace",
                references=[str(classic / "Cups01.jpg")],
                lora_value=lora_s,
                preset="low",
                iteration=0,
                seed=None,
                snippet="1 to 20",
            )
            check(
                "iteration 21",
                card_id="cups_01",
                prompt="ace",
                references=[str(classic / "Cups01.jpg")],
                lora_value=lora_s,
                preset="low",
                iteration=21,
                seed=None,
                snippet="1 to 20",
            )
            check(
                "low without iteration",
                card_id="cups_01",
                prompt="ace",
                references=[str(classic / "Cups01.jpg")],
                lora_value=lora_s,
                preset="low",
                iteration=None,
                seed=None,
                snippet="requires --iteration",
            )
            check(
                "high without seed",
                card_id="cups_01",
                prompt="ace",
                references=[str(classic / "Cups01.jpg")],
                lora_value=lora_s,
                preset="high",
                iteration=None,
                seed=None,
                snippet="requires an explicit --seed",
            )
            check(
                "page",
                card_id="Tarot_37_PageOfCups_CP207725",
                prompt="page",
                references=[str(classic / "Page of Cups.jpg")],
                lora_value=lora_s,
                preset="high",
                iteration=None,
                seed=4,
                snippet=None,
            )
            live_scans = (
                ("RWS Tarot 1910 - 00 The Fool.png", "TarotCard_01_TheFool"),
                ("RWS Tarot 1910 - 02 The High Priestess.png", "TarotCard_03_TheHighPriestess"),
                ("RWS Tarot 1910 - Swords 12 (Knight).png", "Tarot_31_KnightOfSwords_CP207725"),
            )
            for name, card_id in live_scans:
                path = CLASSIC_DIR / name
                if not path.is_file():
                    continue
                check(
                    f"live {name}",
                    card_id=card_id,
                    prompt="scan",
                    references=[str(path)],
                    lora_value=lora_s,
                    preset="low",
                    iteration=1,
                    seed=None,
                    snippet=None,
                    classic_root=CLASSIC_DIR,
                )
            fool_scan = CLASSIC_DIR / "RWS Tarot 1910 - 00 The Fool.png"
            if fool_scan.is_file():
                check(
                    "live fool is not cups",
                    card_id="cups_01",
                    prompt="ace",
                    references=[str(fool_scan)],
                    lora_value=lora_s,
                    preset="low",
                    iteration=1,
                    seed=None,
                    snippet="not cups_01",
                    classic_root=CLASSIC_DIR,
                )

            CLASSIC_DIR.mkdir(parents=True, exist_ok=True)

            def stub(name: str) -> Path:
                path = CLASSIC_DIR / name
                if not path.exists():
                    path.write_bytes(b"dry-run stub")
                    created.append(path)
                return path

            cups_stub = stub("_dryrun_cups_01.jpg")
            swords_stub = stub("_dryrun_swords_01.jpg")
            deck_root = CANDIDATES_DIR / "deck"
            before = set()
            if deck_root.exists():
                before = {path.relative_to(deck_root).as_posix() for path in deck_root.rglob("*")}

            def run_cli(label: str, argv: list[str]) -> tuple[int, str]:
                try:
                    code, out, err = capture_main(argv)
                except Exception as exc:
                    problems.append(f"{label}: raised {exc}")
                    return 1, ""
                return code, out + "\n" + err

            code, blob = run_cli(
                "old dry-run",
                ["--brief", str(FIXTURE_PATH), "--dry-run"],
            )
            if code != 0 or "refs:" not in blob or "mode: deck" in blob:
                problems.append(f"old multi-ref dry-run failed: exit {code}\n{blob}")
            code, blob = run_cli(
                "preset without deck",
                ["--preset", "low", "--brief", str(FIXTURE_PATH), "--dry-run"],
            )
            if "require --deck" not in blob:
                problems.append(f"--preset without --deck was accepted:\n{blob}")
            code, blob = run_cli(
                "old brief on deck",
                [
                    "--deck",
                    "--brief",
                    str(FIXTURE_PATH),
                    "--preset",
                    "low",
                    "--iteration",
                    "1",
                    "--lora",
                    str(lora),
                    "--dry-run",
                ],
            )
            if "exactly one reference, got 3" not in blob:
                problems.append(f"a 3-reference brief was accepted in deck mode:\n{blob}")
            code, blob = run_cli(
                "deck overrides brief refs",
                [
                    "--deck",
                    "--preset",
                    "low",
                    "--iteration",
                    "1",
                    "--dry-run",
                    "--brief",
                    str(FIXTURE_PATH),
                    "--card-id",
                    "cups_01",
                    "--prompt",
                    "ONLY-THIS-CAPTION",
                    "--ref",
                    str(cups_stub),
                    "--lora",
                    str(lora),
                ],
            )
            if (
                code != 0
                or "ONLY-THIS-CAPTION" not in blob
                or "320x640" not in blob
                or f"steps: {DECK_LOW_STEPS}" not in blob
                or "seeds: 10 random" not in blob
                or "TarotCard_16_TheDevil" in blob
                or "Checking ComfyUI" in blob
                or cups_stub.name not in blob
            ):
                problems.append(f"deck low dry-run did not accept one classic ref:\n{blob}")
            code, blob = run_cli(
                "deck high",
                [
                    "--deck",
                    "--preset",
                    "high",
                    "--seed",
                    "99",
                    "--dry-run",
                    "--card-id",
                    "cups_01",
                    "--prompt",
                    "ONLY-THIS-CAPTION",
                    "--ref",
                    str(cups_stub),
                    "--lora",
                    str(lora),
                ],
            )
            if (
                code != 0
                or "768x1536" not in blob
                or f"steps: {BASE_STEPS}" not in blob
                or "seed: 99" not in blob
                or ENGINE_MODEL not in blob
                or "Checking ComfyUI" in blob
            ):
                problems.append(f"deck high dry-run failed:\n{blob}")
            code, blob = run_cli(
                "cli no lora",
                [
                    "--deck",
                    "--preset",
                    "low",
                    "--iteration",
                    "1",
                    "--card-id",
                    "cups_01",
                    "--prompt",
                    "ace",
                    "--ref",
                    str(cups_stub),
                    "--dry-run",
                ],
            )
            if "requires a LoRA path" not in blob:
                problems.append(f"CLI without a LoRA was accepted:\n{blob}")
            code, blob = run_cli(
                "cli two refs",
                [
                    "--deck",
                    "--preset",
                    "low",
                    "--iteration",
                    "1",
                    "--card-id",
                    "cups_01",
                    "--prompt",
                    "ace",
                    "--lora",
                    str(lora),
                    "--ref",
                    str(cups_stub),
                    "--ref",
                    str(swords_stub),
                    "--dry-run",
                ],
            )
            if "exactly one reference, got 2" not in blob:
                problems.append(f"CLI with two refs was accepted:\n{blob}")
            code, blob = run_cli(
                "cli originals",
                [
                    "--deck",
                    "--preset",
                    "high",
                    "--seed",
                    "1",
                    "--card-id",
                    "cups_01",
                    "--prompt",
                    "ace",
                    "--lora",
                    str(lora),
                    "--ref",
                    str(ORIGINALS_DIR / "TarotCard_01_TheFool.webp"),
                    "--dry-run",
                ],
            )
            if "under data/originals" not in blob:
                problems.append(f"CLI accepted a cyberpunk mural reference:\n{blob}")
            code, blob = run_cli(
                "cli wrong card",
                [
                    "--deck",
                    "--preset",
                    "low",
                    "--iteration",
                    "1",
                    "--card-id",
                    "cups_01",
                    "--prompt",
                    "ace",
                    "--lora",
                    str(lora),
                    "--ref",
                    str(swords_stub),
                    "--dry-run",
                ],
            )
            if "not cups_01" not in blob:
                problems.append(f"CLI accepted a different card's scan:\n{blob}")
            after = set()
            if deck_root.exists():
                after = {path.relative_to(deck_root).as_posix() for path in deck_root.rglob("*")}
            if after - before:
                problems.append(
                    "dry-run wrote deck files: " + ", ".join(sorted(after - before))
                )

    finally:
        check_comfyui = saved["check_comfyui"]
        upload_image = saved["upload_image"]
        submit_prompt = saved["submit_prompt"]
        wait_for_result = saved["wait_for_result"]
        download_image = saved["download_image"]
        for path in created:
            path.unlink(missing_ok=True)
        if not classic_existed and CLASSIC_DIR.exists():
            try:
                CLASSIC_DIR.rmdir()
            except OSError:
                pass
    return problems


def deck_request_problems() -> list[str]:
    path = Path("test-checkpoint.safetensors")
    ref = Path("data/classic/RWS Tarot 1910 - 01 The Magician.png")
    request = deck_request({
        "lora_path": path,
        "lora_scale": 0.8,
        "ref_path": ref,
        "prompt": "LoraTrigger, approved caption",
        "negative": "approved negatives",
        "width": 768,
        "height": 1536,
        "steps": 50,
        "seed": 42,
    })
    if (
        request["model"]["loras"] == [{"path": str(path), "strength": 0.8}]
        and request["model"]["model_kwargs"] == {"offload_text_after_encode": True}
        and request["sample"]["ctrl_img"] == str(ref)
        and request["sample"]["prompt"] == "LoraTrigger, approved caption"
        and request["sample"]["negative_prompt"] == "approved negatives"
        and request["sample"]["seed"] == 42
        and request["wait"] is False
    ):
        return []
    return ["Deck request lost the approved text, LoRA, classic control or seed."]


def self_check() -> list[str]:
    problems: list[str] = []
    problems.extend(deck_rule_problems())
    workflow = load_workflow()
    template_errors = validate_template(workflow)
    problems.extend(template_errors)
    problems.extend(deck_request_problems())

    for name in (DISTILLED_UNET, BASE_UNET, CLIP_NAME):
        if "int8" not in name or "nvfp4" in name.casefold():
            problems.append(f"Constant {name} is not an INT8 checkpoint.")
    if name_refusal("flux3-image-klein-nvfp4.safetensors", DISTILLED_UNET, "Distilled checkpoint") is None:
        problems.append("NVFP4 checkpoint was accepted.")
    if name_refusal(DISTILLED_UNET, DISTILLED_UNET, "Distilled checkpoint") is not None:
        problems.append("Distilled INT8 filename was refused.")
    for stem in (
        "Tarot_27_QueenOfSwords_CP207725",
        "Tarot_38_PageOfPentacles_CP207725",
        "TarotCard_01_TheFool",
        "Tarot_23_KingOfCups_CP2077PL",
        "Tarot_26_KingOfWands_CP2077PL",
    ):
        if not is_official_stem(stem):
            problems.append(f"Official stem was rejected: {stem}")
    for stem in ("cups_queen", "Tarot_39_PageOfPentacles_CP207725", "cups_07"):
        if is_official_stem(stem):
            problems.append(f"Non-official stem was accepted: {stem}")
    if len(RETIRED_IDS) != 12:
        problems.append(f"Expected 12 retired ids, found {len(RETIRED_IDS)}.")

    broken = copy.deepcopy(workflow)
    save_id = next(
        node_id
        for node_id, node in broken.items()
        if node_title(node) == "Save Image"
    )
    broken[save_id]["_meta"].pop("title")
    broken_errors = validate_template(broken)
    blob = "\n".join(broken_errors)
    if "Save Image" not in blob or "Expected:" not in blob:
        problems.append("Removing a node title did not report the expected title list.")
    if "Load Diffusion Model (UNETLoader)" not in blob:
        problems.append("Title error did not list Load Diffusion Model (UNETLoader).")
    if template_errors:
        return problems

    if not FIXTURE_PATH.is_file():
        problems.append(f"Dry-run fixture is missing: {FIXTURE_PATH}")
        return problems
    fixture = load_json(FIXTURE_PATH)
    fixture_schema = brief_errors(fixture)
    if fixture_schema:
        problems.extend(f"Fixture schema: {item}" for item in fixture_schema)
        return problems
    assert isinstance(fixture, dict)
    paths, ref_errors = resolve_references(fixture["references"])
    if ref_errors:
        problems.extend(f"Fixture refs: {item}" for item in ref_errors)
        return problems
    if len(paths) != 3:
        problems.append(f"Fixture resolved {len(paths)} refs, expected 3.")
        return problems

    caption = fixture["full_caption"]
    patched = patch_workflow(
        workflow,
        caption=caption,
        negative=negatives_text(fixture["negatives"]),
        seed=seed_for(fixture["stage"], fixture["card_id"], fixture["revision"]),
        steps=DISTILLED_STEPS,
        cfg=DISTILLED_CFG,
        checkpoint=DISTILLED_UNET,
        clip_name=CLIP_NAME,
        vae_name=VAE_NAME,
        ref_filenames=["ref0.png", "ref1.png", "ref2.png"],
        filename_prefix="flux3_e2_cups_07_r1",
    )
    found, _structural = index_titles(patched)
    layout_prompt = found["FLUX 3 Image Layout Prompt"][1]["inputs"]["prompt"]
    if layout_prompt != caption:
        problems.append("Patched prompt does not match the brief full_caption exactly.")
    if found["FLUX 3 Image Layout Prompt"][1]["inputs"].get("element") != {"__value__": []}:
        problems.append("Patch did not submit an empty layout element.")
    if found["Negative Prompt"][1]["inputs"].get("text") != fixture["negatives"]:
        problems.append("Patch changed the brief negatives.")
    sampler = found["KSampler"][1]["inputs"]
    if sampler.get("steps") != DISTILLED_STEPS or sampler.get("cfg") != DISTILLED_CFG:
        problems.append("Distilled patch did not set 16 steps and cfg 1.")
    if found["Load Diffusion Model"][1]["inputs"].get("unet_name") != DISTILLED_UNET:
        problems.append("Distilled patch did not set the INT8 distilled checkpoint.")
    multi = found["Set Reference Multi Latent"][1]["inputs"]
    if "images.image3" in multi or "Reference Image 3" in found:
        problems.append("A 3-reference brief still submits the fourth reference slot.")
    for index in range(3):
        if found[f"Reference Image {index}"][1]["inputs"].get("image") != f"ref{index}.png":
            problems.append(f"Reference Image {index} filename was not patched.")
    if found["Save Image"][1]["inputs"].get("filename_prefix") != "flux3_e2_cups_07_r1":
        problems.append("Save Image prefix was not patched.")

    four = patch_workflow(
        workflow,
        caption=caption,
        negative="",
        seed=1,
        steps=BASE_STEPS,
        cfg=BASE_CFG,
        checkpoint=BASE_UNET,
        clip_name=CLIP_NAME,
        vae_name=VAE_NAME,
        ref_filenames=["a.png", "b.png", "c.png", "d.png"],
        filename_prefix="flux3_base",
    )
    four_nodes, _ignored = index_titles(four)
    four_sampler = four_nodes["KSampler"][1]["inputs"]
    if four_sampler.get("steps") != BASE_STEPS or four_sampler.get("cfg") != BASE_CFG:
        problems.append("Base patch did not set 50 steps and cfg 3.5.")
    if four_nodes["Load Diffusion Model"][1]["inputs"].get("unet_name") != BASE_UNET:
        problems.append("Base patch did not set the INT8 base checkpoint.")
    if four_nodes["Set Reference Multi Latent"][1]["inputs"].get("images.image3") is None:
        problems.append("A 4-reference brief dropped images.image3.")
    if four_nodes["Load CLIP"][1]["inputs"].get("type") != "flux3":
        problems.append("CLIPLoader type was not flux3.")

    retired = dict(fixture)
    retired["references"] = ["TarotCard_01_TheFool", "TarotCard_16_TheDevil", "cups_queen"]
    retired_errors = brief_errors(retired)
    _paths, retired_refs = resolve_references(retired["references"])
    if not any("cups_queen" in item for item in retired_refs):
        problems.append("Retired reference cups_queen was accepted.")
    outside = ["../README.md", "TarotCard_01_TheFool", "TarotCard_16_TheDevil"]
    _paths, outside_errors = resolve_references(outside)
    if not any("outside" in item for item in outside_errors):
        problems.append("A path outside data/originals was accepted.")
    too_many = ["TarotCard_01_TheFool"] * 5
    if not any("3 or 4" in item for item in brief_errors({**fixture, "references": too_many})):
        problems.append("A 5-reference brief was accepted.")
    too_few = brief_errors({**fixture, "references": ["TarotCard_01_TheFool", "TarotCard_16_TheDevil"]})
    if not any("3 or 4" in item for item in too_few):
        problems.append("A 2-reference brief was accepted.")
    one_ref = brief_errors({**fixture, "references": ["TarotCard_01_TheFool"]})
    if not any("3 or 4" in item for item in one_ref):
        problems.append("A 1-reference brief was accepted on the multi-ref path.")
    if retired_errors:
        problems.append("Schema check failed on a retired-ref copy before reference resolution.")
    text_path = "data/originals/TarotCard_01_TheFool.txt"
    _paths, text_errors = resolve_references([text_path, "TarotCard_16_TheDevil", "Tarot_23_KingOfCups_CP2077PL"])
    if not any("not an image" in item for item in text_errors):
        problems.append("A non-image path inside data/originals was accepted.")
    return problems


def run_generation(
    args: argparse.Namespace, brief_path: Path, brief: dict, paths: list[Path], workflow: dict
) -> None:
    checkpoint, steps, cfg, clip_name, vae_name = mode_settings(args.base)
    stage = brief["stage"]
    card_id = brief["card_id"]
    revision = brief["revision"]
    seed = seed_for(stage, card_id, revision)
    caption = brief["full_caption"]
    negative = negatives_text(brief["negatives"])

    url = args.url.rstrip("/")
    print(f"Checking ComfyUI: {url}")
    if not check_comfyui(url):
        die(
            f"ComfyUI is not reachable at {url}. "
            "Start ComfyUI 0.41+ and retry. This script does not fall back to FLUX.1."
        )
    print("ComfyUI responded.")

    upload_names: list[str] = []
    for index, path in enumerate(paths):
        filename = f"flux3_{card_id}_r{revision}_{index}_{path.name}"
        upload_names.append(upload_image(url, path, filename, timeout=args.timeout))

    graph = patch_workflow(
        workflow,
        caption=caption,
        negative=negative,
        seed=seed,
        steps=steps,
        cfg=cfg,
        checkpoint=checkpoint,
        clip_name=clip_name,
        vae_name=vae_name,
        ref_filenames=upload_names,
        filename_prefix=f"flux3_{stage}_{card_id}_r{revision}",
    )
    # The caption that will be sampled must still be the brief text.
    found, _structural = index_titles(graph)
    if found["FLUX 3 Image Layout Prompt"][1]["inputs"].get("prompt") != caption:
        die("Refusing to submit: the patched prompt is not the brief full_caption.")

    prompt_id = submit_prompt(url, graph, str(uuid.uuid4()))
    outputs = wait_for_result(url, prompt_id, timeout=args.timeout)

    png_path = CANDIDATES_DIR / stage / card_id / f"r{revision}.png"
    record = {
        "card_id": card_id,
        "revision": revision,
        "stage": stage,
        "brief": display_path(brief_path),
        "model": checkpoint,
        "seed": seed,
        "steps": steps,
        "cfg": cfg,
        "references": brief["references"],
        "workflow": WORKFLOW_REL,
        "prompt_id": prompt_id,
        "image": png_path.name,
        "error": None,
    }
    with tempfile.TemporaryDirectory() as scratch:
        source = Path(scratch) / png_path.name
        if not download_image(url, outputs, source):
            die(f"ComfyUI finished prompt_id={prompt_id} but returned no image.")
        require_generation_approval(brief_path, brief)
        record["image_sha256"] = file_sha256(source)
        publish_candidate(source, png_path, record, brief_path, brief)
    print(f"prompt_id: {prompt_id}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate FLUX 3 Klein INT8 tarot art. "
            "Without --deck, one multi-ref candidate from a brief (3 or 4 references). "
            "With --deck, one live candidate via the local inference engine."
        )
    )
    parser.add_argument("--brief", type=Path, help="Path to a brief JSON. Required for live generation.")
    parser.add_argument("--style-sample", action="store_true",
                        help="Generate the authorized e2_pilot/style_lora sample and checkpoint receipt.")
    parser.add_argument(
        "--deck",
        action="store_true",
        help=(
            "Deck mode: exactly one Rider-Waite image of this card under data/classic, plus --lora. "
            "Uses the local AI Toolkit inference engine."
        ),
    )
    parser.add_argument(
        "--preset",
        choices=("low", "high", "ink"),
        default=None,
        help=(
            "Deck preset. low: offline seed planning at 320x640, 8 steps, 10 seeds. "
            "ink: 512x1024, 20 steps for both style sample and deck. "
            "high: 768x1536, 50 steps, one --seed and one candidate for the approved revision."
        ),
    )
    parser.add_argument(
        "--lora",
        default=None,
        help="Path to a .safetensors LoRA. Required for --deck and --style-sample.",
    )
    parser.add_argument(
        "--lora-scale",
        type=float,
        default=1.0,
        help="LoRA strength for deck mode (default: 1.0).",
    )
    parser.add_argument(
        "--ref",
        action="append",
        default=None,
        help=(
            "Rider-Waite image under data/classic for --deck. "
            "Exactly one. Dry-run only. "
            "A path under data/originals is refused."
        ),
    )
    parser.add_argument(
        "--card-id", default=None,
        help="Classic position from data/deck.jsonl for --style-sample or a deck dry-run.",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Deck caption for dry-run.",
    )
    parser.add_argument(
        "--negative",
        default=None,
        help="Deck negative prompt for dry-run.",
    )
    parser.add_argument(
        "--iteration",
        type=int,
        default=None,
        help=f"Low-preset round, an integer from 1 to {DECK_MAX_ITERATION}.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "High preset and style sample: the chosen seed. "
            "Low preset: optional master seed for the 10 draws. "
            "Without it, low reports that the seed plan is random."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print caption, refs, steps and checkpoint without writing files or calling inference.",
    )
    parser.add_argument(
        "--base",
        action="store_true",
        help=(
            "Multi-ref only: INT8 base checkpoint, 50 steps, cfg 3.5. "
            "Default multi-ref is distilled, 16 steps, cfg 1. "
            "Deck mode always uses the base checkpoint."
        ),
    )
    parser.add_argument(
        "--url",
        default=None,
        help="ComfyUI URL (default: COMFYUI_URL or http://127.0.0.1:8188).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1200,
        help="Seconds to wait for the inference service (default: 1200).",
    )
    parser.add_argument("--resume-engine-id", help="Require a matching engine ID in this revision's local request record.")
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Check workflow titles, multi-ref rules, and deck refusal rules locally, without a GPU.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    load_dotenv(ROOT / ".env")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.deck and args.style_sample:
        parser.error("--deck and --style-sample are mutually exclusive.")
    if args.resume_engine_id is not None and (
        not re.fullmatch(r"[a-f0-9]{12}", args.resume_engine_id)
        or args.dry_run or not (args.deck or args.style_sample)
    ):
        parser.error("--resume-engine-id requires a 12-digit hex ID and live deck or style mode.")
    if args.timeout < 1:
        parser.error("--timeout must be positive.")
    if args.url is None:
        args.url = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188")

    if args.self_check:
        problems = self_check()
        if problems:
            die(problems)
        print("self-check OK")
        print(f"workflow: {WORKFLOW_REL}")
        for title, class_type in EXPECTED_TITLES:
            print(f"  {title}: {class_type}")
        if args.brief is None and not args.deck and not args.style_sample:
            return

    if args.style_sample:
        run_style_sample_command(args)
        return

    stray = extra_deck_flags(args)
    if stray and not args.deck:
        die("These flags require --deck: " + ", ".join(stray))

    if args.deck:
        run_deck_command(args)
        return

    if args.brief is None:
        parser.error("--brief is required")

    brief_path = args.brief if args.brief.is_absolute() else ROOT / args.brief
    brief = load_json(brief_path)
    errors = brief_errors(brief)
    if errors:
        die(errors)
    assert isinstance(brief, dict)
    if brief["stage"].casefold() == "deck":
        die("Deck briefs must use --deck with the FLUX 3 inference engine.")
    if brief["card_id"].casefold() == "style_lora":
        die("The style_lora brief must use --style-sample with the FLUX 3 inference engine.")
    paths, ref_errors = resolve_references(brief["references"])
    if ref_errors:
        die(ref_errors)
    if len(paths) != len(brief["references"]):
        die("internal: resolved reference count does not match the brief.")

    workflow = load_workflow()
    template_errors = validate_template(workflow)
    if template_errors:
        die(template_errors)

    checkpoint, steps, cfg, _clip_name, _vae_name = mode_settings(args.base)
    seed = seed_for(brief["stage"], brief["card_id"], brief["revision"])
    if args.dry_run:
        print_dry_run(
            caption=brief["full_caption"],
            references=list(brief["references"]),
            paths=paths,
            steps=steps,
            checkpoint=checkpoint,
            cfg=cfg,
            seed=seed,
        )
        return

    require_generation_approval(brief_path, brief)
    with generation_attempt(brief_path, brief, checkpoint, seed):
        run_generation(args, brief_path, brief, paths, workflow)


if __name__ == "__main__":
    main()
