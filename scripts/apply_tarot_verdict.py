# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow"]
# ///
"""Advance one tarot queue phase using its on-disk evidence.

Use submit-brief after writing a brief, submit-image after publishing a candidate,
and apply (the default) after the critic writes a verdict. Use --dry-run to
print the resulting state without writing it. manifest lists the 78 assets only
after all 40 deck cards have been approved. With manifest --stage-res NEW_DIR,
copy the 40 approved images to the input layout used by add_card_borders.py.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCORES = {"style": 35, "symbolism": 25, "composition": 15, "expression": 15, "consistency": 10}
PILOT = "e2_pilot"
DECK = "deck"
STYLE = "style_lora"
ENGINE_MODEL = "black-forest-labs/flux-3-image-klein-base"
SNAPSHOT_REGISTRY = "config/flux3_lora_snapshots.json"


def revision_path(root: Path, kind: str, card: str, revision: int) -> Path:
    if not re.fullmatch(r"[a-z0-9_]+", card) or type(revision) is not int or revision < 0:
        raise ValueError(f"invalid revision identity: {card!r}/r{revision!r}")
    return root / "pipeline" / kind / card / f"r{revision}.json"


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def checkpoint_step(path: Path) -> int:
    with path.open("rb") as handle:
        raw_size = handle.read(8)
        if len(raw_size) != 8:
            raise ValueError(f"unreadable checkpoint header: {path}")
        size = int.from_bytes(raw_size, "little")
        if not 0 < size <= 8_000_000:
            raise ValueError(f"unreadable checkpoint header: {path}")
        header = json.loads(handle.read(size))
    metadata = header.get("__metadata__") if isinstance(header, dict) else None
    raw_info = metadata.get("training_info", "{}") if isinstance(metadata, dict) else "{}"
    info = json.loads(raw_info) if isinstance(raw_info, str) else {}
    step = info.get("step") if isinstance(info, dict) else None
    if type(step) is not int or step < 0:
        raise ValueError(f"checkpoint has no training step: {path}")
    return step


def snapshot_registry(root: Path) -> dict[str, dict]:
    path = root / SNAPSHOT_REGISTRY
    if not path.is_file():
        return {}
    document = load_json(path)
    entries = document.get("snapshots")
    if not isinstance(entries, list):
        raise ValueError(f"invalid LoRA snapshot registry: {path}")
    found: dict[str, dict] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"invalid LoRA snapshot entry in {path}")
        digest = entry.get("sha256")
        relative = entry.get("path")
        step = entry.get("step")
        if (
            not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or not isinstance(relative, str) or Path(relative).is_absolute()
            or not relative.endswith(".safetensors") or ".." in Path(relative).parts
            or type(step) is not int or step < 0 or digest in found
        ):
            raise ValueError(f"invalid LoRA snapshot entry in {path}")
        found[digest] = entry
    return found


def resolve_recorded_lora(root: Path, relative: object, expected_sha: object) -> Path:
    """Return the bytes named by a historical receipt.

    Receipts keep their original path. When that file was overwritten, the registry
    selects an immutable snapshot by sha256 and step, and the bytes are checked again.
    """
    if not isinstance(relative, str) or not relative or not isinstance(expected_sha, str):
        raise ValueError("LoRA receipt is missing a path or sha256")
    direct = root / relative
    if direct.is_file() and not direct.is_symlink() and sha256(direct) == expected_sha:
        return direct
    entry = snapshot_registry(root).get(expected_sha)
    if entry is None:
        raise ValueError(
            f"LoRA bytes at {relative} do not match {expected_sha}, "
            "and the snapshot registry has no entry for that sha256"
        )
    archived = root / entry["path"]
    if (
        archived.is_symlink() or not archived.is_file()
        or entry.get("sha256") != expected_sha or sha256(archived) != expected_sha
    ):
        raise ValueError(f"LoRA snapshot bytes were substituted for sha256 {expected_sha}")
    recorded = checkpoint_step(archived)
    if recorded != entry["step"]:
        raise ValueError(
            f"LoRA snapshot step {recorded} does not match the registry step {entry['step']}"
        )
    return archived


def register_lora_snapshot(root: Path, source: Path) -> dict:
    """Copy a checkpoint to an immutable step-and-sha256 name and record it.

    Historical receipts are not rewritten. A second call with the same bytes is a no-op.
    A different file under an existing sha256 is refused.
    """
    source = source.resolve()
    if source.suffix.lower() != ".safetensors" or not source.is_file() or source.is_symlink():
        raise ValueError(f"LoRA snapshot source must be a safetensors file: {source}")
    digest = sha256(source)
    step = checkpoint_step(source)
    relative = Path("output/flux3_edit_v3/snapshots") / f"step{step}_{digest}.safetensors"
    destination = root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() or sha256(destination) != digest or checkpoint_step(destination) != step:
            raise ValueError(f"immutable snapshot already exists with different bytes: {destination}")
    else:
        # A hard link would stay writable through the source path. The snapshot is its own file.
        shutil.copy2(source, destination)
        if sha256(destination) != digest:
            destination.unlink()
            raise ValueError(f"snapshot copy does not match {source}")
        os.chmod(destination, stat.S_IREAD)
    registry_path = root / SNAPSHOT_REGISTRY
    entries = load_json(registry_path).get("snapshots", []) if registry_path.is_file() else []
    if not isinstance(entries, list):
        raise ValueError(f"invalid LoRA snapshot registry: {registry_path}")
    rel = relative.as_posix()
    for entry in entries:
        if isinstance(entry, dict) and entry.get("sha256") == digest:
            if entry.get("path") != rel or entry.get("step") != step:
                raise ValueError(f"registry already maps {digest} to a different snapshot")
            return entry
    entry = {"sha256": digest, "step": step, "path": rel}
    entries.append(entry)
    text = json.dumps({"snapshots": entries}, indent=2) + "\n"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = registry_path.with_suffix(".json.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, registry_path)
    return entry


def identity(document: dict, stage: str, card: str, revision: int) -> bool:
    return (
        document.get("stage") == stage
        and document.get("card_id") == card
        and type(document.get("revision")) is int
        and document["revision"] == revision
    )


def verdict_at(root: Path, stage: str, card: str, revision: int) -> tuple[Path, dict]:
    path = revision_path(root, "verdicts", card, revision)
    verdict = load_json(path)
    schema = load_json(root / "pipeline" / "verdict.schema.json")
    props = schema["properties"]
    if verdict.keys() != set(schema["required"]) or not identity(verdict, stage, card, revision):
        raise ValueError(f"verdict fields or identity disagree with {path}")
    decision = verdict["decision"]
    hard_fails = verdict["hard_fails"]
    deltas = verdict["deltas"]
    scores = verdict["scores"]
    weighted = verdict["weighted"]
    if (
        decision not in props["decision"]["enum"]
        or not isinstance(hard_fails, list)
        or any(fail not in props["hard_fails"]["items"]["enum"] for fail in hard_fails)
        or len(hard_fails) != len(set(hard_fails))
        or not isinstance(deltas, list)
        or any(not isinstance(delta, str) or not delta.strip() for delta in deltas)
        or not isinstance(scores, dict)
        or scores.keys() != SCORES.keys()
        or any(type(score) not in (int, float) or not 0 <= score <= 10 for score in scores.values())
        or type(weighted) not in (int, float)
        or not math.isclose(weighted, sum(scores[axis] / 10 * weight for axis, weight in SCORES.items()))
    ):
        raise ValueError(f"invalid verdict or weighted score in {path}")
    if decision in {"approve", "approve_spec"} and (hard_fails or deltas):
        raise ValueError(f"{decision} requires empty hard_fails and deltas in {path}")
    if (decision == "approve" and weighted < 85) or (decision in {"revise", "escalate"} and not deltas):
        raise ValueError(f"{decision} does not meet the rubric in {path}")
    return path, verdict


def deck_catalog(root: Path) -> tuple[dict[str, Path], list[str], list[str]]:
    source = root / "data" / "deck.jsonl"
    cards = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    cards.sort(key=lambda card: card["position"])
    ids = [card["card_id"] for card in cards]
    if len(set(ids)) != 78 or [card["position"] for card in cards] != list(range(1, 79)):
        raise ValueError(f"{source} must list 78 unique card positions")
    originals = {path.stem: path for path in (root / "data" / "originals").glob("*.webp")}
    official = {card["card_id"] for card in cards if card["official"] is True and card["asset"] == "present"}
    generated = [card["card_id"] for card in cards if card["official"] is False and card["asset"] == "generate"]
    expected = {f"{suit}_{rank:02}" for suit in ("cups", "swords", "wands", "pentacles") for rank in range(1, 11)}
    if len(official) != 38 or official != originals.keys() or set(generated) != expected:
        raise ValueError("deck catalog must match 38 official WEBPs and 40 numbered minor arcana")
    return originals, generated, ids


def candidate_at(root: Path, stage: str, card: str, revision: int) -> tuple[Path, dict]:
    folder = root / "data" / "generated" / "candidates" / stage / card
    image = folder / f"r{revision}.png"
    receipt = load_json(folder / "run.json")
    if not identity(receipt, stage, card, revision) or receipt.get("image") != image.name or receipt.get("error"):
        raise ValueError(f"candidate receipt is missing, failed, or mismatched for {image}")
    with Image.open(image) as png:
        if png.format != "PNG":
            raise ValueError(f"expected a PNG candidate at {image}")
        png.verify()
    return image, receipt


def style_approval(root: Path, revision: int) -> tuple[Path, dict]:
    path, verdict = verdict_at(root, PILOT, STYLE, revision)
    revisions = [
        int(match[1]) for item in path.parent.glob("r*.json")
        if (match := re.fullmatch(r"r(0|[1-9][0-9]*)\.json", item.name))
    ]
    if verdict["decision"] != "approve" or revision != max(revisions):
        raise ValueError("latest style_lora verdict must approve the sample")
    image, receipt = candidate_at(root, PILOT, STYLE, revision)
    if (
        receipt.get("model") != ENGINE_MODEL
        or not isinstance(receipt.get("lora"), str)
        or not receipt["lora"]
        or type(receipt.get("lora_scale")) not in (int, float)
        or not math.isfinite(receipt["lora_scale"])
        or receipt.get("image_sha256") != sha256(image)
    ):
        raise ValueError("style approval does not match the FLUX 3 sample and LoRA receipt")
    try:
        resolve_recorded_lora(root, receipt.get("lora"), receipt.get("lora_sha256"))
    except ValueError as error:
        raise ValueError(
            f"style approval does not match the FLUX 3 sample and LoRA receipt: {error}"
        ) from error
    return path, receipt


def deck_candidate(root: Path, card: str, revision: int, style_verdict: Path, style: dict) -> Path:
    path, receipt = candidate_at(root, DECK, card, revision)
    if (
        receipt.get("style_verdict") != style_verdict.relative_to(root).as_posix()
        or receipt.get("model") != ENGINE_MODEL
        or receipt.get("lora_scale") != style["lora_scale"]
        or receipt.get("lora") != style["lora"]
        or receipt.get("lora_sha256") != style["lora_sha256"]
        or receipt.get("image_sha256") != sha256(path)
    ):
        raise ValueError(f"candidate at {path} was not generated with the approved style checkpoint")
    return path


def set_prompt(state: dict, card: str, revision: int = 0) -> None:
    state.update(card_id=card, revision=revision, phase="prompt", blocked=False)
    state.pop("block_reason", None)
    state.pop("last_error", None)


def enter_style(root: Path, state: dict) -> None:
    directory = revision_path(root, "verdicts", STYLE, 0).parent
    if not any(directory.glob("r*.json")):
        set_prompt(state, STYLE)
        return
    path, verdict = verdict_at(root, PILOT, STYLE, 0)
    if (
        verdict["decision"] != "revise"
        or state.get("last_verdict") != path.relative_to(root).as_posix()
        or state.get("block_reason") != verdict["deltas"][0]
        or {item.name for item in directory.glob("r*.json")} != {path.name}
        or state.get("blocked") is not True
    ):
        raise ValueError("existing style history requires a matching recorded r0 revise to reopen the brief")
    set_prompt(state, STYLE, 1)


def pilot_archive(root: Path, state: dict) -> list[tuple[Path, Path]]:
    """Preflight every document before moving any. An interrupted move is retryable."""
    plan = []
    _, deck_ids, _ = deck_catalog(root)
    pilot = state.get("pilot")
    if (
        not isinstance(pilot, list) or not pilot or len(set(pilot)) != len(pilot)
        or not set(pilot) <= set(deck_ids) or state.get("approved_cards") != pilot
        or state.get("pilot_index") != len(pilot) - 1
    ):
        raise ValueError("pilot must be complete before opening the deck")
    pipeline = root / "pipeline"
    for kind in ("briefs", "verdicts"):
        for card in pilot:
            live = pipeline / kind / card
            archived = pipeline / "archive" / PILOT / kind / card
            if any(path.resolve() != path or path.is_symlink() for path in (live, archived)):
                raise ValueError(f"redirected pilot directory: {live} or {archived}")
            names = {path.name for folder in (live, archived) for path in folder.glob("*")}
            if not names:
                raise ValueError(f"missing pilot {kind} for {card}")
            for name in sorted(names):
                paths = (live / name, archived / name)
                match = re.fullmatch(r"r(0|[1-9][0-9]*)\.json", name)
                if match is None:
                    raise ValueError(f"unexpected file in pilot history: {paths[0]}")
                for path in paths:
                    if path.is_symlink() or path.resolve() != path:
                        raise ValueError(f"redirected pilot file: {path}")
                    if path.exists() and not identity(load_json(path), PILOT, card, int(match[1])):
                        raise ValueError(f"file is not the expected pilot document: {path}")
                source, destination = paths
                if source.exists() and destination.exists() and source.read_bytes() != destination.read_bytes():
                    raise ValueError(f"conflicting archived pilot file: {destination}")
                if source.exists():
                    plan.append(paths)
    return plan


def archive_pilot(plan: list[tuple[Path, Path]]) -> None:
    for source, destination in plan:
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, destination)
        except FileExistsError:
            if source.read_bytes() != destination.read_bytes():
                raise ValueError(f"conflicting archived pilot file: {destination}")
        source.unlink()


def apply(root: Path, state: dict, action: str) -> dict:
    state = copy.deepcopy(state)
    stage, phase, card, revision = (state.get(key) for key in ("stage", "phase", "card_id", "revision"))
    if stage not in ("catalog", PILOT, DECK) or not isinstance(card, str):
        raise ValueError("queue has no active card at a supported stage")
    if state.get("max_revisions") != 4 or type(revision) is not int or revision < 0:
        raise ValueError("queue revision or revision limit is invalid")
    if action == "submit-brief":
        if phase != "prompt" or state.get("blocked") is not False:
            raise ValueError("queue is not accepting a brief")
        brief = load_json(revision_path(root, "briefs", card, revision))
        if not identity(brief, stage, card, revision):
            raise ValueError("brief identity does not match the queue")
        return dict(state, phase="spec_review")
    if action == "submit-image":
        if phase != "generate" or state.get("blocked") is not False or state.get("last_error"):
            raise ValueError("queue is not accepting a successful candidate")
        candidate_at(root, stage, card, revision)
        return dict(state, phase="image_review")

    path, verdict = verdict_at(root, stage, card, revision)
    decision = verdict["decision"]
    legacy_style_hold = (
        stage == PILOT and phase == "image_review" and decision == "approve"
        and state.get("blocked") is True and bool(state.get("pilot"))
        and card == state["pilot"][-1] and state.get("approved_cards") == state["pilot"]
        and state.get("pilot_index") == len(state["pilot"]) - 1
        and state.get("last_verdict") == "pipeline/verdicts/style_lora/r0.json"
    )
    if legacy_style_hold:
        enter_style(root, state)
        return state
    if state.get("blocked") is not False:
        raise ValueError("queue is blocked")
    allowed = {"spec_review": {"approve_spec", "revise", "escalate"},
               "image_review": {"approve", "revise", "escalate"}}
    if decision not in allowed.get(phase, set()):
        raise ValueError(f"{decision} is not valid in phase {phase}")
    if phase == "spec_review" and (any(verdict["scores"].values()) or verdict["hard_fails"]):
        raise ValueError("spec review scores must be zero and hard_fails must be empty")
    if (decision == "revise" and revision >= 4) or (decision == "escalate" and revision < 4):
        raise ValueError("the fifth failed review must escalate")
    state["last_verdict"] = path.relative_to(root).as_posix()
    if decision == "revise":
        set_prompt(state, card, revision + 1)
        return state
    if decision == "escalate":
        return dict(state, blocked=True, block_reason=verdict["deltas"][0])
    if decision == "approve_spec":
        return dict(state, phase="generate")
    if state.get("last_error"):
        raise ValueError("cannot approve a failed generation")
    if stage == "catalog" and card == "catalog":
        deck_catalog(root)
        state.update(stage=PILOT, pilot_index=0, approved_cards=[])
        set_prompt(state, state["pilot"][0])
        return state
    if stage == PILOT and card == STYLE:
        style_approval(root, revision)
        _, queue, _ = deck_catalog(root)
        pilot_archive(root, state)
        state.update(stage=DECK, approved_cards=[], deck_approvals={}, style_revision=revision)
        set_prompt(state, queue[0])
        return state
    if stage == PILOT:
        candidate_at(root, stage, card, revision)
        queue = state["pilot"]
        approved = state["approved_cards"]
        index = state["pilot_index"]
        if index != len(approved) or approved != queue[:index] or queue[index] != card:
            raise ValueError("active card is out of pilot order")
        approved.append(card)
        if index + 1 < len(queue):
            state["pilot_index"] = index + 1
            set_prompt(state, queue[index + 1])
        else:
            enter_style(root, state)
        return state
    if stage != DECK:
        raise ValueError("only the catalog verdict can advance the catalog stage")
    _, queue, _ = deck_catalog(root)
    approved = state["approved_cards"]
    revisions = state["deck_approvals"]
    index = len(approved)
    if approved != queue[:index] or set(approved) != revisions.keys() or queue[index] != card:
        raise ValueError("active card is out of deck order")
    style_path, style = style_approval(root, state["style_revision"])
    deck_candidate(root, card, revision, style_path, style)
    approved.append(card)
    revisions[card] = revision
    if index + 1 < len(queue):
        set_prompt(state, queue[index + 1])
    else:
        state.update(card_id=None, phase="complete")
    return state


def assembly_manifest(root: Path, state: dict) -> list[dict]:
    originals, generated, ids = deck_catalog(root)
    if (
        state.get("stage") != DECK or state.get("phase") != "complete"
        or state.get("blocked") is not False or state.get("approved_cards") != generated
        or state.get("card_id") is not None or set(state.get("deck_approvals", {})) != set(generated)
    ):
        raise ValueError("assembly requires 40 approved cards in the completed deck queue")
    style_path, style = style_approval(root, state["style_revision"])
    sources = dict(originals)
    for card in generated:
        revision = state["deck_approvals"][card]
        _, verdict = verdict_at(root, DECK, card, revision)
        if verdict["decision"] != "approve":
            raise ValueError(f"assembly requires a deck approve for {card}/r{revision}")
        sources[card] = deck_candidate(root, card, revision, style_path, style)
    return [
        {"card_id": card, "image": sources[card].relative_to(root).as_posix(),
         "sha256": sha256(sources[card]), "official": card in originals}
        for card in ids
    ]


def stage_res(root: Path, manifest: list[dict], output: Path) -> None:
    output = output.absolute()
    if output.exists() or output.is_symlink() or output.resolve() != output:
        raise ValueError(f"--stage-res requires a new, non-redirected directory: {output}")
    with tempfile.TemporaryDirectory(prefix=".deck-res-", dir=output.parent) as temp:
        staged = Path(temp) / "res"
        staged.mkdir()
        for card in manifest:
            if card["official"]:
                continue
            destination = staged / f"{card['card_id']}.png"
            shutil.copyfile(root / card["image"], destination)
            if sha256(destination) != card["sha256"]:
                raise ValueError(f"approved image changed while staging {card['card_id']}")
        if output.exists() or output.is_symlink():
            raise ValueError(f"--stage-res destination was created during staging: {output}")
        staged.rename(output)


def lock_state(handle) -> None:
    # Keep one stable lock file. The OS releases its lock if the process exits.
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def write_transition(path: Path, action: str, expected_state: str | None = None,
                     expected_evidence: str | None = None) -> dict:
    lock_path = path.with_suffix(".lock")
    with lock_path.open("a+b") as lock:
        lock_state(lock)
        original = path.read_bytes()
        if expected_state is not None and hashlib.sha256(original).hexdigest() != expected_state:
            raise ValueError("queue changed before the requested transition")
        state = json.loads(original.decode("utf-8-sig"))
        evidence = None
        if expected_evidence is not None:
            if action == "submit-image":
                evidence = ROOT / "data" / "generated" / "candidates" / state["stage"] / state["card_id"] / "run.json"
            else:
                kind = "briefs" if action == "submit-brief" else "verdicts"
                evidence = revision_path(ROOT, kind, state["card_id"], state["revision"])
            if sha256(evidence) != expected_evidence:
                raise ValueError("evidence changed before the requested transition")
        result = apply(ROOT, state, action)
        text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as staged:
            staged.write(text)
        temporary = Path(staged.name)
        try:
            if state["stage"] == PILOT and result["stage"] == DECK:
                style_approval(ROOT, state["revision"])
                archive_pilot(pilot_archive(ROOT, state))
            if path.read_bytes() != original:
                raise ValueError("queue changed while reviewing the transition")
            if evidence is not None and sha256(evidence) != expected_evidence:
                raise ValueError("evidence changed while reviewing the transition")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("apply", "submit-brief", "submit-image", "manifest"),
                        default="apply", nargs="?")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stage-res", type=Path, help="copy validated deck PNGs to a new directory")
    parser.add_argument("--expect-state", help="SHA-256 of the queue snapshot for a live transition")
    parser.add_argument("--expect-evidence", help="SHA-256 of the brief, verdict or receipt for a live transition")
    args = parser.parse_args()
    if args.stage_res is not None and (args.action != "manifest" or args.dry_run):
        parser.error("--stage-res requires manifest without --dry-run")
    if (args.expect_state or args.expect_evidence) and (args.action == "manifest" or args.dry_run):
        parser.error("--expect-state and --expect-evidence require a live transition")
    path = ROOT / "pipeline" / "state.json"
    if args.action == "manifest":
        result = assembly_manifest(ROOT, load_json(path))
        if args.stage_res is not None:
            stage_res(ROOT, result, args.stage_res)
    elif args.dry_run:
        result = apply(ROOT, load_json(path), args.action)
    else:
        result = write_transition(path, args.action, args.expect_state, args.expect_evidence)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        sys.exit(str(error))
