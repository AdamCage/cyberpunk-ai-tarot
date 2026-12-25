# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Build classic -> official mural pairs for the FLUX 3 edit LoRA.

Targets are byte copies of data/originals image files. Holdout stems in
data/train_holdout.json are left out of the training folders. Captions keep
the short gouache formula from config/train_full.yaml sample prompts and add
the mural description already written for data/train_v2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSIC = ROOT / "data" / "classic"
ORIGINALS = ROOT / "data" / "originals"
TRAIN_V2 = ROOT / "data" / "train_v2"
HOLDOUT = ROOT / "data" / "train_holdout.json"
CATALOG = ROOT / "data" / "deck.jsonl"
OUT = ROOT / "data" / "train_edit_v3"
TARGET = OUT / "target"
CONTROL = OUT / "control"
IMAGE_EXTS = {".webp", ".png", ".jpg", ".jpeg"}

TRIGGER = "LoraTrigger"
STYLE = (
    "tarot card illustration, cyberpunk city vibe, graphic poster style, "
    "matte ink gouache look"
)

# 38 official positions. Classic filename is the Wikimedia "RWS Tarot 1910" stem.
PAIRS = [
    ("00 The Fool", "TarotCard_01_TheFool"),
    ("01 The Magician", "TarotCard_02_TheMagician"),
    ("02 The High Priestess", "TarotCard_03_TheHighPriestess"),
    ("03 The Empress", "TarotCard_04_TheEmpress"),
    ("04 The Emperor", "TarotCard_05_TheEmperor"),
    ("05 The Hierophant", "TarotCard_06_TheHierophant"),
    ("06 The Lovers", "TarotCard_07_TheLovers"),
    ("07 The Chariot", "TarotCard_08_TheChariot"),
    ("08 Strength", "TarotCard_09_Strength"),
    ("09 The Hermit", "TarotCard_10_TheHermit"),
    ("10 Wheel of Fortune", "TarotCard_11_WheelOfFortune"),
    ("11 Justice", "TarotCard_12_Justice"),
    ("12 The Hanged Man", "TarotCard_13_TheHangedMan"),
    ("13 Death", "TarotCard_14_Death"),
    ("14 Temperance", "TarotCard_15_Temperance"),
    ("15 The Devil", "TarotCard_16_TheDevil"),
    ("16 The Tower", "TarotCard_17_TheTower"),
    ("17 The Star", "TarotCard_18_TheStar"),
    ("18 The Moon", "TarotCard_19_TheMoon"),
    ("19 The Sun", "TarotCard_20_TheSun"),
    ("20 Judgement", "TarotCard_21_Judgement"),
    ("21 The World", "TarotCard_22_TheWorld"),
    ("Cups 14 (King)", "Tarot_23_KingOfCups_CP2077PL"),
    ("Pentacles 14 (King)", "Tarot_24_KingOfPentacles_CP2077PL"),
    ("Swords 14 (King)", "Tarot_25_KingOfSwords_CP2077PL"),
    ("Wands 14 (King)", "Tarot_26_KingOfWands_CP2077PL"),
    ("Swords 13 (Queen)", "Tarot_27_QueenOfSwords_CP207725"),
    ("Wands 13 (Queen)", "Tarot_28_QueenOfWands_CP207725"),
    ("Cups 13 (Queen)", "Tarot_29_QueenOfCups_CP207725"),
    ("Pentacles 13 (Queen)", "Tarot_30_QueenOfPentacles_CP207725"),
    ("Swords 12 (Knight)", "Tarot_31_KnightOfSwords_CP207725"),
    ("Wands 12 (Knight)", "Tarot_32_KnightOfWands_CP207725"),
    ("Cups 12 (Knight)", "Tarot_33_KnightOfCups_CP207725"),
    ("Pentacles 12 (Knight)", "Tarot_34_KnightOfPentacles_CP207725"),
    ("Swords 11 (Page)", "Tarot_35_PageOfSwords_CP207725"),
    ("Wands 11 (Page)", "Tarot_36_PageOfWands_CP207725"),
    ("Cups 11 (Page)", "Tarot_37_PageOfCups_CP207725"),
    ("Pentacles 11 (Page)", "Tarot_38_PageOfPentacles_CP207725"),
]


def classic_path(label: str) -> Path:
    path = CLASSIC / f"RWS Tarot 1910 - {label}.png"
    if not path.is_file():
        raise SystemExit(f"missing classic file: {path.name}")
    return path


def mural_path(stem: str) -> Path:
    matches = list(ORIGINALS.glob(stem + ".*"))
    images = [path for path in matches if path.is_file() and path.suffix.lower() in IMAGE_EXTS]
    if len(images) != 1:
        raise SystemExit(f"{stem}: expected one official image, found {[p.name for p in images]}")
    return images[0]


def caption_for(stem: str) -> str:
    source = TRAIN_V2 / f"{stem}.txt"
    if not source.is_file():
        raise SystemExit(f"{stem}: missing train_v2 caption")
    text = source.read_text(encoding="utf-8").strip()
    prefix = f"{TRIGGER}, "
    if not text.startswith(prefix):
        raise SystemExit(f"{stem}: train_v2 caption does not start with {prefix!r}")
    body = text[len(prefix):].strip()
    if not body:
        raise SystemExit(f"{stem}: empty mural description")
    if TRIGGER in body or "matte ink gouache look" in body:
        raise SystemExit(f"{stem}: train_v2 caption repeats the edit prefix")
    return f"{TRIGGER}, {STYLE}, {body}"


def catalog_label(card: dict) -> str:
    rank = card["rank"]
    if card["arcana"] == "major":
        return f"{rank:02} {card['title_en']}"
    if isinstance(rank, str):
        rank = {"page": 11, "knight": 12, "queen": 13, "king": 14}[rank]
    faces = {1: "Ace", 11: "Page", 12: "Knight", 13: "Queen", 14: "King"}
    suffix = f" ({faces[rank]})" if rank in faces else ""
    return f"{card['suit'].title()} {rank:02}{suffix}"


def sha256(path: Path) -> bytes:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").digest()


def require_files(folder: Path, expected: set[str], suffixes: set[str]) -> None:
    if not folder.is_dir():
        raise SystemExit(f"missing dataset directory: {folder}")
    actual = {
        path.name for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in suffixes
    }
    if actual != expected:
        raise SystemExit(
            f"{folder}: missing {sorted(expected - actual)}, unexpected {sorted(actual - expected)}"
        )


def prepare() -> tuple[dict, list[tuple[Path, Path, str]]]:
    catalog = [json.loads(line) for line in CATALOG.read_text(encoding="utf-8").splitlines() if line.strip()]
    officials = {card["card_id"]: catalog_label(card) for card in catalog if card["official"]}
    labels = {catalog_label(card) for card in catalog}
    if len(catalog) != 78 or len(labels) != 78 or len(officials) != 38:
        raise SystemExit("deck catalog must have 78 unique positions including 38 official murals")
    expected_pairs = {(label, stem) for stem, label in officials.items()}
    if len(PAIRS) != len(expected_pairs) or set(PAIRS) != expected_pairs:
        raise SystemExit("official pair table disagrees with deck catalog")
    classic_names = {classic_path(label).name for label in labels}
    require_files(CLASSIC, classic_names, IMAGE_EXTS)

    split = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    holdout = {item["stem"]: item["group"] for item in split["holdout"]}
    sources = {"base-game": "cp2077", "phantom-liberty": "cp2077-pl", "update-2.5": "cp2077-2.5"}
    source_by_stem = {card["card_id"]: card["source"] for card in catalog if card["official"]}
    update_count = list(holdout.values()).count("update-2.5")
    if (
        len(holdout) != len(split["holdout"]) or len(holdout) != split["count"]
        or update_count != split["from_update_2_5"] or update_count < split["minimum_from_update_2_5"]
        or any(stem not in source_by_stem or source_by_stem[stem] != sources.get(group)
               for stem, group in holdout.items())
    ):
        raise SystemExit("invalid holdout count, group, or official stem")

    murals = {stem: mural_path(stem) for stem in officials}
    require_files(ORIGINALS, {path.name for path in murals.values()}, IMAGE_EXTS)
    classic_hashes = {sha256(CLASSIC / name) for name in classic_names}
    mural_hashes = {sha256(path) for path in murals.values()}
    if len(classic_hashes) != len(classic_names) or len(mural_hashes) != len(murals):
        raise SystemExit("duplicate image content in classic or originals")
    if classic_hashes & mural_hashes:
        raise SystemExit("classic and original images share content")

    train_stems = set(officials) - holdout.keys()
    require_files(
        TRAIN_V2, {murals[stem].name for stem in train_stems} | {f"{stem}.txt" for stem in train_stems},
        IMAGE_EXTS | {".txt"},
    )
    trained = []
    excluded = []
    files = []
    for label, stem in PAIRS:
        classic = classic_path(label)
        mural = murals[stem]
        if stem in holdout:
            excluded.append(stem)
            continue
        if sha256(TRAIN_V2 / mural.name) != sha256(mural):
            raise SystemExit(f"{stem}: train_v2 image differs from the official mural")
        files.append((classic, mural, caption_for(stem)))
        trained.append(
            {
                "stem": stem,
                "classic": classic.name,
                "mural": mural.name,
                "control": f"{stem}{classic.suffix.lower()}",
            }
        )

    summary = {
        "positions": len(officials),
        "trained_pairs": len(trained),
        "held_out": excluded,
        "trigger": TRIGGER,
        "style": STYLE,
        "target": str(TARGET),
        "control": str(CONTROL),
        "pairs": trained,
    }
    return summary, files


def check(output: Path, summary: dict, files: list[tuple[Path, Path, str]]) -> None:
    targets = output / TARGET.name
    controls = output / CONTROL.name
    require_files(targets, {mural.name for _, mural, _ in files} | {
        f"{mural.stem}.txt" for _, mural, _ in files
    }, IMAGE_EXTS | {".txt"})
    require_files(controls, {f"{mural.stem}.png" for _, mural, _ in files}, IMAGE_EXTS | {".txt"})
    if json.loads((output / "manifest.json").read_text(encoding="utf-8")) != summary:
        raise SystemExit(f"{output}: manifest disagrees with current sources and split")
    for classic, mural, caption in files:
        if sha256(controls / f"{mural.stem}.png") != sha256(classic):
            raise SystemExit(f"{mural.stem}: control differs from {classic.name}")
        if sha256(targets / mural.name) != sha256(mural):
            raise SystemExit(f"{mural.stem}: target differs from the official mural")
        if (targets / f"{mural.stem}.txt").read_text(encoding="utf-8") != caption + "\n":
            raise SystemExit(f"{mural.stem}: target caption differs from its expected text")


def build(summary: dict, files: list[tuple[Path, Path, str]]) -> None:
    with tempfile.TemporaryDirectory(prefix=".train_edit_v3-", dir=OUT.parent) as temp:
        staged = Path(temp) / "new"
        target = staged / TARGET.name
        control = staged / CONTROL.name
        target.mkdir(parents=True)
        control.mkdir()
        for classic, mural, caption in files:
            shutil.copy2(mural, target / mural.name)
            shutil.copy2(classic, control / f"{mural.stem}.png")
            (target / f"{mural.stem}.txt").write_text(caption + "\n", encoding="utf-8")
        (staged / "manifest.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        check(staged, summary, files)

        # Preserve the existing dataset until staging succeeds. Refuse redirected paths.
        if OUT.resolve() != OUT or OUT.is_symlink():
            raise SystemExit(f"refusing to replace redirected dataset directory: {OUT}")
        # Keep recovery outside the temporary directory in case rollback itself fails.
        backup = OUT.with_name(".train_edit_v3-backup")
        if backup.exists() or backup.is_symlink():
            raise SystemExit(f"existing dataset backup requires recovery: {backup}")
        had_output = OUT.exists()
        if had_output:
            OUT.rename(backup)
        try:
            staged.rename(OUT)
        except OSError:
            if had_output:
                backup.rename(OUT)
            raise
        if had_output:
            backup.rename(Path(temp) / "old")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate existing files without writing")
    args = parser.parse_args()
    summary, files = prepare()
    if args.check:
        check(OUT, summary, files)
    else:
        build(summary, files)

    print(
        json.dumps(
            {
                "trained_pairs": len(files),
                "held_out": summary["held_out"],
                "target_images": len(files),
                "control_images": len(files),
                "captions": len(files),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
