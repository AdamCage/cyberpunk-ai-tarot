# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Copy official murals into data/train_v2 and write content captions beside them.

Does not rewrite data/originals. Holdout stems in data/train_holdout.json are
excluded. concept_status "described" uses the concept field. Older concepts
are reduced to what is pictured; the style-bible sentence is not copied.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGINALS = ROOT / "data" / "originals"
HOLDOUT = ROOT / "data" / "train_holdout.json"
META = ORIGINALS / "meta.jsonl"
OUT = ROOT / "data" / "train_v2"
IMAGE_EXTS = {".webp", ".png", ".jpg", ".jpeg"}

# .env is optional. The project default is LoraTrigger.
TRIGGER = "LoraTrigger"
env_path = ROOT / ".env"
if env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("TRIGGER_WORD="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if value:
                TRIGGER = value

# Picture contents for cards whose concept still mixes meaning and the style bible.
# Keys are filename stems.
VISUAL = {
    "TarotCard_02_TheMagician": (
        "A figure with a skull-like faceplate stands before a wall of watching masks. "
        "Below the figure, tools and blades are spread out."
    ),
    "TarotCard_03_TheHighPriestess": (
        "A tall robed figure with a blank white headdress and a dark masked face stands "
        "with arms outstretched. Thin cords hang around the figure. White and deep black "
        "shapes sit against muted amber and olive blocks."
    ),
    "TarotCard_04_TheEmpress": (
        "A tall pale-haired woman in a dark coat marked with a Venus symbol stands among "
        "blossoms and weeds. A drawn blade rests across her."
    ),
    "TarotCard_05_TheEmperor": (
        "A masked ruler lounges on an industrial throne fused with cables and circuitry, "
        "backlit by a harsh yellow grid."
    ),
    "TarotCard_06_TheHierophant": (
        "A robed figure fused with machinery sits on a throne in a tight industrial room, "
        "cables crowning the head. One hand holds a staff. Cold blue and violet, with red eyes."
    ),
    "TarotCard_07_TheLovers": (
        "Two inverted skulls, one human and one machine, hang linked by a single ribbon "
        "in front of a black triangle. The field is warm amber with bruised purple and dirty white."
    ),
    "TarotCard_08_TheChariot": (
        "An armored rider leans forward on a heavy mechanical chassis, moving through a "
        "purple-black void."
    ),
    "TarotCard_09_Strength": (
        "A hooded figure with a half-mechanical faceplate faces forward, red sensors visible. "
        "On the bare torso, a smaller scene shows a person grappling a beast. Dirty amber and deep black."
    ),
    "TarotCard_10_TheHermit": (
        "A lone robed figure stands beside city machinery and holds a staff. A harsh circular "
        "lamp burns where the face would be. Rain-streaked walls and rusted industrial geometry."
    ),
    "TarotCard_11_WheelOfFortune": (
        "A man in a bright green suit slumps under a huge wheel painted on a stained wall, "
        "its spokes and marks filling the wall. Amber, magenta, and toxic green."
    ),
    "TarotCard_12_Justice": (
        "A tall faceless figure in a black coat stands rigid, the torso marked like a scale beam. "
        "A skull hangs as a weight on each side. Orange ground, bruised purple, heavy black."
    ),
    "TarotCard_13_TheHangedMan": (
        "A figure hangs upside down, tied in cables and jagged scaffolding, against a flat orange void. "
        "A severed mask-face sits below. Black, dirty amber, magenta."
    ),
    "TarotCard_14_Death": (
        "A tall silhouette in a spiked helm holds a broad blade against a raw red field. "
        "The face is a mask with yellow eyes and trailing cables. Heavy black and smeared magenta."
    ),
    "TarotCard_15_Temperance": (
        "A scarred figure, half machine and half flesh, sits among pipes and cables in a violet room. "
        "One arm is armored and the other is bare. Muted purple, dirty orange, heavy black."
    ),
    "TarotCard_16_TheDevil": (
        "A grinning skull-like face fills the frame, with several blood-red eyes across the brow. "
        "Dirty red and fleshy brown over heavy black."
    ),
    "TarotCard_17_TheTower": (
        "A jagged lightning bolt splits a dense industrial megastructure. Pipes and slabs break apart. "
        "Deep violet and black around the white crack."
    ),
    "TarotCard_18_TheStar": (
        "A luminous figure rises from a basin with both arms lifted toward a bright point in a violet sky. "
        "A shadowy crowd stands below. Purple and soft white against heavy black."
    ),
    "TarotCard_19_TheMoon": (
        "Two dark hounds face each other in a tangled industrial alley. A huge pale moon hangs over "
        "the skyline. Wires and fences fill the maze. Magenta and amber against heavy black."
    ),
    "TarotCard_20_TheSun": (
        "A figure reclines on a heavy machine, with a vast golden sun-disk behind the skyline. "
        "Warm gold and dirty amber cut into deep black, with small speckled lights."
    ),
    "TarotCard_21_Judgement": (
        "A hooded figure in a skull-like mask blows a long horn. Below, bare human silhouettes rise "
        "and gather. Deep purple and black with magenta traces."
    ),
    "TarotCard_22_TheWorld": (
        "A city grid forms a broken mandala under a towering faceless silhouette crowned by one bright disk. "
        "Bright cracks run through the figure. Magenta above, dirty gold and heavy black below, speckled lights."
    ),
    "Tarot_24_KingOfPentacles_CP2077PL": (
        "A hooded, machine-laden figure stands in an industrial wasteland and holds two heavy cups. "
        "A harsh yellow pentacle sign looms behind the figure."
    ),
    "Tarot_25_KingOfSwords_CP2077PL": (
        "A towering horned-helmet silhouette stands in a violet void. Two long blades rise like pillars "
        "on either side. A cold yellow light glows in the mask."
    ),
    "Tarot_26_KingOfWands_CP2077PL": (
        "A crouched figure in a red-black industrial maze grips a heated staff. Harsh red and magenta "
        "over heavy black."
    ),
}


def load_meta() -> dict[str, dict]:
    mapping: dict[str, dict] = {}
    for line in META.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        entry = json.loads(line)
        card_id = entry.get("card_id", "")
        stem = Path(card_id).stem
        if stem:
            mapping[stem] = entry
    return mapping


def load_holdout() -> set[str]:
    data = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    return {item["stem"] for item in data["holdout"]}


def caption_for(stem: str, entry: dict) -> str:
    if entry.get("concept_status") == "described":
        body = entry.get("concept", "").strip()
        if not body:
            raise SystemExit(f"{stem}: concept_status described but concept is empty")
    else:
        body = VISUAL.get(stem)
        if not body:
            raise SystemExit(f"{stem}: no visual caption and concept_status is not described")
    return f"{TRIGGER}, {body}"


def main() -> None:
    if not ORIGINALS.is_dir():
        raise SystemExit(f"missing {ORIGINALS}")
    meta = load_meta()
    holdout = load_holdout()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    images = sorted(
        p for p in ORIGINALS.iterdir() if p.suffix.lower() in IMAGE_EXTS
    )
    kept = 0
    skipped = []
    for image in images:
        stem = image.stem
        if stem in holdout:
            skipped.append(stem)
            continue
        entry = meta.get(stem)
        if entry is None:
            raise SystemExit(f"{stem}: official image has no meta.jsonl row")
        caption = caption_for(stem, entry)
        banned = (
            "tarot card illustration, cyberpunk city vibe, graphic poster style",
            "Gritty ink-and-gouache mural, screenprint texture, flat shapes",
        )
        for phrase in banned:
            if phrase in caption:
                raise SystemExit(f"{stem}: caption still contains a style-bible phrase")
        shutil.copy2(image, OUT / image.name)
        (OUT / f"{stem}.txt").write_text(caption + "\n", encoding="utf-8")
        kept += 1

    missing_holdout = sorted(holdout - {p.stem for p in images})
    if missing_holdout:
        raise SystemExit(f"holdout stems not found in originals: {missing_holdout}")
    summary = {
        "trigger": TRIGGER,
        "images": kept,
        "held_out": skipped,
        "output": str(OUT),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if kept < 1:
        raise SystemExit("no training images")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.chdir(ROOT)
    main()
