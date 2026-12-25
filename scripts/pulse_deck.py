"""Frame a deck proof or a separate --selection. Defaults to Pulse. Use --check to verify only."""

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from apply_tarot_verdict import ROOT, load_json, sha256
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(ROOT))
import add_card_borders as borders

SERIES = {
    "pulse": ("Пульс", "contour", 6),
    "signal": ("Сигнал", "pulse", 3),
    "prism": ("Призма", "signal", 3),
    "focus": ("Фокус", "prism", 1),
    "stance": ("Опора", "focus", 1),
    "axis": ("Ось", "stance", 1),
    "rise": ("Дозор", "axis", 1),
}
FRAME = (1163, 2028)
ARCHIVE = "deck-78.zip"
SHEET = "all_cards.jpg"
IDENTITY = ("position", "card_id", "title_ru", "suit", "rank", "official")
EDITION = ("pipeline", "step", "lora_sha256", "author_sha256")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def index(rows, ids):
    by_id = {r["card_id"]: r for r in rows}
    require(len(by_id) == len(rows), "Repeated card ID")
    require(by_id.keys() == ids, f"Missing or unexpected cards: {sorted(ids ^ by_id.keys())}")
    return by_id


def selected_image(card, entry):
    """Only trust paths from the local review, including when restoring an older image."""
    key = card["card_id"]
    stamps = [{k: v[k] for k in ("variant", "seed", "sha256")} for v in card["images"]]
    require(
        entry["images"] == stamps and entry["title_ru"] == card["title_ru"],
        f"{key}: selection from a different review",
    )
    require(
        entry["redo"] is False and entry["variant"] and entry["result"],
        f"{key}: needs a choice or has a redo request",
    )
    matches = [v for v in card["images"] + card["previous"] if v["variant"] == entry["variant"]]
    require(
        len(matches) == 1 and matches[0] == entry["result"] and matches[0]["seed"] == entry["seed"],
        f"{key}: mismatched selection",
    )
    return matches[0]


def choose(card, prior, selection, pipeline="pulse"):
    key = card["card_id"]
    if card["official"]:
        (image,) = card["images"]
        require(
            image["sha256"] == sha256(ROOT / "data/originals" / f"{key}.webp"),
            f"{key}: original changed",
        )
        return "official", image

    entry = prior[key]
    kept = bool(entry["result"] and not entry["redo"] and not entry["comment"].strip())
    if pipeline == "stance":
        require(
            kept and card["chosen_sha256"] == entry["result"]["sha256"],
            f"{key}: expected the unchanged Focus selection",
        )
        if key == "wands_09":
            # The author requested a correction to the feet after selecting Focus A.
            (original,) = (v for v in card["previous"] if v["variant"] == "old-A")
            require(
                entry["variant"] == entry["result"]["variant"] == "A"
                and original["edition"] == SERIES["focus"][0]
                and original["sha256"] == card["chosen_sha256"]
                and original["seed"] == entry["seed"] == entry["result"]["seed"]
                and original["request_id"] == entry["result"]["request_id"],
                f"{key}: expected Focus A as the starting image",
            )
            kept = False
    require(
        card["kept"] is kept and card["mode"] == ("keep" if kept else "edit"),
        f"{key}: mode disagrees with author.json",
    )
    if selection:
        return "selection", selected_image(card, selection[key])
    if kept:
        digest = card["chosen_sha256"]
        require(digest == entry["result"]["sha256"], f"{key}: previous choice changed")
        versions = card["images"] + card["previous"]
        matches = [v for v in versions if v["sha256"] == digest]
        status = "kept"
    else:
        letter = card.get("recommended")
        require(letter in tuple("ABCDE"), f"{key}: missing recommendation")
        matches = [v for v in card["images"] if v["variant"] == letter]
        status = "recommended"
    require(len(matches) == 1, f"{key}: missing or ambiguous {status} image")
    return status, matches[0]


def plan(selection_path, pipeline="pulse"):
    title, previous, edits = SERIES[pipeline]
    out = ROOT / "output" / pipeline
    review_dir = (out / "review").resolve()
    db = load_json(review_dir / "manifest.json")
    require(
        db["pipeline"] == pipeline and db["status"] == "draft" and db["step"] == 7000,
        f"Expected the complete {pipeline} 7000 review",
    )
    author = load_json(out / "author.json")
    require(
        author["pipeline"] == previous
        and author["step"] == db["step"]
        and db["author_sha256"] == sha256(out / "author.json")
        and db["lora_sha256"] == author["lora_sha256"],
        "Unexpected author or checkpoint",
    )
    catalog = (ROOT / "data/deck.jsonl").read_text(encoding="utf-8-sig").splitlines()
    deck = [json.loads(line) for line in catalog]
    require([r["position"] for r in deck] == list(range(1, 79)), "Invalid card order")
    ids = {r["card_id"] for r in deck if not r["official"]}
    prior = index(author["cards"], ids)
    review = index(db["cards"], {r["card_id"] for r in deck})
    destination = out
    meta = {k: db[k] for k in (*EDITION, "lora", "model")}
    meta.update(status="proof", review_sha256=sha256(review_dir / "manifest.json"))
    selection = None
    if selection_path:
        data = load_json(selection_path)
        require(
            data["version"] == 1 and all(data[k] == db[k] for k in EDITION),
            f"Expected a selection exported from this {pipeline} review",
        )
        selection = index(data["cards"], ids)
        digest = sha256(selection_path)
        destination = out / "selections" / digest[:12]
        meta["selection_sha256"] = digest

    rows = []
    for item in deck:
        card = review[item["card_id"]]
        info = {k: item[k] for k in IDENTITY}
        require(
            all(card[k] == value for k, value in info.items()), f"Wrong card: {item['card_id']}"
        )
        status, v = choose(card, prior, selection, pipeline)
        src = (review_dir / v["file"]).resolve()
        require(src.is_relative_to(review_dir) and sha256(src) == v["sha256"], src)
        with Image.open(src) as image:
            if not item["official"]:
                require(image.size == (512, 1024) and image.format == "PNG", src)
            info["source_size"] = list(image.size)
        info.update(
            source_status=status,
            source_file=v["file"],
            source_sha256=v["sha256"],
            file=f"{item['position']:02d} {item['title_ru']}.png",
        )
        if not item["official"]:
            info.update(
                edition=v.get("edition", title),
                **{k: v[k] for k in ("title", "variant", "seed", "request_id")},
            )
        rows.append(info)
    counts = Counter(r["source_status"] for r in rows)
    expected = {"selection": 40} if selection else {"kept": 40 - edits, "recommended": edits}
    require(counts == {"official": 38, **expected}, f"Unexpected count: {counts}")
    require(len({r["source_sha256"] for r in rows}) == 78, "Duplicate artwork")
    return destination, dict(meta, counts=dict(counts), cards=rows)


# Two rows of eleven majors, then one unbroken row per suit with equal outer margins.
GROUPS = (
    ("СТАРШИЕ АРКАНЫ", "major", 0, 22, 11),
    ("КУБКИ", "cups", 22, 36, 14),
    ("МЕЧИ", "swords", 36, 50, 14),
    ("ЖЕЗЛЫ", "wands", 50, 64, 14),
    ("ПЕНТАКЛИ", "pentacles", 64, 78, 14),
)
SPAN, EDGE, GAP, HEADER, BAND, LABEL = 11 * 14 * 23, 48, 12, 118, 57, 48


def tile(cols):
    w = SPAN // cols - GAP
    return w, round(w * FRAME[1] / FRAME[0])


def sheet_size():
    height = sum(
        BAND + (end - start) // cols * (tile(cols)[1] + LABEL) for _, _, start, end, cols in GROUPS
    )
    return SPAN - GAP + 2 * EDGE, HEADER + height + 24


def overview(folder, plan):
    sheet = Image.new("RGB", sheet_size(), "#121316")
    draw = ImageDraw.Draw(sheet)
    white, gold, mint = "#f5f2ea", "#ffda46", "#80f0de"
    fonts = {
        n: ImageFont.truetype(str(borders.FONT_PATH), n) for n in (16, 17, 18, 19, 20, 24, 27, 52)
    }
    right = sheet.width - EDGE
    title = SERIES[plan["pipeline"]][0].upper()
    draw.text((EDGE, 64), f"НАЙТ-СИТИ   /   {title}", white, fonts[52], anchor="lm")
    draw.text((EDGE + 710, 67), "МАКЕТ   /   78 КАРТ", gold, fonts[27], anchor="lm")
    if "selection_sha256" in plan:
        caption = "38 ОРИГИНАЛОВ    /    40 ВЫБРАННЫХ КАРТ"
        end_x = right
    else:
        kept = plan["counts"]["kept"]
        edited = plan["counts"]["recommended"]
        cards = "ВЫБРАННЫЕ КАРТЫ" if kept == 34 else "ВЫБРАННЫХ КАРТ"
        badge = {1: "РЕКОМЕНДАЦИЯ", 3: "РЕКОМЕНДАЦИИ"}.get(edited, "РЕКОМЕНДАЦИЙ")
        caption = f"38 ОРИГИНАЛОВ    /    {kept} {cards}"
        end_x = right - 342
        draw.rectangle((right - 300, 43, right, 91), mint)
        draw.text((right - 150, 67), f"{edited} {badge}", "#101012", fonts[24], anchor="mm")
    draw.text((end_x, 67), caption, white, fonts[24], anchor="rm")
    y = HEADER
    for heading, suit, start, end, cols in GROUPS:
        w, h = tile(cols)
        color = borders.SUIT_COLORS[suit]["accent"]
        draw.rectangle((EDGE, y + 12, EDGE + 10, y + 36), color)
        draw.text((EDGE + 26, y + 24), heading, white, fonts[24], anchor="lm")
        draw.line((EDGE + 328, y + 24, right - 134, y + 24), "#393c42", 2)
        draw.text(
            (right, y + 24), f"{start + 1:02d}  /  {end:02d}", "#adb3bd", fonts[20], anchor="rm"
        )
        y += BAND
        for i, row in enumerate(plan["cards"][start:end]):
            require((row["suit"] or "major") == suit, row["card_id"])
            x = EDGE + i % cols * (w + GAP)
            with Image.open(folder / row["file"]) as image:
                sheet.paste(image.resize((w, h), Image.Resampling.LANCZOS), (x, y))
            label = row["title_ru"]
            ink = white
            if row["source_status"] == "recommended":
                draw.rectangle((x, y + h, x + w - 1, y + h + 35), mint)
                ink = "#181512"
                label += "  /  " + row["variant"]
            font = next(fonts[n] for n in range(20, 15, -1) if fonts[n].getlength(label) <= w - 6)
            draw.text((x + w // 2, y + h + 18), label, ink, font, anchor="mm")
            if (i + 1) % cols == 0:
                y += h + LABEL
    sheet.save(folder / SHEET, quality=94, subsampling=0)


def verify(folder, archive, expected):
    manifest = load_json(folder / "manifest.json")
    rows = expected["cards"]
    names = [r["file"] for r in rows]
    require({p.name for p in folder.glob("*.png")} == set(names), "Unexpected PNG names")
    hashes = []
    with zipfile.ZipFile(archive) as z:
        require(z.namelist() == names, "Unexpected ZIP contents or order")
        for name in names:
            path = folder / name
            with Image.open(path) as im:
                require(im.size == FRAME and im.format == "PNG" and im.mode == "RGB", path)
                im.load()
            digest = sha256(path)
            with z.open(name) as f:
                require(hashlib.file_digest(f, "sha256").hexdigest() == digest, name)
            hashes.append(digest)
    require(len(set(hashes)) == 78, "Repeated frame")
    with Image.open(folder / SHEET) as im:
        require(im.format == "JPEG" and im.size == sheet_size(), SHEET)
        im.load()
    cards = [dict(r, final_sha256=h) for r, h in zip(rows, hashes, strict=True)]
    require(
        manifest
        == dict(
            expected,
            cards=cards,
            archive_sha256=sha256(archive),
            overview_sha256=sha256(folder / SHEET),
        ),
        "Proof manifest mismatch",
    )


def frame_art(path, row):
    with Image.open(path) as image:
        art = ImageOps.pad(
            image.convert("RGB"), (1000, 2000), Image.Resampling.LANCZOS, color="black"
        )
        return borders.add_border(art, row["title_ru"], row["suit"] or "major")


def build(destination, expected):
    review_dir = ROOT / "output" / expected["pipeline"] / "review"
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp)
        archive = stage / ARCHIVE
        cards = []
        with zipfile.ZipFile(archive, "x") as z:
            for row in expected["cards"]:
                framed = frame_art(review_dir / row["source_file"], row)
                path = stage / row["file"]
                framed.save(path)
                z.writestr(zipfile.ZipInfo(path.name), path.read_bytes())
                cards.append(dict(row, final_sha256=sha256(path)))
        overview(stage, expected)
        manifest = dict(
            expected,
            cards=cards,
            archive_sha256=sha256(archive),
            overview_sha256=sha256(stage / SHEET),
        )
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        verify(stage, archive, expected)
        proof = destination / "proof"
        proof.mkdir(exist_ok=True)
        archive.replace(destination / ARCHIVE)
        for row in cards:
            (stage / row["file"]).replace(proof / row["file"])
        for name in (SHEET, "manifest.json"):
            (stage / name).replace(proof / name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    series = cli.add_mutually_exclusive_group()
    cli.set_defaults(pipeline="pulse")
    for name in SERIES:
        if name == "pulse":
            continue
        series.add_argument(
            f"--{name}",
            dest="pipeline",
            action="store_const",
            const=name,
            help=f"Use {name.title()} instead of Pulse",
        )
    cli.add_argument("--selection", type=Path, help="Complete tarot-<series>-selection.json")
    cli.add_argument("--check", action="store_true", help="Verify existing files without writing")
    args = cli.parse_args()
    out, proof = plan(args.selection, args.pipeline)
    if args.check:
        verify(out / "proof", out / ARCHIVE, proof)
    else:
        build(out, proof)
    print("Verified", proof["counts"], out / "proof" / SHEET, out / ARCHIVE, sep="\n")
