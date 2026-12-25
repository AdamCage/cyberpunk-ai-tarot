# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow==13.0.0", "pypdf==7.4.2", "reportlab==5.2.0"]
# ///
"""Print 78 framed faces from the release archive or the local Rise selection."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pulse_deck as m
from check_print_pdf import verify_pdfs
from PIL import Image, ImageCms, ImageDraw, ImageFont
from print_pdf import build_pdfs

from add_bleed import press_canvas
from add_card_back_border import framed_legacy_back

ROOT = m.ROOT
SELECTION = ROOT / "config/rise/final-selection.json"
PICK_SHA = "f5ab081675ecd66dc56d83298a1f2e0f790746a65232fa54a00a682a36ebbff2"
D_SHA = "dec146c3a5023afb0f0942abb3453293986d70d8a9bf788a3015d1d2120c3679"
OUT = ROOT / "output/print"
PDF = ROOT / "output/pdf"
BACK = OUT / "back.png"
PPM = 18
SIZE = (73 * PPM, 124 * PPM)
BLEED = 2 * PPM
DPI = (PPM * 25.4,) * 2
COLOR = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
# Make the creation time deterministic. A zero profile ID is permitted for an uncalculated ID.
COLOR = (
    COLOR[:24]
    + bytes.fromhex("07ea000c001a000000000000")
    + COLOR[36:84]
    + bytes(16)
    + COLOR[100:]
)


def sources():
    m.require(m.sha256(SELECTION) == PICK_SHA, "Expected the final Rise selection")
    folder, plan = m.plan(SELECTION, "rise")
    manifest = m.load_json(folder / "proof/manifest.json")
    m.require(
        manifest["counts"] == {"selection": 40, "official": 38}
        and len(manifest["cards"]) == 78,
        "incomplete deck",
    )
    m.require(
        manifest["selection_sha256"] == PICK_SHA
        and manifest["review_sha256"] == plan["review_sha256"],
        "Stale gallery",
    )
    nine = manifest["cards"][58]
    m.require(
        (nine["card_id"], nine["variant"], nine["source_sha256"])
        == ("wands_09", "D", D_SHA),
        "Expected D from Rise",
    )
    proof = m.load_json(ROOT / "output/rise/proof/manifest.json")
    for row, p, old in zip(
        manifest["cards"], plan["cards"], proof["cards"], strict=True
    ):
        m.require(
            all(row[k] == value for k, value in p.items()), "Mismatched proof metadata"
        )
        m.require(
            row["source_sha256"] == old["source_sha256"]
            and row["final_sha256"] == old["final_sha256"],
            row["file"],
        )
        src = folder / "proof" / row["file"]
        m.require(m.sha256(src) == row["final_sha256"], src)
    return folder / "proof", manifest["cards"]


def save_print(im, path):
    m.require(im.mode == "RGB" and im.size == SIZE, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    im.save(tmp, format="PNG", dpi=DPI, icc_profile=COLOR, compress_level=4)
    tmp.replace(path)


def inspect_print(path, reference):
    with Image.open(path) as im:
        m.require(im.format == "PNG" and im.mode == "RGB" and im.size == SIZE, path)
        m.require(all(abs(v - PPM * 25.4) < 0.001 for v in im.info["dpi"]), path)
        m.require(im.info.get("icc_profile") == COLOR, path)
        x, y = ((s - r) // 2 for s, r in zip(SIZE, reference.size, strict=True))
        m.require(min(x, y) >= BLEED + 2 * PPM, "insufficient safe area")
        # Compare content and surrounding areas independently of add_bleed.
        box = (x, y, x + reference.width, y + reference.height)
        m.require(im.crop(box).tobytes() == reference.tobytes(), path)
        im.paste("black", box)
        m.require(im.getbbox() is None, "Non-black bleed " + str(path))


def faces(build, folder, rows):
    paths = []
    for row in rows:
        path = OUT / "fronts" / row["file"]
        image = (folder / row["file"]).read_bytes()
        m.require(hashlib.sha256(image).hexdigest() == row["final_sha256"], row["file"])
        with Image.open(io.BytesIO(image)) as front:
            m.require(front.mode == "RGB" and front.size == m.FRAME, front.size)
            if build:
                save_print(press_canvas(front, pixels_per_mm=PPM), path)
            inspect_print(path, front)
        paths.append(path)
    m.require(
        set(paths) == set((OUT / "fronts").glob("*.png")) and len(set(paths)) == 78,
        "Unexpected output",
    )
    print("78 verified unchanged faces, including D, with safe margins", flush=True)
    return paths


def release_faces(build, archive):
    """Verify the published edition before using any filenames or image data."""
    meta = m.load_json(ROOT / "config/deck-v1.json")
    m.require(m.sha256(archive) == meta["sha256"], "Expected deck-78.zip from v1.0.0")
    rows = meta["cards"]
    m.require([r["position"] for r in rows] == list(range(1, 79)), "Invalid card order")
    with zipfile.ZipFile(archive) as z:
        m.require(z.namelist() == [r["file"] for r in rows], "Unexpected archive entries")
        return faces(build, zipfile.Path(z), rows), rows


ORIGINAL_BACK = ROOT / "data/result/card_back.png"
BACK_SHA = "a00421dc2f802397a39568e5d21f8acd4ebef20bd712c40b225a7db52f585ea5"


def reverse_card(build):
    m.require(m.sha256(ORIGINAL_BACK) == BACK_SHA, "Unexpected previous card back")
    frame = framed_legacy_back(ORIGINAL_BACK)
    m.require(frame.size == m.FRAME, "Unequal faces and backs")
    if build:
        save_print(press_canvas(frame, pixels_per_mm=PPM), BACK)
    inspect_print(BACK, frame)
    # Check every original artwork pixel independently of the new frame.
    with Image.open(ORIGINAL_BACK) as original, Image.open(BACK) as reverse:
        m.require(
            original.crop((114, 46, 1074, 1966)).tobytes()
            == reverse.crop((176, 156, 1136, 2076)).tobytes(),
            "Changed old back design",
        )
    return BACK


def make_preview(front):
    """Show the finished proportions after cutting. This sheet never goes to the printer."""
    w, h = 414, 720
    ink, ivory, accent = "#111013", "#f5ede1", "#ebbc69"
    page = Image.new("RGB", (946, 880), ink)
    d = ImageDraw.Draw(page)

    def font(n):
        return ImageFont.truetype(str(m.borders.FONT_PATH), n)

    d.text((44, 28), "НАЙТ-СИТИ   /   ТАРО", fill=ivory, font=font(27))
    d.text((902, 40), "69 × 120  ММ", fill=accent, font=font(20), anchor="rm")
    for x, path, caption in [
        (44, front, "59   /   ДЕВЯТКА ЖЕЗЛОВ    ·    D"),
        (488, BACK, "РУБАШКА"),
    ]:
        with Image.open(path) as im:
            cut = im.crop((BLEED, BLEED, im.width - BLEED, im.height - BLEED))
            page.paste(cut.resize((w, h), Image.Resampling.LANCZOS), (x, 85))
        d.rectangle((x - 1, 84, x + w, 805), outline="#52443a")
        d.text((x, 826), caption, fill=accent if x == 44 else ivory, font=font(18))
    page.save(OUT / "preview.jpg", quality=96, subsampling=0)


def package(fronts, build, rows):
    archive = OUT / "cards-73x124.zip"
    members = {p.relative_to(OUT).as_posix(): p for p in [*fronts, BACK]}
    if build:
        tmp = archive.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w") as z:
            for name, src in members.items():
                z.writestr(zipfile.ZipInfo(name), src.read_bytes())
        tmp.replace(archive)
        make_preview(fronts[58])
    with zipfile.ZipFile(archive) as z:
        m.require(z.namelist() == list(members) and len(members) == 79, archive)
        for name, src in members.items():
            m.require(z.read(name) == src.read_bytes(), name)
    outputs = [
        *members.values(),
        archive,
        OUT / "preview.jpg",
        PDF / "deck-69x120.pdf",
        PDF / "deck-A4.pdf",
        PDF / "test-A4.pdf",
    ]
    record = {
        "selection_sha256": PICK_SHA,
        "legacy_back_sha256": BACK_SHA,
        "trim_mm": [69, 120],
        "bleed_mm": 2,
        "press_mm": [73, 124],
        "png_px": list(SIZE),
        "pixels_per_mm": PPM,
        "profile": "sRGB",
        "card_count": 78,
        "cards": rows,
        "sha256": {p.relative_to(ROOT).as_posix(): m.sha256(p) for p in outputs},
    }
    manifest = OUT / "manifest.json"
    if build:
        manifest.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    m.require(record == m.load_json(manifest), "Delivery checksum mismatch")
    print("Print files verified", archive, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Use deck-78.zip from release v1.0.0 instead of the local review gallery",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing PNGs, archive and PDFs without writing",
    )
    args = parser.parse_args()
    build = not args.check
    if args.archive:
        fronts, rows = release_faces(build, args.archive)
    else:
        folder, rows = sources()
        fronts = faces(build, folder, rows)
    back = reverse_card(build)
    if build:
        build_pdfs(fronts, back, PDF)
    verify_pdfs(fronts, back, PDF)
    package(fronts, build, rows)


if __name__ == "__main__":
    main()
