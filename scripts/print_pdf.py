"""Lossless 69 × 120 mm duplex tarot PDFs, with 2 mm of bleed on each edge."""

import tempfile
from pathlib import Path

from PIL import Image
from reportlab import rl_config
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfdoc import PDFArray, PDFDictionary, PDFName, PDFStream
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

FONT = "RussoOne"
FONT_PATH = Path(__file__).resolve().parents[1] / "data/RussoOne-Regular.ttf"
WIDTH, HEIGHT = 73, 124
BLEED = 2
PIXELS = (18 * WIDTH, 18 * HEIGHT)
SHEET_W = 210
# Bottom-left of each bleed rectangle in mm. Read the top row first.
SLOTS = [(26, 154.5), (111, 154.5), (26, 18.5), (111, 18.5)]
TEST_POSITIONS = (1, 23, 59, 78)


def _document(path: Path, title: str, back: Path, **layout) -> Canvas:
    canvas = Canvas(
        str(path),
        pdfVersion=(1, 7),
        pageCompression=1,
        invariant=1,
        lang="ru-RU",
        **layout,
    )
    canvas.setAuthor("AdamCage")
    canvas.setTitle("Найт-Сити / Таро / " + title)
    canvas.setViewerPreference("PrintScaling", "None")
    canvas.setViewerPreference("Duplex", "DuplexFlipLongEdge")
    # ReportLab embeds RGB PNGs as DeviceRGB. Set the deck's common sRGB
    # profile as the page default, without converting any image samples.
    with Image.open(back) as im:
        profile = im.info.get("icc_profile")
    if profile:
        stream = PDFStream(PDFDictionary({"N": 3}), profile)
        space = PDFArray([PDFName("ICCBased"), canvas._doc.Reference(stream)])
        canvas._doc.Reference(space, "DeckRGB")
    return canvas


def _place(canvas: Canvas, image: Path, x: float, y: float):
    # Reuse the same image object on every reverse. Never mirror the artwork.
    if "DeckRGB" in canvas._doc.idToObject:
        canvas._colorsUsed["DeckRGB"] = "DefaultRGB"
    canvas.drawImage(str(image), x * mm, y * mm, WIDTH * mm, HEIGHT * mm)


def _singles(path: Path, fronts: list[Path], back: Path):
    canvas = _document(
        path,
        "78 карт / 69 × 120 мм",
        back,
        pagesize=(WIDTH * mm, HEIGHT * mm),
        bleedBox=(0, 0, WIDTH * mm, HEIGHT * mm),
        trimBox=(
            BLEED * mm,
            BLEED * mm,
            (WIDTH - BLEED) * mm,
            (HEIGHT - BLEED) * mm,
        ),
    )
    for front in fronts:
        for side in (front, back):
            _place(canvas, side, 0, 0)
            canvas.showPage()
    canvas.save()


def _marks(canvas: Canvas, x: float, y: float):
    # Trim-aligned strokes occupy only the gutter, 1 to 5 mm beyond bleed.
    canvas.setLineWidth(0.1 * mm)
    for dx, sx in [(0, -1), (WIDTH, 1)]:
        for dy, sy in [(0, -1), (HEIGHT, 1)]:
            cx, cy = x + dx, y + dy
            tx, ty = (cx - sx * BLEED) * mm, (cy - sy * BLEED) * mm
            canvas.line((cx + sx) * mm, ty, (cx + sx * 5) * mm, ty)
            canvas.line(tx, (cy + sy) * mm, tx, (cy + sy * 5) * mm)


def _calibration(canvas: Canvas, reverse: bool):
    # Off-centre targets make an incorrect short-edge flip easy to spot.
    canvas.setLineWidth(0.12 * mm)
    for x, y in [(14, 235), (196, 76)]:
        if reverse:
            canvas.circle((SHEET_W - x) * mm, y * mm, 0.45 * mm, stroke=0, fill=1)
        else:
            for r in (1, 2, 4):
                canvas.circle(x * mm, y * mm, r * mm)
            canvas.line((x - 5) * mm, y * mm, (x + 5) * mm, y * mm)
            canvas.line(x * mm, (y - 5) * mm, x * mm, (y + 5) * mm)
    canvas.setFont(FONT, 7.5)
    canvas.drawString(26 * mm, 285.5 * mm, "ПРОБА   /   ПЕРЕВОРОТ ПО ДЛИННОЙ СТОРОНЕ")
    canvas.drawRightString(184 * mm, 285.5 * mm, "МАСШТАБ   100 %")
    if not reverse:
        canvas.line(80 * mm, 9 * mm, 130 * mm, 9 * mm)
        for i in range(51):
            x = (80 + i) * mm
            tick = 2.5 if i % 10 == 0 else 1.65 if i % 5 == 0 else 0.9
            canvas.line(x, 9 * mm, x, (9 + tick) * mm)
        canvas.drawString(134 * mm, 9 * mm, "50 мм")


def _sheet(path: Path, fronts: list[Path], back: Path, *, test: bool = False):
    canvas = _document(path, "Проба A4" if test else "78 карт / A4", back, pagesize=A4)
    if test:
        fronts = [fronts[position - 1] for position in TEST_POSITIONS]
    total = (len(fronts) + 3) // 4
    for index in range(total):
        group = fronts[index * 4 : index * 4 + 4]
        for reverse in (False, True):
            for image, (x, y) in zip(group, SLOTS):
                if reverse:
                    _place(canvas, back, SHEET_W - x - WIDTH, y)
                else:
                    _place(canvas, image, x, y)
                    _marks(canvas, x, y)
            if test:
                _calibration(canvas, reverse)
            canvas.setFont(FONT, 7.5)
            canvas.setFillGray(0.18)
            side = "ОБОРОТ" if reverse else "ЛИЦО"
            canvas.drawString(26 * mm, 9 * mm, "НАЙТ-СИТИ   /   " + side)
            if test:
                label = (
                    "ТОЧКИ В ЦЕНТРАХ МИШЕНЕЙ НА ПРОСВЕТ" if reverse else "69 × 120 мм"
                )
            else:
                label = f"100 %      /      ЛИСТ   {index + 1:02d}   ИЗ   {total}"
            canvas.drawRightString(184 * mm, 9 * mm, label)
            canvas.showPage()
    canvas.save()


def build_pdfs(fronts: list[Path], back: Path, out: Path) -> None:
    """Create three print jobs from the 78 ordered fronts and one common back."""
    if len(fronts) != 78:
        raise ValueError(f"Expected 78 ordered faces, got {len(fronts)}")
    for path in [*fronts, back]:
        with Image.open(path) as im:
            if (im.format, im.mode, im.size) != ("PNG", "RGB", PIXELS):
                raise ValueError(f"Expected {PIXELS} RGB PNG at {path}")
    if FONT not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(FONT, str(FONT_PATH)))
    out.mkdir(parents=True, exist_ok=True)
    # Binary Flate streams keep every pixel while avoiding ASCII85 expansion.
    previous = rl_config.useA85
    try:
        rl_config.useA85 = 0
        with tempfile.TemporaryDirectory(dir=out) as temp:
            stage = Path(temp)
            _sheet(stage / "test-A4.pdf", fronts, back, test=True)
            _singles(stage / "deck-69x120.pdf", fronts, back)
            _sheet(stage / "deck-A4.pdf", fronts, back)
            for pdf in stage.glob("*.pdf"):
                pdf.replace(out / pdf.name)
    finally:
        rl_config.useA85 = previous
