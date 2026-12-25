"""Verify the press files against source pixels and physical sizes, without the layout code."""

import hashlib
import math
from collections import Counter
from pathlib import Path

from PIL import Image
from pypdf import PdfReader
from pypdf.filters import decode_stream_data

PT = 72 / 25.4
SIZE = (1314, 2232)
SLOTS = ((26, 154.5), (111, 154.5), (26, 18.5), (111, 18.5))
IDENTITY = (1, 0, 0, 1, 0, 0)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _pixels(path, profile):
    with Image.open(path) as image:
        _require(
            image.format == "PNG" and image.mode == "RGB" and image.size == SIZE,
            f"{path} must be a {SIZE} RGB PNG",
        )
        _require(image.info.get("icc_profile") == profile, f"ICC mismatch in {path}")
        return hashlib.sha256(image.tobytes()).digest()


def _image_hash(obj, cache):
    ref = obj.indirect_reference
    key = (ref.idnum, ref.generation)
    if key not in cache:
        filters = obj.get("/Filter", [])
        if isinstance(filters, str):
            filters = [filters]
        _require(
            obj.get("/Subtype") == "/Image"
            and obj.get("/ColorSpace") == "/DeviceRGB"
            and obj.get("/BitsPerComponent") == 8
            and (obj.get("/Width"), obj.get("/Height")) == SIZE
            and set(filters) <= {"/ASCII85Decode", "/FlateDecode"}
            and not {"/Decode", "/SMask", "/Mask", "/ImageMask"}.intersection(obj),
            f"Expected an unmasked, lossless RGB image for XObject {key}",
        )
        # get_data() keeps the whole uncompressed deck in the reader's object cache.
        cache[key] = hashlib.sha256(decode_stream_data(obj)).digest()
    return cache[key]


def _concat(parent, local):
    a, b, c, d, x, y = parent
    p, q, r, s, u, v = map(float, local)
    return (
        a * p + c * q,
        b * p + d * q,
        a * r + c * s,
        b * r + d * s,
        a * u + c * v + x,
        b * u + d * v + y,
    )


def _mm(points):
    # ReportLab serializes points at finite precision. 0.001 mm is under 1/50 pixel.
    return tuple(round(float(value) / PT, 3) for value in points)


def _marks(x, y):
    # The axes are 2 mm inside the bleed. The marks stop 1 mm outside it.
    for u in (x + 2, x + 71):
        for v in (y - 5, y + 125):
            yield ((u, v), (u, v + 4))
    for v in (y + 2, y + 122):
        for u in (x - 5, x + 74):
            yield ((u, v), (u + 4, v))


def _calibration(lines, circles, reverse):
    # The long-edge flip reflects both reference points around x = 105 mm.
    for x, y in ((14, 235), (196, 76)):
        if reverse:
            _require(circles[(210 - x, y, 0.45, b"f*")] == 1, "Missing register dot")
        else:
            _require(
                lines[((x - 5, y), (x + 5, y))] == lines[((x, y - 5), (x, y + 5))] == 1,
                "Missing register cross",
            )
            for radius in (1, 2, 4):
                _require(circles[(x, y, radius, b"S")] == 1, "Missing register target")
    if not reverse:
        _require(lines[((80, 9), (130, 9))] == 1, "Incorrect 50 mm scale")
        for i in range(51):
            height = 2.5 if i % 10 == 0 else 1.65 if i % 5 == 0 else 0.9
            tick = ((80 + i, 9), (80 + i, round(9 + height, 3)))
            _require(lines[tick] == 1, f"Incorrect tick at {i} mm")


def _page(page, expected, cache, profile, *, sheet, reverse, test):
    full = (0, 0, 210, 297) if sheet else (0, 0, 73, 124)
    _require(_mm(page.mediabox) == _mm(page.cropbox) == full, "Page size or crop")
    _require(page.rotation == 0 and page.user_unit == 1, "Rotated or scaled page")
    _require(not page.get("/Annots"), "Unexpected annotations")
    resources = page["/Resources"]
    if profile:
        kind, ref = resources["/ColorSpace"]["/DefaultRGB"]
        icc = ref.get_object()
        _require(
            kind == "/ICCBased" and icc["/N"] == 3 and icc.get_data() == profile,
            "Incorrect RGB profile",
        )
    if not sheet:
        _require(_mm(page["/BleedBox"]) == full, "Incorrect BleedBox")
        _require(_mm(page["/TrimBox"]) == (2, 2, 71, 122), "Incorrect TrimBox")

    pending = dict(expected)
    stack, lines, circles = [], Counter(), Counter()
    matrix = IDENTITY
    path = []
    for args, op in page.get_contents().operations:
        if op == b"q":
            stack.append(matrix)
        elif op == b"Q":
            _require(stack, "Graphics state stack underflow")
            matrix = stack.pop()
        elif op == b"cm":
            matrix = _concat(matrix, args)
        elif op == b"Do":
            w, skew_y, skew_x, h, x, y = _mm(matrix)
            _require(
                (w, skew_y, skew_x, h) == (73, 0, 0, 124),
                f"Image scale or skew {matrix}",
            )
            _require(
                (x, y) == next(iter(pending), None),
                f"Unexpected placement or order at {(x, y)} mm",
            )
            image = resources["/XObject"][args[0]]
            _require(
                _image_hash(image, cache) == pending.pop((x, y)),
                f"Wrong image at {(x, y)} mm",
            )
        elif op in {b"W", b"W*", b"INLINE IMAGE", b"gs", b"sh"}:
            raise ValueError(f"Unexpected clipping, effect or inline art {op}")
        elif not sheet:
            _require(op in {b"BT", b"ET", b"Tf", b"TL"}, f"Extra content on card {op}")
        elif op == b"Tm":
            y = _mm(_concat(matrix, args)[4:])[1]
            _require(y < 14 or y > 282, "Caption outside header and footer")
        elif op == b"w":
            _require(0 < _mm(args)[0] <= 0.2, "Invalid mark thickness")
        elif op in {b"m", b"l", b"c"}:
            point = _mm(_concat(matrix, (1, 0, 0, 1, *args[-2:]))[4:])
            if op == b"m":
                path = [point]
            else:
                path.append(point)
        elif op == b"S" and len(path) == 2:
            start, end = sorted(path)
            lines[(start, end)] += 1
            for x, y in expected:
                _require(
                    end[0] < x
                    or start[0] > x + 73
                    or max(start[1], end[1]) < y
                    or min(start[1], end[1]) > y + 124,
                    f"Printer mark intersects bleed at {(x, y)} mm",
                )
            path = []
        elif op in {b"S", b"f*"} and len(path) == 5:
            # ReportLab's four Bezier end points are the circle's extrema.
            xs, ys = zip(*path)
            cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
            circles[(cx, cy, round(max(xs) - cx, 3), op)] += 1
            path = []
        elif op == b"n":
            path = []
        else:
            _require(
                op in {b"BT", b"ET", b"Tf", b"TL", b"Tj", b"T*", b"g"},
                f"Unexpected sheet content {op}",
            )
    _require(
        not stack and not pending,
        f"Unbalanced graphics state or missing slots {list(pending)}",
    )
    if sheet:
        for slot in SLOTS:
            for mark in _marks(*slot):
                count = int(not reverse and slot in expected)
                _require(lines[mark] == count, f"Incorrect trim mark {mark}")
        if test:
            _calibration(lines, circles, reverse)
        strokes = 8 * len(expected) + (56 if test else 0)
        _require(lines.total() == (0 if reverse else strokes), "Extra printer marks")
        targets = 2 if reverse else 6
        _require(circles.total() == (targets if test else 0), "Extra register targets")


def _verify(path, hashes, back, profile, *, sheet=False, test=False):
    per_page = 4 if sheet else 1
    count = 2 * math.ceil(len(hashes) / per_page)
    with path.open("rb") as stream:
        doc = PdfReader(stream, strict=True)
        _require(len(doc.pages) == count, f"{path.name} must contain {count} pages")
        prefs = doc.trailer["/Root"]["/ViewerPreferences"]
        _require(
            prefs.get("/PrintScaling") == "/None"
            and prefs.get("/Duplex") == "/DuplexFlipLongEdge",
            f"{path.name} print preferences",
        )
        cache = {}
        for i, page in enumerate(doc.pages):
            reverse = i % 2 == 1
            first = (i // 2) * per_page
            expected = {}
            for j, digest in enumerate(hashes[first : first + per_page]):
                x, y = SLOTS[j] if sheet else (0, 0)
                if reverse and sheet:
                    x = 210 - x - 73
                expected[x, y] = back if reverse else digest
            try:
                _page(
                    page,
                    expected,
                    cache,
                    profile,
                    sheet=sheet,
                    reverse=reverse,
                    test=test,
                )
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path.name} page {i + 1}: {exc}") from exc


def verify_pdfs(fronts: list[Path], back: Path, out: Path) -> None:
    """Verify every printed card, including the two-card final sheet and the test sheet."""
    _require(len(fronts) == 78, "Expected 78 ordered fronts")
    with Image.open(back) as im:
        profile = im.info.get("icc_profile")
    faces = [_pixels(path, profile) for path in fronts]
    reverse = _pixels(back, profile)
    _require(len(set(faces + [reverse])) == 79, "Duplicate print source")
    _verify(out / "deck-69x120.pdf", faces, reverse, profile)
    _verify(out / "deck-A4.pdf", faces, reverse, profile, sheet=True)
    samples = [faces[i - 1] for i in (1, 23, 59, 78)]
    _verify(out / "test-A4.pdf", samples, reverse, profile, sheet=True, test=True)
