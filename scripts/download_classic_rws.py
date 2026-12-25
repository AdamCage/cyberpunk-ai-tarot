# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Download the 78 public-domain Rider-Waite 1910 scans into data/classic/.

Only files whose names start with "RWS Tarot 1910". Geldard, Roses & Lilies,
TaionWC, and vector redraws are rejected even if a title slips through.
Files already on disk with the expected byte size are skipped.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "classic"
API = "https://commons.wikimedia.org/w/api.php"
UA = (
    "cyberpunk-ai-tarot/1.0 "
    "(public-domain Rider-Waite 1910 scans for local LoRA training; Python-urllib)"
)
PREFIX = "File:RWS Tarot 1910"
BANNED = ("geldard", "roses", "lilies", "taionwc", ".svg")
EXPECTED = 78


def api_pages() -> list[dict]:
    params = {
        "action": "query",
        "generator": "categorymembers",
        "gcmtitle": "Category:Rider-Waite_tarot_deck",
        "gcmtype": "file",
        "gcmlimit": "500",
        "prop": "imageinfo",
        "iiprop": "url|mime|size",
        "format": "json",
    }
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as response:
        payload = json.load(response)
    if payload.get("continue"):
        raise SystemExit(f"category page was truncated: {payload['continue']}")
    pages = list(payload["query"]["pages"].values())
    return pages


def wanted(page: dict) -> bool:
    title = page.get("title", "")
    if not title.startswith(PREFIX):
        return False
    lowered = title.lower()
    if any(token in lowered for token in BANNED):
        return False
    info = (page.get("imageinfo") or [{}])[0]
    mime = (info.get("mime") or "").lower()
    url = info.get("url") or ""
    if mime == "image/svg+xml" or url.lower().endswith(".svg"):
        return False
    if "upload.wikimedia.org" not in url:
        return False
    return True


def download_one(item: dict) -> dict:
    dest: Path = item["dest"]
    size = int(item["size"])
    if dest.exists() and dest.stat().st_size == size and size > 0:
        return {"file": dest.name, "status": "skipped", "bytes": size}
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None
    for _attempt in range(4):
        req = urllib.request.Request(item["url"], headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                data = response.read()
            break
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in (429, 503):
                raise
            retry_after = int(exc.headers.get("Retry-After") or 90)
            print(
                f"rate limited on {dest.name}, sleeping {retry_after}s",
                flush=True,
            )
            time.sleep(retry_after + 2)
    else:
        raise RuntimeError(f"{dest.name}: download failed") from last_error
    if size and len(data) != size:
        raise RuntimeError(f"{dest.name}: got {len(data)} bytes, expected {size}")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return {"file": dest.name, "status": "downloaded", "bytes": len(data)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pages = [page for page in api_pages() if wanted(page)]
    if len(pages) != EXPECTED:
        titles = sorted(page["title"] for page in pages)
        raise SystemExit(
            f"expected {EXPECTED} RWS Tarot 1910 files, found {len(pages)}:\n"
            + "\n".join(titles)
        )
    jobs = []
    for page in pages:
        info = page["imageinfo"][0]
        name = page["title"].removeprefix("File:")
        if "/" in name or "\\" in name:
            raise SystemExit(f"unsafe filename: {name}")
        jobs.append(
            {
                "title": page["title"],
                "url": info["url"],
                "size": info.get("size") or 0,
                "dest": OUT / name,
            }
        )
    results = []
    for index, job in enumerate(jobs, start=1):
        result = download_one(job)
        results.append(result)
        print(
            f"{index:02}/{len(jobs)} {result['status']:12} {result['bytes']:8} {result['file']}",
            flush=True,
        )
        if result["status"] == "downloaded":
            time.sleep(1.5)
    downloaded = sum(1 for item in results if item["status"] == "downloaded")
    skipped = sum(1 for item in results if item["status"] == "skipped")
    on_disk = sorted(path.name for path in OUT.iterdir() if path.name.startswith("RWS Tarot 1910"))
    summary = {
        "expected": EXPECTED,
        "downloaded": downloaded,
        "skipped_existing": skipped,
        "on_disk": len(on_disk),
        "output": str(OUT),
    }
    (OUT / "_download.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if len(on_disk) != EXPECTED:
        raise SystemExit(f"data/classic has {len(on_disk)} RWS Tarot 1910 files")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
