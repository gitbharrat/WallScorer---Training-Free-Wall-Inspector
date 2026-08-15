"""Fetch the public datasets WallScorer is measured against.

Nothing here trains anything.  The downloads exist so the deterministic
rules can be checked against real walls, real cracks and real plaster, and
so the false-positive rate can be measured on photographs nobody generated.

Every source is optional.  Whatever cannot be reached is reported and
skipped, and the synthetic benchmark still builds without any of it.
"""

import argparse
import importlib
import io
import json
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
MENDELEY_API = "https://data.mendeley.com/public-api/datasets/{code}"
TIMEOUT = 120
# Mendeley refuses the default urllib agent outright, with a bare 403.
HEADERS = {"User-Agent": "WallScorer/0.1 (dataset fetch)"}

SOURCES = {
    "bd3": {
        "kind": "huggingface",
        "repo": "chandrabhuma/building_defect_vqa",
        "folder": "raw/bd3",
        "license": "see the dataset card (BD3, Kottari et al.)",
        "note": "3,965 building-defect photographs with a category per image",
    },
    "wall_cracks": {
        "kind": "mendeley",
        "code": "hxrry6krs7",
        "folder": "raw/wall_cracks",
        "license": "CC BY 4.0",
        "note": "526 wall-crack photographs from residential buildings",
    },
    "construction_materials": {
        "kind": "mendeley",
        "code": "zv66h54b8j",
        "folder": "raw/construction_materials",
        "license": "CC BY 4.0",
        "note": "208 construction surfaces including gypsum and plaster coats",
    },
}


def _report(message):
    """Print one progress line."""
    print(message, flush=True)


def _label_of(row):
    """Folder name for one dataset row."""
    label = str(row.get("answer") or row.get("label") or "unlabelled")
    return label.strip().lower().replace(" ", "_") or "unlabelled"


def fetch_huggingface(spec, folder, limit):
    """Save a Hugging Face image dataset as labelled folders of PNGs."""
    try:
        hub = importlib.import_module("datasets")
        rows = hub.load_dataset(spec["repo"], split="train")
    except (ImportError, OSError, ValueError, ConnectionError) as error:
        return 0, str(error)
    saved = 0
    for index, row in enumerate(rows):
        if limit and saved >= limit:
            break
        image = row.get("image")
        if image is None:
            continue
        target = folder / _label_of(row)
        target.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(target / f"{index:05d}.png")
        saved += 1
    return saved, None


def _read(url):
    """Fetch a URL, identifying ourselves so the host does not refuse."""
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return response.read()


def _mendeley_files(code):
    """The file list a public Mendeley dataset publishes in its metadata."""
    payload = json.loads(_read(MENDELEY_API.format(code=code)).decode("utf-8"))
    return payload.get("files", [])


def _store(payload, name, folder):
    """Write a downloaded blob, unpacking it when it is a zip archive."""
    folder.mkdir(parents=True, exist_ok=True)
    if not name.lower().endswith(".zip"):
        (folder / name).write_bytes(payload)
        return 1
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = archive.namelist()
        archive.extractall(folder)
    return len(members)


def fetch_mendeley(spec, folder, limit):
    """Download every file of a public Mendeley dataset."""
    try:
        listing = _mendeley_files(spec["code"])
    except (urllib.error.URLError, OSError, ValueError) as error:
        return 0, str(error)
    saved = 0
    for entry in listing:
        if limit and saved >= limit:
            break
        link = entry.get("content_details", {}).get("download_url")
        if not link:
            continue
        saved += _store(_read(link), entry.get("filename", "file"), folder)
    return saved, None


FETCHERS = {"huggingface": fetch_huggingface, "mendeley": fetch_mendeley}


def _existing(folder):
    """Count files already downloaded into a folder."""
    if not folder.exists():
        return 0
    return sum(1 for item in folder.rglob("*") if item.is_file())


def fetch(name, spec, limit, dry_run):
    """Fetch one source and return a row describing the outcome."""
    folder = DATA_ROOT / spec["folder"]
    row = {
        "name": name,
        "folder": str(folder),
        "license": spec["license"],
        "note": spec["note"],
        "files": _existing(folder),
        "error": None,
    }
    if dry_run:
        row["error"] = "dry run"
    elif row["files"]:
        _report(f"  {name}: already present ({row['files']} files)")
    else:
        _report(f"  {name}: downloading...")
        row["files"], row["error"] = FETCHERS[spec["kind"]](spec, folder, limit)
        _report(f"  {name}: {row['error'] or str(row['files']) + ' files'}")
    return row


def write_summary(rows, path):
    """Record what was fetched, and under which licence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sources": rows}, indent=2), encoding="utf-8")
    lines = ["# Dataset licences", ""]
    lines += [f"- **{row['name']}** -- {row['license']}. {row['note']}" for row in rows]
    (path.parent / "LICENSES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser():
    """Arguments accepted by the downloader."""
    parser = argparse.ArgumentParser(description="Fetch the reference datasets.")
    parser.add_argument("--only", choices=sorted(SOURCES), help="fetch one source")
    parser.add_argument("--limit", type=int, default=0, help="cap files per source")
    parser.add_argument("--dry-run", action="store_true", help="list without fetching")
    return parser


def main(argv=None):
    """Fetch every configured source and write the summary."""
    args = build_parser().parse_args(argv)
    chosen = {args.only: SOURCES[args.only]} if args.only else SOURCES
    _report(f"fetching into {DATA_ROOT}")
    rows = [fetch(*item, args.limit, args.dry_run) for item in chosen.items()]
    write_summary(rows, DATA_ROOT / "dataset_summary.json")
    missing = [row["name"] for row in rows if row["error"]]
    if missing:
        _report(f"\nunavailable: {', '.join(missing)}")
        _report("the synthetic benchmark needs none of them: run build_dataset.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
