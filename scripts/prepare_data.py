#!/usr/bin/env python3
"""Fetch a text corpus from the HuggingFace Hub into data/.

Default corpus (the one nawa trains on):
    python scripts/prepare_data.py                      # TinyStories, 19 MB

Other:
    python scripts/prepare_data.py --dataset tinyshakespeare
    python scripts/prepare_data.py --dataset tinystories-train --max-bytes 100MB
    python scripts/prepare_data.py --list
    python scripts/prepare_data.py --force               # re-download

Downloads go through huggingface_hub:

  * Full files use hf_hub_download(), so they land in the shared Hub cache
    (~/.cache/huggingface/hub) with resume support, etag validation and a
    progress bar. A hardlink puts them in data/ under a stable filename,
    so the cache is the source of truth and data/ stays cheap.
  * Partial files (--max-bytes) stream through HfFileSystem using HTTP range
    requests, because hf_hub_download() cannot fetch a prefix of a 1.9 GB file.

data/meta-<dataset>.json records exactly what was fetched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfFileSystem, hf_hub_download
from huggingface_hub.utils import HfHubHTTPError

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# ---------------------------------------------------------------------------
# Corpus registry (all hosted on the HuggingFace Hub)
#
# `size` is the exact byte length, checked after download.
# `sha256` is only present where the Hub publishes an LFS object hash; it is
#   skipped for truncated downloads, where the hash cannot match by definition.
# `doc_separator` matters: for corpora made of many independent documents we
#   later insert this marker between them. Without boundaries a model learns to
#   run one document straight into the next, which looks like a model bug later.
# ---------------------------------------------------------------------------
SOURCES = {
    "tinyshakespeare": {
        "hf_repo": "Trelis/tiny-shakespeare",
        "hf_file": "input.txt",
        "filename": "tinyshakespeare.txt",
        "size": 1_115_394,
        "sha256": None,  # stored as a git blob, not LFS: no sha256 on the Hub
        "doc_separator": None,
        "license": "Public domain (Shakespeare)",
        "note": "1.1 MB of Shakespeare, one continuous text. Small enough to "
                "overfit in minutes; good for proving the pipeline, not for a real model.",
    },
    "tinystories": {
        "hf_repo": "roneneldan/TinyStories",
        "hf_file": "TinyStories-valid.txt",
        "filename": "tinystories.txt",
        "size": 19_447_282,
        "sha256": "94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4",
        "doc_separator": "<|endoftext|>",
        "license": "CDLA-Sharing-1.0",
        "note": "19 MB of simple-English children's stories (~22k of them), separated "
                "by a literal <|endoftext|> line. This is the dataset's validation "
                "split, used here as a compact training corpus: large enough to learn "
                "from, small enough to train on a CPU.",
    },
    "tinystories-train": {
        "hf_repo": "roneneldan/TinyStories",
        "hf_file": "TinyStories-train.txt",
        "filename": "tinystories-train.txt",
        "size": 1_924_281_556,
        "sha256": "c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f",
        "doc_separator": "<|endoftext|>",
        "license": "CDLA-Sharing-1.0",
        "note": "The full 1.9 GB training split. Use --max-bytes to take a prefix; "
                "a 100-200 MB slice is plenty for a model this size.",
    },
}


def parse_size(value: str) -> int:
    """'100MB' -> 100_000_000. Accepts B, KB, MB, GB (decimal, like disk vendors)."""
    value = value.strip().upper().replace(" ", "")
    units = {"B": 1, "KB": 1_000, "MB": 1_000_000, "GB": 1_000_000_000}
    for suffix in ("GB", "MB", "KB", "B"):
        if value.endswith(suffix):
            return int(float(value[: -len(suffix)]) * units[suffix])
    return int(value)  # bare number = bytes


def human(n: float) -> str:
    if n < 1000:
        return f"{int(n)} B"
    for unit in ("KB", "MB", "GB"):
        n /= 1000
        if n < 1000 or unit == "GB":
            return f"{n:.1f} {unit}"
    return f"{n:.1f} GB"


def link_or_copy(src: Path, dest: Path) -> None:
    """Hardlink from the Hub cache into data/ when possible, else copy.

    The Hub stores snapshots as symlinks into a shared blobs/ directory, and
    those links are *relative* to the snapshot folder. Linking the symlink
    itself would leave a dangling link in data/, so resolve to the real blob
    first. A broken symlink also reports exists() == False, hence is_symlink().
    """
    real = src.resolve()
    if dest.is_symlink() or dest.exists():
        dest.unlink()
    try:
        os.link(real, dest)
    except OSError:
        shutil.copy2(real, dest)


def fetch_full(spec: dict, force: bool) -> Path:
    """Download a complete file via the Hub cache and link it into data/."""
    cached = hf_hub_download(
        repo_id=spec["hf_repo"],
        filename=spec["hf_file"],
        repo_type="dataset",
        force_download=force,
    )
    return Path(cached)


def fetch_partial(spec: dict, dest: Path, max_bytes: int) -> bool:
    """Stream the first max_bytes of a large file via HTTP range requests."""
    fs = HfFileSystem()
    remote = f"datasets/{spec['hf_repo']}/{spec['hf_file']}"

    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    started = time.monotonic()
    last_report = 0.0
    interactive = sys.stderr.isatty()

    with fs.open(remote, "rb") as src, dest.open("wb") as out:
        while written < max_bytes:
            chunk = src.read(min(1 << 20, max_bytes - written))
            if not chunk:
                break
            out.write(chunk)
            written += len(chunk)

            now = time.monotonic()
            if interactive and now - last_report >= 0.25:
                last_report = now
                rate = written / max(now - started, 1e-6)
                sys.stderr.write(
                    f"\r  {human(written)} / {human(max_bytes)}  "
                    f"({100.0 * written / max_bytes:5.1f}%)  {human(rate)}/s   "
                )
                sys.stderr.flush()

    if interactive:
        sys.stderr.write("\r" + " " * 70 + "\r")

    truncated = written >= max_bytes
    if truncated:
        trim_to_document(dest, spec["doc_separator"])
    return truncated


def trim_to_document(path: Path, separator: str | None) -> None:
    """Cut a truncated file back to a complete document.

    With an explicit marker (<|endoftext|>) we cut right after its last
    occurrence, so the corpus never ends mid-story. Otherwise we fall back to
    the last newline.
    """
    size = path.stat().st_size
    window = 1 << 20
    with path.open("rb+") as fh:
        fh.seek(max(0, size - window))
        tail = fh.read()

        if separator:
            marker = separator.encode("utf-8")
            cut = tail.rfind(marker)
            if cut != -1:
                end = cut + len(marker)
                if end < len(tail) and tail[end:end + 1] == b"\n":
                    end += 1
                fh.truncate(size - (len(tail) - end))
                return

        cut = tail.rfind(b"\n")
        if cut == -1:
            return
        fh.truncate(size - (len(tail) - cut - 1))


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def describe(text: str, spec: dict) -> dict:
    vocab = sorted(set(text))
    separator = spec["doc_separator"]
    return {
        "chars": len(text),
        "lines": text.count("\n") + (0 if text.endswith("\n") else 1),
        "documents": (text.count(separator) + 1) if separator else None,
        "vocab_size": len(vocab),
        "vocab": "".join(vocab),
        "doc_separator": separator,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=sorted(SOURCES), default="tinystories")
    parser.add_argument("--max-bytes", type=parse_size, default=None,
                        help="Cap the download, e.g. 100MB (default: full corpus)")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--list", action="store_true", help="Show available corpora and exit")
    args = parser.parse_args()

    if args.list:
        print(f"{'name':<20} {'size':>9}  {'source':<48} license")
        for name, spec in SOURCES.items():
            source = f"{spec['hf_repo']}/{spec['hf_file']}"
            print(f"{name:<20} {human(spec['size']):>9}  {source:<48} {spec['license']}")
        return 0

    spec = SOURCES[args.dataset]
    dest = args.data_dir / spec["filename"]
    meta_path = args.data_dir / f"meta-{args.dataset}.json"

    print(f"corpus   : {args.dataset}")
    print(f"source   : hf://datasets/{spec['hf_repo']}/{spec['hf_file']}")
    print(f"license  : {spec['license']}")
    print(f"target   : {dest}")

    truncated = False
    try:
        if (dest.is_symlink() or dest.exists()) and not args.force:
            print(f"status   : already present ({human(dest.stat().st_size)}), use --force to replace")
            # Recover `truncated` so checksum reporting stays honest.
            truncated = dest.stat().st_size < spec["size"] and args.max_bytes is not None
        elif args.max_bytes is not None:
            print(f"status   : streaming first {human(args.max_bytes)} via HfFileSystem...")
            truncated = fetch_partial(spec, dest, args.max_bytes)
            print(f"status   : wrote {human(dest.stat().st_size)}"
                  f"{' (cut at a document boundary)' if truncated else ''}")
        else:
            print("status   : downloading via hf_hub_download()...")
            cached = fetch_full(spec, args.force)
            link_or_copy(cached, dest)
            print(f"status   : linked {human(dest.stat().st_size)} from the Hub cache")
    except (HfHubHTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"\nerror    : fetch failed: {exc}", file=sys.stderr)
        return 1

    # ---- integrity ---------------------------------------------------------
    actual_size = dest.stat().st_size
    if not truncated and actual_size != spec["size"]:
        print(f"size     : MISMATCH (expected {spec['size']} B, got {actual_size} B)",
              file=sys.stderr)
        return 1
    print(f"size     : OK ({actual_size:,} B)")

    digest = sha256_of(dest)
    if truncated:
        print("checksum : skipped (partial download)")
    elif spec["sha256"] is None:
        print(f"checksum : sha256 {digest} (no upstream hash published)")
    elif digest == spec["sha256"]:
        print("checksum : OK (sha256 matches the Hub's LFS object)")
    else:
        print("checksum : MISMATCH", file=sys.stderr)
        print(f"  expected {spec['sha256']}", file=sys.stderr)
        print(f"  got      {digest}", file=sys.stderr)
        return 1

    # ---- stats -------------------------------------------------------------
    text = dest.read_text(encoding="utf-8")
    stats = describe(text, spec)

    print()
    print(f"characters: {stats['chars']:,}")
    print(f"lines     : {stats['lines']:,}")
    if stats["documents"]:
        print(f"documents : {stats['documents']:,} "
              f"(separated by {stats['doc_separator']!r})")
    print(f"vocab     : {stats['vocab_size']} unique characters")
    print(f"            {stats['vocab'][:80]!r}{'...' if stats['vocab_size'] > 80 else ''}")
    print(f"tokens    : ~{stats['chars']:,} at character level "
          f"(a BPE tokenizer will give roughly 3-4x fewer)")
    print()
    print("first 300 characters:")
    print("-" * 60)
    print(text[:300])
    print("-" * 60)

    meta = {
        "dataset": args.dataset,
        "file": spec["filename"],
        "hf_repo": spec["hf_repo"],
        "hf_file": spec["hf_file"],
        "license": spec["license"],
        "note": spec["note"],
        "sha256": digest,
        "expected_sha256": spec["sha256"],
        "bytes": actual_size,
        "truncated": truncated,
        "prepared_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **stats,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    try:
        shown = meta_path.relative_to(ROOT)
    except ValueError:
        shown = meta_path
    print(f"\nwrote {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
