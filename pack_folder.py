# pack_folder.py
from __future__ import annotations

import argparse
import fnmatch
import os
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set, Tuple


DEFAULT_EXCLUDE_DIRS = {
    ".git",
    "__pycache__",
    ".idea",
    ".vscode",
    ".venv",
    "venv",
    "env",
    "runs",
    "artifacts",
}

DEFAULT_EXCLUDE_GLOBS = [
    "*.pyc",
    "*.pyo",
    "*.log",
]


@dataclass
class SkipItem:
    rel_path: str
    abs_path: str
    reason: str


def _split_csv(value: Optional[str]) -> List[str]:
    if not value:
        return []
    parts = [p.strip() for p in value.split(",")]
    return [p for p in parts if p]


def _parse_exts(value: Optional[str]) -> Optional[Set[str]]:
    """
    Returns a set of lowercase extensions like {'.jpg', '.png'} or None if not specified.
    Accepts '.jpg,.png' or 'jpg,png'.
    """
    items = _split_csv(value)
    if not items:
        return None
    out: Set[str] = set()
    for it in items:
        it = it.strip().lower()
        if not it:
            continue
        if not it.startswith("."):
            it = "." + it
        out.add(it)
    return out or None


def _matches_any_glob(name: str, globs: Sequence[str]) -> bool:
    for pat in globs:
        if fnmatch.fnmatch(name, pat):
            return True
    return False


def _should_exclude_dir(dir_name: str, exclude_dirs: Set[str]) -> bool:
    return dir_name in exclude_dirs


def iter_files(
    root: Path,
    recursive: bool,
    exclude_dirs: Set[str],
    exclude_globs: Sequence[str],
    include_exts: Optional[Set[str]],
) -> Iterable[Tuple[Path, str]]:
    """
    Yields (absolute_path, relative_posix_path) for files to include.
    relative path is rooted at `root` and uses forward slashes for ZIP portability.
    """
    root = root.resolve()

    if recursive:
        # Use os.walk to prune excluded directories efficiently.
        for dirpath, dirnames, filenames in os.walk(root):
            # Prune excluded dirs in-place
            dirnames[:] = [d for d in dirnames if not _should_exclude_dir(d, exclude_dirs)]

            base = Path(dirpath)
            for fn in filenames:
                if _matches_any_glob(fn, exclude_globs):
                    continue
                p = base / fn
                if not p.is_file():
                    continue
                if include_exts is not None and p.suffix.lower() not in include_exts:
                    continue

                rel = p.relative_to(root).as_posix()
                yield p, rel
    else:
        for p in root.iterdir():
            if p.is_dir():
                continue
            if not p.is_file():
                continue
            if _matches_any_glob(p.name, exclude_globs):
                continue
            if include_exts is not None and p.suffix.lower() not in include_exts:
                continue
            rel = p.relative_to(root).as_posix()
            yield p, rel


def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def human_bytes(n: int) -> str:
    # Simple human-readable size
    units = ["B", "KB", "MB", "GB", "TB"]
    f = float(n)
    for u in units:
        if f < 1024.0 or u == units[-1]:
            if u == "B":
                return f"{int(f)} {u}"
            return f"{f:.2f} {u}"
        f /= 1024.0
    return f"{n} B"


def build_names(zip_name: Optional[str], txt_name: Optional[str]) -> Tuple[str, str]:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    zn = zip_name.strip() if zip_name else f"archive_{ts}.zip"
    tn = txt_name.strip() if txt_name else f"filelist_{ts}.txt"
    if not zn.lower().endswith(".zip"):
        zn += ".zip"
    if not tn.lower().endswith(".txt"):
        tn += ".txt"
    return zn, tn


def write_filelist_txt(txt_path: Path, rows: List[Tuple[str, str]]) -> None:
    # UTF-8 with BOM for Windows Notepad compatibility
    txt_path.write_text(
        "\n".join([f"{rel} | {abs_path}" for rel, abs_path in rows]) + ("\n" if rows else ""),
        encoding="utf-8-sig",
        errors="strict",
    )


def create_zip(
    zip_path: Path,
    items: List[Tuple[Path, str]],
) -> None:
    # Use DEFLATED compression if available (it is in stdlib zlib builds)
    compression = zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(zip_path, "w", compression=compression, compresslevel=6) as zf:
        for abs_path, rel_posix in items:
            # zipfile expects arcname with forward slashes for portability
            zf.write(abs_path, arcname=rel_posix)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pack a folder into a ZIP and write a file list (relative | absolute) as UTF-8-SIG."
    )
    parser.add_argument("--root", default=".", help='Root folder to pack (default: ".")')
    parser.add_argument("--outdir", default="artifacts", help='Output directory under root (default: "artifacts")')
    parser.add_argument("--zip-name", default=None, help="Output zip filename (default: archive_YYYYMMDD_HHMMSS.zip)")
    parser.add_argument("--txt-name", default=None, help="Output txt filename (default: filelist_YYYYMMDD_HHMMSS.txt)")
    parser.add_argument("--no-recursive", action="store_true", help="Disable recursion (only pack root-level files)")
    parser.add_argument(
        "--include-ext",
        default=None,
        help='Only include these extensions (comma-separated), e.g. ".jpg,.png,.json" or "jpg,png,json"',
    )
    parser.add_argument(
        "--exclude-dirs",
        default=None,
        help='Comma-separated dir names to exclude (default includes .git,__pycache__,.idea,.vscode,.venv,venv,env,runs,artifacts)',
    )
    parser.add_argument(
        "--exclude-globs",
        default=None,
        help='Comma-separated file globs to exclude (default: "*.pyc,*.pyo,*.log")',
    )
    parser.add_argument(
        "--include-logs",
        action="store_true",
        help='Include *.log (overrides default exclusion of "*.log")',
    )

    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    if not root.exists() or not root.is_dir():
        print(f"[ERROR] root does not exist or is not a directory: {root}", file=sys.stderr)
        return 1

    recursive = not args.no_recursive

    exclude_dirs = set(DEFAULT_EXCLUDE_DIRS)
    user_ex_dirs = _split_csv(args.exclude_dirs)
    if user_ex_dirs:
        exclude_dirs = set(user_ex_dirs)

    exclude_globs = list(DEFAULT_EXCLUDE_GLOBS)
    user_ex_globs = _split_csv(args.exclude_globs)
    if user_ex_globs:
        exclude_globs = user_ex_globs

    if args.include_logs:
        # Remove "*.log" from exclusion if present
        exclude_globs = [g for g in exclude_globs if g.lower() != "*.log"]

    include_exts = _parse_exts(args.include_ext)

    outdir = (root / args.outdir).resolve()
    safe_mkdir(outdir)

    zip_name, txt_name = build_names(args.zip_name, args.txt_name)
    zip_path = outdir / zip_name
    txt_path = outdir / txt_name

    included: List[Tuple[Path, str]] = []
    filelist_rows: List[Tuple[str, str]] = []
    skipped: List[SkipItem] = []

    # Collect files, checking access/lock issues early where possible
    for abs_path, rel_posix in iter_files(
        root=root,
        recursive=recursive,
        exclude_dirs=exclude_dirs,
        exclude_globs=exclude_globs,
        include_exts=include_exts,
    ):
        try:
            # Basic readability check; also catches some locked/permission cases.
            with abs_path.open("rb") as f:
                f.read(1)
        except Exception as e:
            skipped.append(SkipItem(rel_posix, str(abs_path), f"unreadable/locked: {e.__class__.__name__}"))
            continue

        included.append((abs_path, rel_posix))
        filelist_rows.append((rel_posix, str(abs_path)))

    if not included:
        # Still write an empty filelist for traceability
        write_filelist_txt(txt_path, filelist_rows)
        print("[INFO] No files included (after exclusions/filters).")
        print(f"[INFO] TXT saved: {txt_path}")
        print(f"[INFO] Skipped: {len(skipped)}")
        return 0

    # Create ZIP (hard failure -> exit 1)
    try:
        create_zip(zip_path, included)
    except Exception as e:
        print(f"[ERROR] ZIP creation failed: {zip_path}", file=sys.stderr)
        print(f"[ERROR] Reason: {e.__class__.__name__}: {e}", file=sys.stderr)
        return 1

    # Write TXT list
    write_filelist_txt(txt_path, filelist_rows)

    # Summaries
    zip_size = zip_path.stat().st_size if zip_path.exists() else 0
    print("=== Pack Summary ===")
    print(f"Root          : {root}")
    print(f"Recursive     : {recursive}")
    print(f"Included files: {len(included)}")
    print(f"ZIP           : {zip_path} ({human_bytes(zip_size)})")
    print(f"TXT           : {txt_path} (utf-8-sig)")
    print(f"Skipped files : {len(skipped)}")

    if skipped:
        # Print a compact tail summary (up to 20 items)
        print("\n=== Skipped (up to 20) ===")
        for s in skipped[:20]:
            print(f"- {s.rel_path} | {s.abs_path} | {s.reason}")
        if len(skipped) > 20:
            print(f"... and {len(skipped) - 20} more")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())