from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


DEFAULT_EXCLUDE_DIRS = [
    ".git", ".hg", ".svn",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".venv", "venv", "env",
    "node_modules",
    ".idea", ".vscode",
]

# 키/인증서/환경변수 등 “키 노출 리스크”가 높은 파일(기본 제외)
DEFAULT_SENSITIVE_FILE_PATTERNS = [
    ".env", ".env.*",
    "*.pem", "*.key", "*.p12", "*.pfx",
    "*credential*.json", "*credentials*.json",
]

TEXT_EXTS = {
    ".py", ".txt", ".md", ".json", ".yaml", ".yml", ".ini", ".cfg",
    ".toml", ".csv", ".tsv", ".bat", ".ps1", ".sh", ".env"
}

SECRET_PATTERNS = {
    "openai_sk": re.compile(r"sk-[A-Za-z0-9]{20,}"),
    "aws_akia": re.compile(r"AKIA[0-9A-Z]{16}"),
    "google_aiza": re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
    "hf_token": re.compile(r"hf_[A-Za-z0-9]{20,}"),
    "github_pat": re.compile(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"),
}

@dataclass
class SecretHit:
    path: str
    hits: Dict[str, int]


def match_any(name: str, patterns: Iterable[str]) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in patterns)


def is_hidden(p: Path) -> bool:
    return p.name.startswith(".")


def should_skip_dir(p: Path, exclude_dirs: List[str], include_hidden: bool) -> bool:
    if p.is_dir():
        if not include_hidden and is_hidden(p):
            return True
        if match_any(p.name, exclude_dirs):
            return True
    return False


def should_skip_file(p: Path, sensitive_patterns: List[str], include_sensitive: bool) -> bool:
    if include_sensitive:
        return False
    # 파일명 기준 민감 패턴 제외
    return match_any(p.name, sensitive_patterns)


def normalize_ext(p: Path, full_suffix: bool) -> str:
    if full_suffix:
        # .tar.gz 같은 경우 ".tar.gz"로 집계
        suf = "".join(p.suffixes).lower()
        return suf if suf else "(no_ext)"
    else:
        # 마지막 확장자만 집계
        suf = p.suffix.lower()
        return suf if suf else "(no_ext)"


def scan_secrets(
    root: Path,
    paths: List[Path],
    max_bytes: int,
) -> List[SecretHit]:
    hits: List[SecretHit] = []
    for p in paths:
        ext = p.suffix.lower()
        if ext not in TEXT_EXTS:
            continue
        try:
            data = p.read_bytes()[:max_bytes]
        except Exception:
            continue
        # 바이너리 같은 경우를 대충 걸러내기(널 바이트)
        if b"\x00" in data:
            continue
        try:
            text = data.decode("utf-8", errors="ignore")
        except Exception:
            continue

        found: Dict[str, int] = {}
        for k, rgx in SECRET_PATTERNS.items():
            n = len(rgx.findall(text))
            if n:
                found[k] = n

        if found:
            hits.append(SecretHit(path=str(p.resolve()), hits=found))

    return hits


def main() -> None:
    ap = argparse.ArgumentParser(
        description="List all file extensions under a directory (counts) and optionally scan for secret-like tokens."
    )
    ap.add_argument("--root", type=str, default=".", help="Root directory to scan (default: .)")
    ap.add_argument("--out-dir", type=str, default="reports", help="Output directory (default: reports)")
    ap.add_argument("--include-hidden", action="store_true", help="Include dotfiles/dotfolders")
    ap.add_argument("--include-sensitive", action="store_true", help="Include sensitive files (.env, keys, etc.)")
    ap.add_argument("--full-suffix", action="store_true", help="Use full suffix chain (e.g., .tar.gz)")
    ap.add_argument("--exclude-dir", action="append", default=[], help="Extra dir names/globs to exclude (repeatable)")
    ap.add_argument("--sensitive", action="append", default=[], help="Extra sensitive file globs to exclude (repeatable)")
    ap.add_argument("--scan-secrets", action="store_true", help="Scan text-like files for secret-looking tokens (no values printed)")
    ap.add_argument("--max-bytes", type=int, default=200_000, help="Max bytes per file for secret scan (default: 200000)")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"[ERROR] root is not a directory: {root}")

    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    exclude_dirs = DEFAULT_EXCLUDE_DIRS + (args.exclude_dir or [])
    sensitive_patterns = DEFAULT_SENSITIVE_FILE_PATTERNS + (args.sensitive or [])

    ext_counter: Counter[str] = Counter()
    ext_to_examples: Dict[str, List[str]] = defaultdict(list)

    # 스킵 가능한 디렉토리는 하위 탐색 자체를 줄이기 위해 walk 방식 사용
    stack = [root]
    all_files: List[Path] = []

    while stack:
        cur = stack.pop()
        try:
            children = list(cur.iterdir())
        except Exception:
            continue

        for c in children:
            if c.is_dir():
                if should_skip_dir(c, exclude_dirs, args.include_hidden):
                    continue
                stack.append(c)
            else:
                if not c.is_file():
                    continue
                if should_skip_file(c, sensitive_patterns, args.include_sensitive):
                    continue
                all_files.append(c)

    for p in all_files:
        ext = normalize_ext(p, args.full_suffix)
        ext_counter[ext] += 1
        if len(ext_to_examples[ext]) < 5:
            ext_to_examples[ext].append(str(p.relative_to(root)))

    # 출력 파일들
    txt_path = out_dir / "extensions_summary.txt"
    csv_path = out_dir / "extensions_summary.csv"
    json_path = out_dir / "extensions_summary.json"
    secrets_path = out_dir / "secret_scan_report.json"

    # TXT
    lines = []
    lines.append(f"ROOT: {root}")
    lines.append(f"FILES_COUNTED: {sum(ext_counter.values())}")
    lines.append(f"FULL_SUFFIX: {bool(args.full_suffix)}")
    lines.append(f"INCLUDE_SENSITIVE: {bool(args.include_sensitive)}")
    lines.append("")
    lines.append("[EXTENSION COUNTS]")
    for ext, cnt in ext_counter.most_common():
        ex = ", ".join(ext_to_examples.get(ext, [])[:3])
        lines.append(f"- {ext}: {cnt}   (e.g., {ex})")
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")

    # CSV
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["extension", "count", "example1", "example2", "example3"])
        for ext, cnt in ext_counter.most_common():
            ex = ext_to_examples.get(ext, [])
            row = [ext, cnt] + (ex[:3] + ["", "", ""])[:3]
            w.writerow(row)

    # JSON
    payload = {
        "root": str(root),
        "files_counted": sum(ext_counter.values()),
        "full_suffix": bool(args.full_suffix),
        "include_sensitive": bool(args.include_sensitive),
        "counts": [{"extension": ext, "count": cnt, "examples": ext_to_examples.get(ext, [])}
                   for ext, cnt in ext_counter.most_common()],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Secret scan (옵션)
    if args.scan_secrets:
        hits = scan_secrets(root, all_files, max_bytes=args.max_bytes)
        secrets_payload = {
            "root": str(root),
            "scanned_files": len([p for p in all_files if p.suffix.lower() in TEXT_EXTS]),
            "hits": [{"path": h.path, "hits": h.hits} for h in hits],
            "note": "Values are NOT printed; only file paths and counts per token type.",
        }
        secrets_path.write_text(json.dumps(secrets_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[OK] wrote:")
    print("-", txt_path)
    print("-", csv_path)
    print("-", json_path)
    if args.scan_secrets:
        print("-", secrets_path)
    print(f"[INFO] unique extensions: {len(ext_counter)}")


if __name__ == "__main__":
    main()