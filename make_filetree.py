from __future__ import annotations

import argparse
import fnmatch
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple


# 기본 제외(원하면 --exclude로 추가/변경 가능)
DEFAULT_EXCLUDES = [
    ".git", ".hg", ".svn",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".venv", "venv", "env", ".env",
    "node_modules",
    "dist", "build", "out",
    ".idea", ".vscode",
]


@dataclass
class NodeInfo:
    path: Path
    is_dir: bool
    size: int = 0  # file size only
    file_count: int = 0  # dir aggregate (optional)
    total_size: int = 0  # dir aggregate (optional)


def is_hidden(p: Path) -> bool:
    # Windows: hidden attribute 확인은 번거로우니, 관례적으로 "."로 시작하면 숨김 취급(크로스플랫폼)
    return p.name.startswith(".")


def match_any(name: str, patterns: Iterable[str]) -> bool:
    for pat in patterns:
        if fnmatch.fnmatch(name, pat):
            return True
    return False


def should_skip(p: Path, excludes: List[str], include_hidden: bool) -> bool:
    if not include_hidden and is_hidden(p):
        return True
    # 이름 기준 제외(폴더/파일 공통)
    if match_any(p.name, excludes):
        return True
    return False


def safe_stat_size(p: Path) -> int:
    try:
        return p.stat().st_size
    except Exception:
        return 0


def compute_dir_stats(
    root: Path,
    excludes: List[str],
    include_hidden: bool,
    max_depth: Optional[int],
) -> Tuple[int, int]:
    """
    root 아래의 파일 개수/총 용량(바이트) 계산
    - max_depth가 있으면 그 깊이까지만 집계
    """
    files = 0
    total = 0
    root = root.resolve()

    for child in root.rglob("*"):
        try:
            rel = child.relative_to(root)
        except Exception:
            rel = child

        depth = len(rel.parts)
        if max_depth is not None and depth > max_depth:
            continue

        if should_skip(child, excludes, include_hidden):
            # skip 폴더면 그 아래도 제외하기 위해 rglob 대신 walk가 더 좋지만,
            # stats는 대략치 목적이라 간단 유지
            continue

        if child.is_file():
            files += 1
            total += safe_stat_size(child)

    return files, total


def format_size(n: int) -> str:
    # 사람이 읽기 쉬운 단위
    units = ["B", "KB", "MB", "GB", "TB"]
    x = float(n)
    for u in units:
        if x < 1024.0 or u == units[-1]:
            if u == "B":
                return f"{int(x)}{u}"
            return f"{x:.1f}{u}"
        x /= 1024.0
    return f"{n}B"


def list_children_sorted(p: Path) -> List[Path]:
    try:
        kids = list(p.iterdir())
    except Exception:
        return []
    # 디렉토리 먼저, 그 다음 파일, 이름순
    kids.sort(key=lambda x: (not x.is_dir(), x.name.lower()))
    return kids


def build_tree_lines(
    root: Path,
    excludes: List[str],
    include_hidden: bool,
    max_depth: Optional[int],
    show_sizes: bool,
    show_dir_stats: bool,
    depth: int = 0,
    prefix: str = "",
    is_last: bool = True,
) -> List[str]:
    lines: List[str] = []
    name = root.name if depth > 0 else str(root.resolve())

    suffix = ""
    if show_sizes and root.is_file():
        suffix = f" ({format_size(safe_stat_size(root))})"
    elif show_dir_stats and root.is_dir():
        files, total = compute_dir_stats(root, excludes, include_hidden, max_depth=None)
        suffix = f"  [files={files}, size={format_size(total)}]"

    if depth == 0:
        lines.append(f"{name}{suffix}")
    else:
        branch = "└── " if is_last else "├── "
        lines.append(f"{prefix}{branch}{name}{suffix}")

    if root.is_dir():
        if max_depth is not None and depth >= max_depth:
            return lines

        children = [
            c for c in list_children_sorted(root)
            if not should_skip(c, excludes, include_hidden)
        ]
        if not children:
            return lines

        next_prefix = prefix + ("    " if is_last else "│   ")
        for i, child in enumerate(children):
            last = (i == len(children) - 1)
            lines.extend(
                build_tree_lines(
                    child,
                    excludes=excludes,
                    include_hidden=include_hidden,
                    max_depth=max_depth,
                    show_sizes=show_sizes,
                    show_dir_stats=show_dir_stats,
                    depth=depth + 1,
                    prefix=next_prefix,
                    is_last=last,
                )
            )
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate directory file tree to a txt file.")
    ap.add_argument("--root", type=str, default=".", help="Root directory to scan (default: .)")
    ap.add_argument("--out", type=str, default="filetree.txt", help="Output txt path (default: filetree.txt)")
    ap.add_argument("--max-depth", type=int, default=None, help="Limit depth (0=root only, 1=children, ...)")
    ap.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Exclude pattern (can repeat). e.g. --exclude '*.pt' --exclude '.git'"
    )
    ap.add_argument("--include-hidden", action="store_true", help="Include dotfiles/dotfolders")
    ap.add_argument("--sizes", action="store_true", help="Show file sizes")
    ap.add_argument("--dir-stats", action="store_true", help="Show directory aggregate stats (files/size)")

    args = ap.parse_args()

    root = Path(args.root).resolve()
    out = Path(args.out).resolve()

    excludes = DEFAULT_EXCLUDES + (args.exclude or [])

    if not root.exists() or not root.is_dir():
        raise SystemExit(f"[ERROR] root is not a directory: {root}")

    lines = build_tree_lines(
        root=root,
        excludes=excludes,
        include_hidden=args.include_hidden,
        max_depth=args.max_depth,
        show_sizes=args.sizes,
        show_dir_stats=args.dir_stats,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print(f"[OK] wrote: {out}")
    print(f"- root: {root}")
    print(f"- lines: {len(lines)}")
    print(f"- exclude: {len(excludes)} patterns")


if __name__ == "__main__":
    main()