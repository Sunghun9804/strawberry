from __future__ import annotations

import argparse
import fnmatch
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


DEFAULT_EXCLUDES = [
    ".git", ".hg", ".svn",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".venv", "venv", "env", ".env",
    "node_modules",
    ".idea", ".vscode",
]


# “필수 핵심”을 우선으로 잡은 기본 패턴 세트
# 필요하면 --extra-pattern 으로 쉽게 확장 가능
CORE_PATTERNS: Dict[str, List[str]] = {
    # 1) YOLO 학습 결과(가중치/지표/설정)
    "yolo_weights_best": [
        "runs/**/train*/weights/best.pt",
        "runs/**/train*/weights/best*.pt",
    ],
    "yolo_weights_last": [
        "runs/**/train*/weights/last.pt",
        "runs/**/train*/weights/last*.pt",
    ],
    "yolo_metrics_csv": [
        "runs/**/train*/results.csv",
        "runs/**/train*/results*.csv",
    ],
    "yolo_args_yaml": [
        "runs/**/train*/args.yaml",
        "runs/**/train*/args*.yaml",
        "runs/**/train*/opt.yaml",  # 일부 버전/툴에서 사용
    ],
    "yolo_plots_png": [
        "runs/**/train*/results.png",
        "runs/**/train*/confusion_matrix*.png",
        "runs/**/train*/PR_curve*.png",
        "runs/**/train*/P_curve*.png",
        "runs/**/train*/R_curve*.png",
        "runs/**/train*/F1_curve*.png",
        "runs/**/train*/labels*.jpg",
        "runs/**/train*/val_batch*_pred*.jpg",
        "runs/**/train*/train_batch*.jpg",
    ],

    # 2) 데이터/설정(학습 재현 필수)
    "dataset_yaml": [
        "**/data.yaml",
        "**/dataset.yaml",
    ],
    "classes_or_labels_map": [
        "**/classes.json",
        "**/labels.json",
        "**/class_map.json",
        "**/class_names.json",
    ],

    # 3) 리포트/검증 산출물(사용자가 만들기 쉬운 핵심)
    "inspection_reports": [
        "reports/*inspect*.json",
        "reports/*report*.json",
        "reports/*summary*.json",
        "**/*inspect*report*.json",
    ],
    "conversion_logs_reports": [
        "reports/*convert*.json",
        "reports/*convert*.txt",
        "reports/*convert*.log",
        "**/*convert*.log",
    ],

    # 4) 일반 로그(프로젝트 전체 관점)
    "generic_logs": [
        "**/*.log",
        "**/*train*.log",
        "**/*yolo*.log",
    ],

    # 5) 내보낸 모델(선택: 배포/추론용)
    "exported_models": [
        "**/*.onnx",
        "**/*.engine",
        "**/*.tflite",
        "**/*.torchscript",
        "**/*.mlmodel",
    ],
}


@dataclass
class FoundItem:
    path: str
    mtime: float
    size: int


def is_hidden(p: Path) -> bool:
    return p.name.startswith(".")


def match_any(name: str, patterns: Iterable[str]) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in patterns)


def should_skip(p: Path, excludes: List[str], include_hidden: bool) -> bool:
    if not include_hidden and is_hidden(p):
        return True
    if match_any(p.name, excludes):
        return True
    return False


def safe_stat(p: Path) -> Tuple[float, int]:
    try:
        st = p.stat()
        return float(st.st_mtime), int(st.st_size)
    except Exception:
        return 0.0, 0


def fmt_dt(ts: float) -> str:
    if ts <= 0:
        return "-"
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def fmt_size(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    x = float(n)
    for u in units:
        if x < 1024.0 or u == units[-1]:
            if u == "B":
                return f"{int(x)}{u}"
            return f"{x:.1f}{u}"
        x /= 1024.0
    return f"{n}B"


def glob_collect(root: Path, pattern: str, excludes: List[str], include_hidden: bool) -> List[Path]:
    out: List[Path] = []
    for p in root.glob(pattern):
        if should_skip(p, excludes, include_hidden):
            continue
        out.append(p)
    return out


def collect_by_category(
    root: Path,
    patterns_by_cat: Dict[str, List[str]],
    excludes: List[str],
    include_hidden: bool,
) -> Dict[str, List[FoundItem]]:
    results: Dict[str, List[FoundItem]] = {}
    for cat, patterns in patterns_by_cat.items():
        matches: List[Path] = []
        for pat in patterns:
            matches.extend(glob_collect(root, pat, excludes, include_hidden))

        # 중복 제거
        uniq = {}
        for p in matches:
            try:
                rp = p.resolve()
            except Exception:
                rp = p
            uniq[str(rp)] = p

        items: List[FoundItem] = []
        for p in uniq.values():
            if p.is_dir():
                continue
            mtime, size = safe_stat(p)
            items.append(FoundItem(path=str(p.resolve()), mtime=mtime, size=size))

        # 최신순(내림차순)
        items.sort(key=lambda x: x.mtime, reverse=True)
        results[cat] = items
    return results


def find_latest_train_dirs(root: Path, excludes: List[str], include_hidden: bool) -> List[FoundItem]:
    """
    runs/**/train* 디렉터리 자체를 찾아서 최신순 정렬
    """
    train_dirs: List[Path] = []
    for p in root.glob("runs/**/train*"):
        if should_skip(p, excludes, include_hidden):
            continue
        if p.is_dir():
            train_dirs.append(p)

    uniq = {}
    for d in train_dirs:
        try:
            rd = d.resolve()
        except Exception:
            rd = d
        uniq[str(rd)] = d

    items: List[FoundItem] = []
    for d in uniq.values():
        mtime, _ = safe_stat(d)
        items.append(FoundItem(path=str(d.resolve()), mtime=mtime, size=0))
    items.sort(key=lambda x: x.mtime, reverse=True)
    return items


def to_text_report(
    root: Path,
    latest_train_dirs: List[FoundItem],
    found: Dict[str, List[FoundItem]],
    latest_only: bool,
    max_items: int,
) -> str:
    lines: List[str] = []
    lines.append(f"ROOT: {root.resolve()}")
    lines.append("")

    # 최신 train 디렉터리 요약
    lines.append("[LATEST YOLO TRAIN DIRS]")
    if latest_train_dirs:
        for item in latest_train_dirs[: min(len(latest_train_dirs), 5)]:
            lines.append(f"- {item.path}  (mtime={fmt_dt(item.mtime)})")
    else:
        lines.append("- (none found under runs/**/train*)")
    lines.append("")

    # 카테고리별 결과
    for cat, items in found.items():
        lines.append(f"[{cat}]")
        if not items:
            lines.append("- (missing)")
            lines.append("")
            continue

        show = items[:1] if latest_only else items[:max_items]
        for it in show:
            lines.append(f"- {it.path}  (mtime={fmt_dt(it.mtime)}, size={fmt_size(it.size)})")

        if not latest_only and len(items) > max_items:
            lines.append(f"- ... ({len(items) - max_items} more)")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Find core log/result artifact file paths under a project directory.")
    ap.add_argument("--root", type=str, default=".", help="Root directory to scan (default: .)")
    ap.add_argument("--out-txt", type=str, default="key_artifacts.txt", help="Output txt path")
    ap.add_argument("--out-json", type=str, default="key_artifacts.json", help="Output json path")
    ap.add_argument("--latest-only", action="store_true", help="Keep only latest item per category")
    ap.add_argument("--max-items", type=int, default=30, help="Max items per category in txt/json (if not latest-only)")
    ap.add_argument("--include-hidden", action="store_true", help="Include dotfiles/dotfolders")
    ap.add_argument("--exclude", action="append", default=[], help="Exclude name/glob pattern(s), can repeat")
    ap.add_argument("--extra-pattern", action="append", default=[], help="Add extra glob patterns to scan (repeatable)")
    ap.add_argument("--encoding", type=str, default="utf-8-sig", help="Output encoding for txt (default: utf-8-sig)")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"[ERROR] root is not a directory: {root}")

    excludes = DEFAULT_EXCLUDES + (args.exclude or [])

    patterns_by_cat = dict(CORE_PATTERNS)

    # 사용자가 추가 패턴을 넣으면 “custom_extra”로 한 카테고리로 모음
    if args.extra_pattern:
        patterns_by_cat["custom_extra"] = list(args.extra_pattern)

    found = collect_by_category(root, patterns_by_cat, excludes, args.include_hidden)
    latest_train_dirs = find_latest_train_dirs(root, excludes, args.include_hidden)

    # JSON용 구조화(최대 max-items로 컷)
    json_payload = {
        "root": str(root),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "latest_train_dirs": [
            {"path": x.path, "mtime": x.mtime, "mtime_str": fmt_dt(x.mtime)}
            for x in latest_train_dirs[: min(len(latest_train_dirs), 10)]
        ],
        "categories": {},
    }

    for cat, items in found.items():
        use_items = items[:1] if args.latest_only else items[: args.max_items]
        json_payload["categories"][cat] = [
            {
                "path": it.path,
                "mtime": it.mtime,
                "mtime_str": fmt_dt(it.mtime),
                "size": it.size,
                "size_str": fmt_size(it.size),
            }
            for it in use_items
        ]

    # 텍스트 리포트 생성
    txt_report = to_text_report(
        root=root,
        latest_train_dirs=latest_train_dirs,
        found=found,
        latest_only=args.latest_only,
        max_items=args.max_items,
    )

    out_txt = Path(args.out_txt).resolve()
    out_json = Path(args.out_json).resolve()
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    out_txt.write_text(txt_report, encoding=args.encoding)
    out_json.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 콘솔 요약
    print(f"[OK] wrote: {out_txt}")
    print(f"[OK] wrote: {out_json}")
    if latest_train_dirs:
        print(f"- latest train dir: {latest_train_dirs[0].path} (mtime={fmt_dt(latest_train_dirs[0].mtime)})")
    else:
        print("- latest train dir: (none)")
    # 핵심 2개(보통 제일 찾는 것)
    best = found.get("yolo_weights_best", [])
    last = found.get("yolo_weights_last", [])
    if best:
        print(f"- best.pt: {best[0].path}")
    if last:
        print(f"- last.pt: {last[0].path}")


if __name__ == "__main__":
    main()