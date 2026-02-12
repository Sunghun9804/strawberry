# 블록 A — 상단 설정
from __future__ import annotations

import argparse
import json
from collections import Counter # Counter로 항목별 개수 세기 위해
from pathlib import Path # Path로 파일/폴더를 OS 독립적으로 다루기 위해
from typing import Any, Dict, List, Optional

# 지원하는 이미지 확장자 집합
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"} 

# 블록 B — JSON 로딩(인코딩 이슈 방어)
# JSON 파일을 로드할 때 발생할 수 있는 인코딩 문제를 방어적으로 처리
# 전체 실행을 중단하지 않고, 리포트에 로드 실패를 남기기 위해 에러를 데이터로 바꾸는 패턴
def load_json(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception as e:
        return {"__load_error__": str(e)}

# 블록 C — JSON 포맷 추정(휴리스틱 판별)
# JSON 객체의 구조를 보고 COCO, LabelMe, 로드 에러, 알 수 없음 등으로 분류
def detect_format(obj: Any) -> str:
    if isinstance(obj, dict) and all(k in obj for k in ("images", "annotations", "categories")):
        return "coco"
    if isinstance(obj, dict) and "shapes" in obj and ("imagePath" in obj or "imageData" in obj):
        return "labelme"
    if isinstance(obj, dict) and "__load_error__" in obj:
        return "load_error"
    return "unknown"

# 4) 블록 D — 세그멘테이션 유무 판정(포맷별 규칙)
# JSON 객체에서 세그멘테이션 정보가 있는지 판정
'''
원리
포맷마다 “세그멘테이션이 들어있다”를 판정하는 방식이 다릅니다.

- COCO
annotations[] 각각의 segmentation을 확인
list면 폴리곤(좌표 리스트)일 가능성
dict에 counts가 있으면 RLE 마스크일 가능성

- LabelMe
shapes[]의 shape_type(없으면 polygon 가정)과 points를 확인
polygon/rectangle/circle면서 points >= 2이면 “세그 정보가 있다”로 판단

중요한 한계(의도된 설계):
“정말 유효한 마스크인지(좌표 범위, 면적 등)”까지는 검증하지 않고
존재 여부만 빠르게 체크합니다.
'''
def has_segmentation(obj: Any, fmt: str) -> bool:
    try:
        if fmt == "coco" and isinstance(obj, dict):
            anns = obj.get("annotations", [])
            if not isinstance(anns, list):
                return False
            for a in anns:
                if not isinstance(a, dict):
                    continue
                seg = a.get("segmentation")
                if isinstance(seg, list) and len(seg) > 0:
                    return True  # polygon
                if isinstance(seg, dict) and "counts" in seg:
                    return True  # RLE
            return False

        if fmt == "labelme" and isinstance(obj, dict):
            shapes = obj.get("shapes", [])
            if not isinstance(shapes, list) or not shapes:
                return False
            for s in shapes:
                if not isinstance(s, dict):
                    continue
                st = (s.get("shape_type") or "polygon").lower()
                pts = s.get("points", [])
                if st in {"polygon", "rectangle", "circle"} and isinstance(pts, list) and len(pts) >= 2:
                    return True
            return False
    except Exception:
        return False
    return False

# 5) 블록 E — 파일 수집 + 매칭률 계산(폴더 스캔 로직) 
def list_images(d: Path) -> List[Path]:
    return [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]


def list_jsons(d: Path) -> List[Path]:
    return [p for p in d.rglob("*.json") if p.is_file()]


def stem_match_rate(images: List[Path], jsons: List[Path]) -> float:
    if not images:
        return 0.0
    json_stems = set(j.stem for j in jsons)
    matched = sum(1 for im in images if im.stem in json_stems)
    return matched / len(images)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=str, default="data/raw")
    ap.add_argument("--out", type=str, default="reports/inspect_report.json")
    ap.add_argument("--sample_json", type=int, default=50)
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    ap.add_argument("--include_all", action="store_true")
    args = ap.parse_args()

    raw = Path(args.raw)
    if not raw.exists():
        raise SystemExit(f"[FAIL] raw 경로가 존재하지 않음: {raw.resolve()}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    subdirs = [p for p in raw.iterdir() if p.is_dir()]
    split_dirs = subdirs if args.include_all else [p for p in subdirs if p.name in set(args.splits)]
    if not split_dirs:
        raise SystemExit(f"[FAIL] split 폴더를 찾지 못함: {raw.resolve()} (splits={args.splits})")

    report: Dict[str, Any] = {"raw": str(raw.resolve()), "splits": {}}

    for sd in split_dirs:
        images = list_images(sd)
        jsons = list_jsons(sd)

        ext_counts = Counter(p.suffix.lower() for p in images)
        fmt_counts = Counter()
        seg_any = False

        # label 후보(상위 20)만
        label_counts = Counter()

        for jp in jsons[: max(0, args.sample_json)]:
            obj = load_json(jp)
            fmt = detect_format(obj)
            fmt_counts[fmt] += 1
            seg_any = seg_any or has_segmentation(obj, fmt)

            if fmt == "labelme" and isinstance(obj, dict):
                for s in obj.get("shapes", []):
                    if isinstance(s, dict):
                        lb = s.get("label")
                        if isinstance(lb, str) and lb.strip():
                            label_counts[lb.strip()] += 1
            elif fmt == "coco" and isinstance(obj, dict):
                for c in obj.get("categories", []):
                    if isinstance(c, dict):
                        name = c.get("name")
                        if isinstance(name, str) and name.strip():
                            label_counts[name.strip()] += 0  # 존재만

        info = {
            "dir": str(sd.resolve()),
            "n_images": len(images),
            "image_ext_counts": dict(ext_counts),
            "n_json": len(jsons),
            "image_json_stem_match_rate": stem_match_rate(images, jsons),
            "json_formats": dict(fmt_counts),
            "has_segmentation": bool(seg_any),
            "label_counter_top20": label_counts.most_common(20),
        }
        report["splits"][sd.name] = info

    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] wrote: {out.resolve()}")
    for k, v in report["splits"].items():
        print(
            f"- {k}: images={v['n_images']} json={v['n_json']} "
            f"match={v['image_json_stem_match_rate']:.3f} "
            f"fmt={v['json_formats']} seg={v['has_segmentation']}"
        )


if __name__ == "__main__":
    main()