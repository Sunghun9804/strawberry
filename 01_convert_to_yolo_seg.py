# 01_convert_to_yolo_seg.py
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_json(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        return json.loads(p.read_text(encoding="utf-8-sig"))


def detect_format(obj: Any) -> str:
    if isinstance(obj, dict) and all(k in obj for k in ("images", "annotations", "categories")):
        return "coco"
    if isinstance(obj, dict) and "shapes" in obj and ("imagePath" in obj or "imageData" in obj):
        return "labelme"
    return "unknown"


def normalize_label(s: str, strip_digits: bool) -> str:
    s2 = s.strip()
    if strip_digits:
        # 끝의 숫자만 제거 (gray_mold406 -> gray_mold)
        s2 = s2.rstrip("0123456789").strip()
    return s2


def list_images(d: Path) -> List[Path]:
    return [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]


def list_jsons(d: Path) -> List[Path]:
    return [p for p in d.rglob("*.json") if p.is_file()]


def ensure_dirs(out: Path, split: str) -> Tuple[Path, Path]:
    img_dir = out / "images" / split
    lab_dir = out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    return img_dir, lab_dir


def polygon_area_xy(pts: List[Tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    x = [p[0] for p in pts]
    y = [p[1] for p in pts]
    s = 0.0
    for i in range(len(pts)):
        j = (i + 1) % len(pts)
        s += x[i] * y[j] - x[j] * y[i]
    return abs(s) / 2.0


def norm_poly(poly_xy: List[Tuple[float, float]], w: int, h: int) -> List[float]:
    out: List[float] = []
    for x, y in poly_xy:
        xn = float(x) / float(w)
        yn = float(y) / float(h)
        # 살짝 clip (검증 단계에서 다시 걸러짐)
        xn = min(1.0, max(0.0, xn))
        yn = min(1.0, max(0.0, yn))
        out.extend([xn, yn])
    return out


def write_yolo_seg_line(fp: Path, cls_id: int, nums: List[float]) -> None:
    if len(nums) < 6 or (len(nums) % 2) != 0:
        return
    s = f"{cls_id} " + " ".join(f"{v:.6f}" for v in nums) + "\n"
    fp.write_text(fp.read_text(encoding="utf-8") + s, encoding="utf-8") if fp.exists() else fp.write_text(s, encoding="utf-8")


def build_labelme_map(jsons: List[Path]) -> Dict[str, Path]:
    # stem -> json 경로 (중복이면 첫 번째 우선)
    m: Dict[str, Path] = {}
    for jp in jsons:
        m.setdefault(jp.stem, jp)
    return m


def collect_classes(raw: Path, splits: List[str], strip_digits: bool) -> List[str]:
    labels = set()
    for sp in splits:
        d = raw / sp
        if not d.exists():
            continue
        jsons = list_jsons(d)
        for jp in jsons[:5000]:  # 상한
            obj = load_json(jp)
            fmt = detect_format(obj)
            if fmt == "labelme":
                for s in obj.get("shapes", []):
                    lb = s.get("label")
                    if isinstance(lb, str) and lb.strip():
                        labels.add(normalize_label(lb, strip_digits))
            elif fmt == "coco":
                for c in obj.get("categories", []):
                    name = c.get("name")
                    if isinstance(name, str) and name.strip():
                        labels.add(normalize_label(name, strip_digits))
    # 고정된 순서: 알파벳/한글 포함 정렬(재현성)
    return sorted(labels)


def save_meta(out: Path, classes: List[str]) -> None:
    (out / "classes.json").write_text(json.dumps({"names": classes}, ensure_ascii=False, indent=2), encoding="utf-8")
    data = {
        "path": out.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes),
        "names": classes,
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def convert_labelme_split(sp_dir: Path, out: Path, split: str, class_to_id: Dict[str, int], strip_digits: bool) -> None:
    out_img_dir, out_lab_dir = ensure_dirs(out, split)

    images = list_images(sp_dir)
    jsons = list_jsons(sp_dir)
    stem_to_json = build_labelme_map(jsons)

    for src_img in tqdm(images, desc=f"LabelMe->YOLO-seg {split}"):
        dst_img = out_img_dir / src_img.name
        shutil.copy2(src_img, dst_img)

        lab_fp = out_lab_dir / f"{dst_img.stem}.txt"
        lab_fp.write_text("", encoding="utf-8")  # 초기화(빈 파일)

        jp = stem_to_json.get(src_img.stem)
        if jp is None:
            continue  # 라벨 없음(빈 txt 유지)

        obj = load_json(jp)
        if detect_format(obj) != "labelme":
            continue

        # 이미지 크기 (json에 있으면 우선)
        w = obj.get("imageWidth")
        h = obj.get("imageHeight")
        if not (isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0):
            im = cv2.imread(str(dst_img))
            if im is None:
                continue
            h, w = im.shape[:2]

        for sh in obj.get("shapes", []):
            if not isinstance(sh, dict):
                continue
            lb = sh.get("label")
            if not isinstance(lb, str) or not lb.strip():
                continue
            lb2 = normalize_label(lb, strip_digits)
            if lb2 not in class_to_id:
                continue
            cls_id = class_to_id[lb2]

            pts = sh.get("points", [])
            if not isinstance(pts, list) or len(pts) < 2:
                continue

            st = (sh.get("shape_type") or "polygon").lower()
            poly_xy: Optional[List[Tuple[float, float]]] = None

            if st == "polygon":
                if len(pts) >= 3:
                    poly_xy = [(float(x), float(y)) for x, y in pts]
            elif st == "rectangle" and len(pts) >= 2:
                (x1, y1), (x2, y2) = pts[0], pts[1]
                x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
                poly_xy = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            elif st == "circle" and len(pts) >= 2:
                (cx, cy), (px, py) = pts[0], pts[1]
                cx, cy, px, py = float(cx), float(cy), float(px), float(py)
                r = float(np.hypot(px - cx, py - cy))
                angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                poly_xy = [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in angles]

            if not poly_xy or len(poly_xy) < 3:
                continue

            nums = norm_poly(poly_xy, w, h)
            write_yolo_seg_line(lab_fp, cls_id, nums)


def convert_coco_split(sp_dir: Path, out: Path, split: str, class_to_id: Dict[str, int], strip_digits: bool) -> None:
    out_img_dir, out_lab_dir = ensure_dirs(out, split)

    # split 폴더에서 COCO json 찾기: 가장 "COCO처럼 보이는" json 하나 선택
    jsons = list_jsons(sp_dir)
    coco_json: Optional[Path] = None
    best_n_images = -1

    for jp in jsons:
        obj = load_json(jp)
        if detect_format(obj) != "coco":
            continue
        n_images = len(obj.get("images", [])) if isinstance(obj.get("images"), list) else 0
        if n_images > best_n_images:
            best_n_images = n_images
            coco_json = jp

    if coco_json is None:
        raise SystemExit(f"[FAIL] {split}: COCO json을 찾지 못함: {sp_dir}")

    coco = load_json(coco_json)

    # categories: category_id -> cls_id
    catid_to_cls: Dict[int, int] = {}
    for c in coco.get("categories", []):
        if not isinstance(c, dict):
            continue
        cid = c.get("id")
        name = c.get("name")
        if isinstance(cid, int) and isinstance(name, str) and name.strip():
            name2 = normalize_label(name, strip_digits)
            if name2 in class_to_id:
                catid_to_cls[cid] = class_to_id[name2]

    # image_id -> (file_name, w, h)
    img_map: Dict[int, Tuple[str, int, int]] = {}
    for im in coco.get("images", []):
        if not isinstance(im, dict):
            continue
        iid = im.get("id")
        fn = im.get("file_name")
        w = im.get("width")
        h = im.get("height")
        if isinstance(iid, int) and isinstance(fn, str) and isinstance(w, int) and isinstance(h, int):
            img_map[iid] = (fn, w, h)

    # annotations group by image_id
    ann_by_img: Dict[int, List[dict]] = defaultdict(list)
    for a in coco.get("annotations", []):
        if isinstance(a, dict) and isinstance(a.get("image_id"), int):
            ann_by_img[a["image_id"]].append(a)

    # convert each image
    for iid, (fn, w, h) in tqdm(list(img_map.items()), desc=f"COCO->YOLO-seg {split}"):
        src_img = (sp_dir / fn) if (sp_dir / fn).exists() else None
        if src_img is None or not src_img.exists():
            # COCO file_name이 하위폴더 포함일 수 있음
            cand = list(sp_dir.rglob(Path(fn).name))
            if cand:
                src_img = cand[0]
            else:
                continue

        dst_img = out_img_dir / src_img.name
        shutil.copy2(src_img, dst_img)

        lab_fp = out_lab_dir / f"{dst_img.stem}.txt"
        lab_fp.write_text("", encoding="utf-8")

        for ann in ann_by_img.get(iid, []):
            cid = ann.get("category_id")
            if not isinstance(cid, int) or cid not in catid_to_cls:
                continue
            cls_id = catid_to_cls[cid]

            seg = ann.get("segmentation")
            if not isinstance(seg, list) or len(seg) == 0:
                continue  # RLE/없음은 스킵(최소 MVP)

            # COCO polygon: segmentation = [poly1, poly2, ...], poly = [x1,y1,x2,y2,...]
            # 여러 폴리곤이면 "가장 큰 것"만 사용
            best_poly: Optional[List[float]] = None
            best_area = -1.0

            for poly in seg:
                if not isinstance(poly, list) or len(poly) < 6 or (len(poly) % 2) != 0:
                    continue
                pts = [(float(poly[i]), float(poly[i + 1])) for i in range(0, len(poly), 2)]
                area = polygon_area_xy(pts)
                if area > best_area:
                    best_area = area
                    best_poly = poly

            if best_poly is None:
                continue

            pts_xy = [(float(best_poly[i]), float(best_poly[i + 1])) for i in range(0, len(best_poly), 2)]
            nums = norm_poly(pts_xy, w, h)
            write_yolo_seg_line(lab_fp, cls_id, nums)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=str, default="data/raw")
    ap.add_argument("--out", type=str, default="data/yolo")
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    ap.add_argument("--normalize_label_strip_digits", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)

    raw = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # classes 고정
    classes = collect_classes(raw, args.splits, args.normalize_label_strip_digits)
    if not classes:
        raise SystemExit("[FAIL] 클래스 라벨을 하나도 수집하지 못함. raw 구조/JSON 포맷 확인 필요.")
    class_to_id = {n: i for i, n in enumerate(classes)}

    # split별로 포맷 감지 후 변환
    for sp in args.splits:
        sp_dir = raw / sp
        if not sp_dir.exists():
            continue

        # sample json 1개로 포맷 우선 판단
        jsons = list_jsons(sp_dir)
        fmt = "unknown"
        for jp in jsons[:50]:
            fmt = detect_format(load_json(jp))
            if fmt in {"coco", "labelme"}:
                break

        if fmt == "labelme":
            convert_labelme_split(sp_dir, out, sp, class_to_id, args.normalize_label_strip_digits)
        elif fmt == "coco":
            convert_coco_split(sp_dir, out, sp, class_to_id, args.normalize_label_strip_digits)
        else:
            raise SystemExit(f"[FAIL] {sp}: 지원하지 않는/감지 실패 포맷({fmt}). 00_inspect 결과 확인.")

    save_meta(out, classes)
    print(f"[OK] YOLO-seg dataset created at: {out.resolve()}")
    print(f"[OK] data.yaml: {(out / 'data.yaml').resolve()}")


if __name__ == "__main__":
    main()