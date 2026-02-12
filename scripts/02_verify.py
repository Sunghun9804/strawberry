# 02_verify.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_label_line(line: str) -> Tuple[int, List[float]]:
    parts = line.strip().split()
    cls = int(parts[0])
    nums = [float(x) for x in parts[1:]]
    return cls, nums


def draw_polys(img, polys_norm: List[Tuple[int, List[float]]]):
    out = img.copy()
    h, w = out.shape[:2]
    for cls, nums in polys_norm:
        if len(nums) < 6 or (len(nums) % 2) != 0:
            continue
        pts = np.array([[nums[i] * w, nums[i + 1] * h] for i in range(0, len(nums), 2)], dtype=np.int32)
        cv2.polylines(out, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
        cv2.putText(out, str(cls), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", type=str, default="data/yolo")
    ap.add_argument("--report", type=str, default="reports/verify_summary.json")
    ap.add_argument("--preview_dir", type=str, default="reports/preview")
    ap.add_argument("--preview_n", type=int, default=20)
    args = ap.parse_args()

    yolo = Path(args.yolo)
    data_yaml = yolo / "data.yaml"
    classes_json = yolo / "classes.json"
    if not data_yaml.exists() or not classes_json.exists():
        raise SystemExit("[FAIL] data/yolo/data.yaml 또는 classes.json이 없음. 01_convert 먼저 실행.")

    classes = json.loads(classes_json.read_text(encoding="utf-8")).get("names", [])
    if not isinstance(classes, list) or not classes:
        raise SystemExit("[FAIL] classes.json 파싱 실패")
    nc = len(classes)

    preview_dir = Path(args.preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)

    errors: List[str] = []
    stats = {}

    for sp in ["train", "val", "test"]:
        img_dir = yolo / "images" / sp
        lab_dir = yolo / "labels" / sp
        imgs = [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS] if img_dir.exists() else []
        stats[sp] = {"n_images": len(imgs), "n_missing_label": 0, "n_bad_lines": 0}

        for ip in tqdm(imgs, desc=f"verify {sp}"):
            lp = lab_dir / f"{ip.stem}.txt"
            if not lp.exists():
                stats[sp]["n_missing_label"] += 1
                lp.write_text("", encoding="utf-8")
                continue

            lines = lp.read_text(encoding="utf-8").splitlines()
            for li, line in enumerate(lines):
                if not line.strip():
                    continue
                try:
                    cls, nums = parse_label_line(line)
                    if cls < 0 or cls >= nc:
                        stats[sp]["n_bad_lines"] += 1
                        errors.append(f"{sp}/{ip.name}:{li} class_out_of_range cls={cls}")
                        continue
                    if len(nums) < 6 or (len(nums) % 2) != 0:
                        stats[sp]["n_bad_lines"] += 1
                        errors.append(f"{sp}/{ip.name}:{li} invalid_polygon_len n={len(nums)}")
                        continue
                    if any((x < -1e-6 or x > 1 + 1e-6) for x in nums):
                        stats[sp]["n_bad_lines"] += 1
                        errors.append(f"{sp}/{ip.name}:{li} coord_out_of_range")
                        continue
                except Exception as e:
                    stats[sp]["n_bad_lines"] += 1
                    errors.append(f"{sp}/{ip.name}:{li} parse_error {e}")

        # preview
        for ip in imgs[: args.preview_n]:
            lp = (yolo / "labels" / sp / f"{ip.stem}.txt")
            img = cv2.imread(str(ip))
            if img is None:
                continue
            polys_norm: List[Tuple[int, List[float]]] = []
            for line in lp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                cls, nums = parse_label_line(line)
                polys_norm.append((cls, nums))
            out_img = draw_polys(img, polys_norm)
            cv2.imwrite(str(preview_dir / f"{sp}_{ip.stem}.jpg"), out_img)

    ok = (len(errors) == 0)
    summary = {
        "ok": ok,
        "nc": nc,
        "classes": classes,
        "stats": stats,
        "errors_top50": errors[:50],
        "next": "ok면 03_train.py 실행, 아니면 errors_top50부터 원인 제거 후 재실행",
    }

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if not ok:
        raise SystemExit("[STOP] 데이터 검증 실패: reports/verify_summary.json 확인 후 수정하세요.")


if __name__ == "__main__":
    main()