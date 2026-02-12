# 04_predict.py
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Optional

from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_latest_best(runs_dir: Path) -> Optional[Path]:
    if not runs_dir.exists():
        return None
    bests = list(runs_dir.rglob("weights/best.pt"))
    if not bests:
        return None
    bests.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return bests[0]


def ensure_demo_images(demo_dir: Path, yolo_test_dir: Path, n: int = 12) -> None:
    demo_dir.mkdir(parents=True, exist_ok=True)
    if any(p.suffix.lower() in IMG_EXTS for p in demo_dir.iterdir()):
        return
    imgs = [p for p in yolo_test_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS] if yolo_test_dir.exists() else []
    if not imgs:
        return
    pick = random.sample(imgs, k=min(n, len(imgs)))
    for p in pick:
        (demo_dir / p.name).write_bytes(p.read_bytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, default="auto")
    ap.add_argument("--source", type=str, default="demo/in_images")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", type=str, default="0")
    ap.add_argument("--name", type=str, default="strawberry_demo")
    args = ap.parse_args()

    runs_dir = Path("runs/segment")

    if args.weights.lower() == "auto":
        w = find_latest_best(runs_dir)
        if w is None:
            raise SystemExit("[FAIL] best.pt를 찾지 못함. 먼저 03_train.py로 학습하세요.")
        weights = w
    else:
        weights = Path(args.weights)
        if not weights.exists():
            raise SystemExit(f"[FAIL] weights 없음: {weights}")

    src_dir = Path(args.source)
    ensure_demo_images(src_dir, Path("data/yolo/images/test"), n=12)

    model = YOLO(str(weights))

    t0 = time.time()
    results = model.predict(
        source=str(src_dir),
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(runs_dir),
        name=args.name,
    )
    dt = time.time() - t0

    summary = {"weights": str(weights), "source": str(src_dir), "n_images": len(results), "elapsed_sec": dt, "items": []}
    for r in results:
        item = {"path": str(r.path), "boxes": [], "masks": None}
        if r.boxes is not None and r.boxes.cls is not None and r.boxes.conf is not None:
            for cls, conf in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                item["boxes"].append({"cls": int(cls), "conf": float(conf)})
        if r.masks is not None and r.masks.data is not None:
            item["masks"] = {"n": int(r.masks.data.shape[0]), "h": int(r.masks.data.shape[1]), "w": int(r.masks.data.shape[2])}
        summary["items"].append(item)

    Path("demo").mkdir(exist_ok=True)
    Path("demo/pred_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[OK] outputs: {runs_dir / args.name}")


if __name__ == "__main__":
    main()