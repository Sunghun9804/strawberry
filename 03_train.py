# 03_train.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def load_verify_ok() -> bool:
    p = Path("reports/verify_summary.json")
    if not p.exists():
        print("[STOP] reports/verify_summary.json 없음. 먼저 02_verify.py를 실행하세요.")
        return False
    obj = json.loads(p.read_text(encoding="utf-8"))
    return bool(obj.get("ok", False))


def pick_model(model_arg: str) -> str:
    if model_arg.lower() != "auto":
        return model_arg

    # 설치된 Ultralytics 버전에 따라 존재하는 기본모델이 다를 수 있음 → 후보 순회
    candidates = ["yolo26n-seg.pt", "yolo11n-seg.pt", "yolov8n-seg.pt"]
    last_err = None
    for m in candidates:
        try:
            _ = YOLO(m)
            print(f"[OK] model selected: {m}")
            return m
        except Exception as e:
            last_err = e
            print(f"[WARN] model load failed: {m} -> {e}")
    raise SystemExit(f"[FAIL] 어떤 기본 모델도 로드 실패. 마지막 에러: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/yolo/data.yaml")
    ap.add_argument("--model", type=str, default="auto")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--device", type=str, default="0")  # "0" or "cpu"
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", type=str, default="strawberry_mvp")
    args = ap.parse_args()

    if not load_verify_ok():
        raise SystemExit("[STOP] 데이터 검증 미통과 상태. 02_verify.py 결과부터 해결하세요.")

    model_name = pick_model(args.model)
    model = YOLO(model_name)

    results = model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        seed=args.seed,
        project="runs/segment",
        name=args.name,
    )

    print("[OK] train done")
    print(results)


if __name__ == "__main__":
    main()