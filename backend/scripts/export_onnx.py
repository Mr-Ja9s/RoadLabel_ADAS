from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export RF-DETR Nano (Apache-2.0) weights to ONNX for ONNX Runtime."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="",
        help="Optional path to custom fine-tuned .pth checkpoint. Omit to export COCO pretrained RF-DETR Nano.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "models"),
        help="Directory where the exported .onnx model will be written.",
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        help="Run ONNX simplifier if onnxsim is installed.",
    )
    args = parser.parse_args()

    from rfdetr import RFDETRNano  # type: ignore

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    kwargs = {}
    if args.weights:
        wpath = Path(args.weights).resolve()
        if not wpath.is_file():
            print(f"ERROR: Weights file not found: {wpath}", file=sys.stderr)
            return 1
        kwargs["pretrain_weights"] = str(wpath)

    print("Loading RF-DETR Nano...")
    model = RFDETRNano(**kwargs)
    print(f"Exporting ONNX graph to {out_dir} ...")

    try:
        model.export(output_dir=str(out_dir), simplify=args.simplify)
    except TypeError:
        model.export(output_dir=str(out_dir))

    onnx_files = sorted(out_dir.rglob("*.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not onnx_files:
        print("ERROR: Export completed without producing an .onnx file.", file=sys.stderr)
        return 1

    target = out_dir / ("rfdetr_nano_custom.onnx" if args.weights else "rfdetr_nano_coco.onnx")
    if onnx_files[0].resolve() != target.resolve():
        shutil.copy2(onnx_files[0], target)
    print(f"ONNX model ready: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
