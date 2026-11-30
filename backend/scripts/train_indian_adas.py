from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fine-tune RF-DETR Nano (Apache-2.0) on reviewed RoadLabel ADAS 10-class Indian road datasets."
    )
    parser.add_argument("--dataset-dir", type=str, required=True, help="COCO-format dataset root containing train/ and valid/.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to store checkpoints and logs.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size (2 recommended for RTX 2050 4GB VRAM).")
    parser.add_argument("--grad-accum-steps", type=int, default=4, help="Gradient accumulation steps (effective batch = batch_size * grad_accum_steps).")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--resolution", type=int, default=384, help="Input resolution (384 fits comfortably in 4GB VRAM).")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--export-onnx", action="store_true", help="Export best checkpoint to ONNX after training.")
    args = parser.parse_args()

    import torch  # type: ignore
    from rfdetr import RFDETRNano  # type: ignore

    dataset_dir = Path(args.dataset_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Windows DataLoader multiprocessing guard + RTX 2050 4GB VRAM memory allocator tuning
    if device == "cuda":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        torch.cuda.empty_cache()

    num_workers = 0 if os.name == "nt" else 2

    print(
        f"Starting RF-DETR Nano fine-tuning: dataset={dataset_dir}, device={device}, "
        f"epochs={args.epochs}, batch={args.batch_size}, grad_accum={args.grad_accum_steps}, "
        f"resolution={args.resolution}",
        flush=True,
    )

    model = RFDETRNano(device=device)
    train_kwargs = {
        "dataset_dir": str(dataset_dir),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "lr": args.lr,
        "output_dir": str(output_dir),
        "resolution": args.resolution,
        "num_workers": num_workers,
        "checkpoint_interval": max(1, args.epochs // 3),
    }

    try:
        model.train(**train_kwargs)
    except TypeError:
        # Fallback if rfdetr minor version uses slightly different optional kwargs
        train_kwargs.pop("resolution", None)
        train_kwargs.pop("num_workers", None)
        train_kwargs.pop("checkpoint_interval", None)
        model.train(**train_kwargs)

    if args.export_onnx:
        print("Exporting trained RF-DETR Nano checkpoint to ONNX...", flush=True)
        ckpt_candidates = [
            output_dir / "checkpoint_best_total.pth",
            output_dir / "checkpoint_best_ema.pth",
            output_dir / "checkpoint_best_regular.pth",
            output_dir / "checkpoint.pth",
        ]
        best_ckpt = next((p for p in ckpt_candidates if p.is_file()), None)
        if best_ckpt is not None:
            export_model = RFDETRNano(pretrain_weights=str(best_ckpt), device="cpu")
            export_model.export(output_dir=str(output_dir))
            print(f"ONNX export finished in {output_dir}", flush=True)
        else:
            print("WARNING: No checkpoint .pth found to export to ONNX.", flush=True)

    print("RF-DETR Nano fine-tuning finished successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
