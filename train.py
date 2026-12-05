"""Train YOLOv11n or EFS-YOLO on a YOLO-format dataset."""
import argparse
import importlib
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser(
        description="Train the YOLOv11n baseline or EFS-YOLO under one protocol")
    ap.add_argument("--model", required=True,
                    help="yolo11n.pt for the baseline, efs_yolo11n.yaml for EFS-YOLO")
    ap.add_argument("--data", required=True, help="path to data.yaml")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="run")
    args = ap.parse_args()

    if args.model.endswith(".yaml"):
        # EFS-YOLO defines GSConv and VoVGSCSP, which ultralytics' parse_model
        # does not know. The patch adds them to the module whitelist and the
        # registration below makes them visible in the tasks namespace.
        subprocess.run([sys.executable, "patch_ultralytics.py"], check=True)
        import efs_modules
        importlib.reload(efs_modules)
        efs_modules.register()

    from ultralytics import YOLO

    YOLO(args.model).train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=4,
        amp=True,
        project="runs",
        name=args.name,
        exist_ok=True,
        save_period=10,
        patience=50,
        plots=True,
    )


if __name__ == "__main__":
    main()
