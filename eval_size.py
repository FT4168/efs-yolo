import re
import glob
import os

def _iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0., ix2 - ix1), max(0., iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.


def _bucket(area):
    return "small" if area < 1024 else ("medium" if area < 9216 else "large")


def _labels(img):
    head, stem = os.path.dirname(img), os.path.splitext(os.path.basename(img))[0]
    parts = re.split(r"[\\/]+", head)
    k = max(i for i, q in enumerate(parts) if q == "images")
    parts[k] = "labels"
    return os.sep.join(parts) + os.sep + stem + ".txt"


def _ap(scores, tps, npos):
    """101-point AP (VOC/ultralytics style). One curve = one (bucket, class) pair."""
    import numpy as np

    if npos == 0 or not len(scores):
        return None
    o = np.argsort(-np.asarray(scores, float))
    tp = np.asarray(tps, float)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / npos
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    # ultralytics anchors
    mrec = np.concatenate(([0.], rec, [1.]))
    mpre = np.concatenate(([1.], prec, [0.]))
    x = np.linspace(0, 1, 101)
    return float(np.trapz(np.interp(x, mrec, mpre), x) * 100)


def ap50_by_size(weights, data="data.yaml", split="test", imgsz=640,
                 conf=0.001, thr=0.5, verbose=True):
    import yaml
    from PIL import Image
    from ultralytics import YOLO

    cfg = yaml.safe_load(open(data))
    base = cfg.get("path") or os.path.dirname(os.path.abspath(data))
    d = str(cfg[split])
    d = d if os.path.isabs(d) else os.path.join(base, d)
    imgs = sorted(p for p in glob.glob(os.path.join(d, "*"))
                  if p.lower().endswith((".jpg", ".jpeg", ".png")))
    ncls = len(cfg["names"])
    B = ("small", "medium", "large")

    if verbose:
        print(f"{split}: {len(imgs)} images, {ncls} classes", flush=True)

    model = YOLO(weights)

    # per (bucket, class) -> [tp_scores, fp_scores, n_gt]
    per = {(b, c): [[], [], 0] for b in B for c in range(ncls)}
    # overall: single accumulation, FPs counted ONCE (this was the bug)
    ov = {c: [[], [], 0] for c in range(ncls)}

    for i, p in enumerate(imgs, 1):
        W, H = Image.open(p).size
        gts = []
        t = _labels(p)
        if os.path.exists(t):
            for line in open(t):
                q = line.split()
                if len(q) < 5:
                    continue
                c, xc, yc, w, h = map(float, q[:5])
                x1, y1 = (xc - w / 2) * W, (yc - h / 2) * H
                gts.append([int(c), x1, y1, x1 + w * W, y1 + h * H])

        bk = [_bucket((g[3] - g[1]) * (g[4] - g[2])) for g in gts]
        for g, b in zip(gts, bk):
            if g[0] < ncls:
                per[(b, g[0])][2] += 1
                ov[g[0]][2] += 1

        r = model.predict(p, imgsz=imgsz, conf=conf, iou=0.7, max_det=300, verbose=False)[0]
        dets = []
        if r.boxes is not None and len(r.boxes):
            xy = r.boxes.xyxy.cpu().numpy()
            cl = r.boxes.cls.cpu().numpy().astype(int)
            cf = r.boxes.conf.cpu().numpy()
            for k in np.argsort(-cf):
                dets.append([int(cl[k]), *[float(v) for v in xy[k]], float(cf[k])])

        used = [False] * len(gts)
        for det in dets:
            best, hit = 0., -1
            for j, g in enumerate(gts):
                if used[j] or g[0] != det[0]:
                    continue
                v = _iou(det[1:5], g[1:5])
                if v > best:
                    best, hit = v, j
            if hit >= 0 and best >= thr:
                used[hit] = True
                c = gts[hit][0]
                per[(bk[hit], c)][0].append(det[5])
                ov[c][0].append(det[5])
            elif det[0] < ncls:
                c = det[0]
                ov[c][1].append(det[5])              # once for overall
                for b in B:                          # once per bucket (COCO area rule)
                    per[(b, c)][1].append(det[5])
        if verbose and i % 500 == 0:
            print(f"  {i}/{len(imgs)}", flush=True)

    out = {}
    for b in B:
        vals = [_ap(per[(b, c)][0] + per[(b, c)][1],
                    [1.] * len(per[(b, c)][0]) + [0.] * len(per[(b, c)][1]),
                    per[(b, c)][2]) for c in range(ncls)]
        vals = [v for v in vals if v is not None]
        out[b] = round(float(np.mean(vals)), 1) if vals else 0.0

    cls_ap = {}
    for c in range(ncls):
        v = _ap(ov[c][0] + ov[c][1],
                [1.] * len(ov[c][0]) + [0.] * len(ov[c][1]),
                ov[c][2])
        if v is not None:
            cls_ap[c] = round(v, 1)
    out["all"] = round(float(np.mean(list(cls_ap.values()))), 1) if cls_ap else 0.0

    npos = {b: sum(per[(b, c)][2] for c in range(ncls)) for b in B}
    return out, npos, cls_ap


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="AP@0.5 stratified by object area, for YOLO weights")
    ap.add_argument("--weights", required=True, help="path to best.pt")
    ap.add_argument("--data", default="data.yaml", help="path to data.yaml")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--thr", type=float, default=0.5, help="IoU threshold for AP@0.5")
    args = ap.parse_args()

    out, npos, cls_ap = ap50_by_size(
        args.weights, data=args.data, split=args.split,
        imgsz=args.imgsz, conf=args.conf, thr=args.thr)

    print("\nAP@0.5 by object size:", out)
    print("instances per stratum :", npos)
    print("AP@0.5 by class id    :", cls_ap)
