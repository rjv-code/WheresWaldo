"""
make_synthetic.py - copy-paste augmentation for the Waldo detector.

Builds new training images by pasting Waldo crops (cut from TRAIN images only)
onto other train pages that have their real Waldo painted out. Labels are
written in YOLO format, so the output can be used directly for training.

Safety rules built in:
  * Reads ONLY the train split. valid/ and test/ are never opened for pixels.
  * Warns if an identical file appears in train and valid/test (leak check).
  * Synthetic files are prefixed "syn_" so they are easy to spot or delete.

Example (from the pre-trained-model folder):
    python make_synthetic.py --data waldo-data/<dataset-folder> --out synthetic-data --n 200 --preview

Optional:
    --distractors folder_of_png_crops   (look-alikes pasted WITHOUT a label)
    --extra-bg folder_of_images         (extra licensed crowd photos as backgrounds)
    --with-real                         (also copy the real train images into --out)
"""
import argparse
import hashlib
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ----------------------------------------------------------------- loading
def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)


def read_labels(label_path):
    """Return list of (cx, cy, w, h) normalised boxes. Class id is ignored (single class)."""
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            cx, cy, w, h = map(float, parts[1:5])
            boxes.append((cx, cy, w, h))
    return boxes


def to_pixels(box, W, H):
    cx, cy, w, h = box
    x1 = int(round((cx - w / 2) * W))
    y1 = int(round((cy - h / 2) * H))
    x2 = int(round((cx + w / 2) * W))
    y2 = int(round((cy + h / 2) * H))
    return max(0, x1), max(0, y1), min(W, x2), min(H, y2)


def file_hash(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def leak_check(root, split="train"):
    """Warn if any exact file in train also exists in valid/test."""
    train = {file_hash(p): p for p in list_images(root / split / "images")}
    clashes = []
    for other in ("valid", "val", "test"):
        folder = root / other / "images"
        if folder.exists():
            for p in list_images(folder):
                h = file_hash(p)
                if h in train:
                    clashes.append((train[h].name, other + "/" + p.name))
    return clashes


# ------------------------------------------------------- crops and backgrounds
def extract_waldo_crops(images, labels_dir, margin=0.15):
    """Cut each labelled Waldo out of its train image (with a small margin)."""
    crops = []
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]
        for box in read_labels(labels_dir / (img_path.stem + ".txt")):
            x1, y1, x2, y2 = to_pixels(box, W, H)
            bw, bh = x2 - x1, y2 - y1
            if bw < 6 or bh < 6:
                continue
            mx, my = int(bw * margin), int(bh * margin)
            cx1, cy1 = max(0, x1 - mx), max(0, y1 - my)
            cx2, cy2 = min(W, x2 + mx), min(H, y2 + my)
            crop = img[cy1:cy2, cx1:cx2].copy()
            # where the real box sits inside the margin crop (for the label)
            inner = (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)
            crops.append({"img": crop, "inner": inner, "src": img_path.name})
    return crops


def clean_background(img_path, labels_dir):
    """Load a train page and paint out its real Waldo boxes so there is no unlabeled Waldo."""
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    H, W = img.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    for box in read_labels(labels_dir / (img_path.stem + ".txt")):
        x1, y1, x2, y2 = to_pixels(box, W, H)
        pad = 6
        mask[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)] = 255
    if mask.any():
        img = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
    return img


def load_plain_background(img_path):
    return cv2.imread(str(img_path))


# ------------------------------------------------------------------ pasting
def jitter(patch, rng):
    """Small brightness/contrast change. Hue is left alone (red/white is the clue)."""
    alpha = rng.uniform(0.85, 1.15)
    beta = rng.uniform(-15, 15)
    return np.clip(patch.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


def feather_mask(h, w, edge=0.18):
    """Soft-edged alpha mask so the pasted patch does not have a hard rectangle edge."""
    m = np.zeros((h, w), np.float32)
    e = max(1, int(min(h, w) * edge))
    m[e:h - e, e:w - e] = 1.0
    k = (e * 2) | 1
    m = cv2.GaussianBlur(m, (k, k), 0)
    return np.clip(m * 1.4, 0, 1)


def paste(bg, patch, x, y):
    h, w = patch.shape[:2]
    alpha = feather_mask(h, w)[..., None]
    roi = bg[y:y + h, x:x + w].astype(np.float32)
    bg[y:y + h, x:x + w] = (alpha * patch + (1 - alpha) * roi).astype(np.uint8)


def overlaps(box, others, thr=0.0):
    ax1, ay1, ax2, ay2 = box
    for bx1, by1, bx2, by2 in others:
        iw = min(ax2, bx2) - max(ax1, bx1)
        ih = min(ay2, by2) - max(ay1, by1)
        if iw > 0 and ih > 0:
            return True
    return False


def make_one(bg, crops, rng, scale_range, max_waldo, distractors, n_distractors):
    """Paste 1..max_waldo Waldo crops (labelled) and some distractors (unlabelled)."""
    H, W = bg.shape[:2]
    out = bg.copy()
    placed = []   # all pasted rectangles (labelled or not) to avoid overlap
    labels = []

    def try_place(patch, inner, labelled):
        for _ in range(30):
            s = rng.uniform(*scale_range)
            ph, pw = patch.shape[:2]
            nh, nw = max(8, int(ph * s)), max(8, int(pw * s))
            if nh >= H or nw >= W:
                continue
            p = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            flip = rng.random() < 0.5
            if flip:
                p = p[:, ::-1]
            p = jitter(np.ascontiguousarray(p), rng)
            x = rng.randint(0, W - nw)
            y = rng.randint(0, H - nh)
            rect = (x, y, x + nw, y + nh)
            if overlaps(rect, placed):
                continue
            paste(out, p, x, y)
            placed.append(rect)
            if labelled:
                ix1, iy1, ix2, iy2 = inner
                ix1, iy1, ix2, iy2 = ix1 * s, iy1 * s, ix2 * s, iy2 * s
                if flip:
                    ix1, ix2 = nw - ix2, nw - ix1
                bx1, by1, bx2, by2 = x + ix1, y + iy1, x + ix2, y + iy2
                labels.append(((bx1 + bx2) / 2 / W, (by1 + by2) / 2 / H,
                               (bx2 - bx1) / W, (by2 - by1) / H))
            return True
        return False

    for _ in range(rng.randint(1, max_waldo)):
        c = rng.choice(crops)
        try_place(c["img"], c["inner"], True)
    for _ in range(n_distractors):
        if distractors:
            d = rng.choice(distractors)
            try_place(d, None, False)
    return out, labels


# ------------------------------------------------------------------ output
def save_pair(out_root, name, img, labels):
    cv2.imwrite(str(out_root / "images" / (name + ".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lines = [f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in labels]
    (out_root / "labels" / (name + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))


def draw_preview(items, path, cols=2, size=640):
    tiles = []
    for img, labels in items:
        t = cv2.resize(img, (size, size))
        for cx, cy, w, h in labels:
            x1, y1 = int((cx - w / 2) * size), int((cy - h / 2) * size)
            x2, y2 = int((cx + w / 2) * size), int((cy + h / 2) * size)
            cv2.rectangle(t, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), (255, 0, 255), 3)
            cv2.circle(t, (int(cx * size), int(cy * size)), max(x2 - x1, y2 - y1) + 18, (0, 255, 0), 3)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros((size, size, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset root that contains train/ valid/ test/")
    ap.add_argument("--out", default="synthetic-data", help="output dataset folder")
    ap.add_argument("--n", type=int, default=200, help="number of synthetic images")
    ap.add_argument("--scale-min", type=float, default=0.6, help="min size multiplier for pasted Waldo")
    ap.add_argument("--scale-max", type=float, default=1.4, help="max size multiplier")
    ap.add_argument("--max-waldo", type=int, default=1, help="max Waldos pasted per image")
    ap.add_argument("--neg-frac", type=float, default=0.15, help="fraction of images with NO Waldo (negatives)")
    ap.add_argument("--distractors", default=None, help="folder of look-alike crops (no label)")
    ap.add_argument("--n-distractors", type=int, default=3)
    ap.add_argument("--extra-bg", default=None, help="folder of extra background images")
    ap.add_argument("--with-real", action="store_true", help="copy real train images into --out too")
    ap.add_argument("--preview", action="store_true", help="save preview.jpg with boxes drawn")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    root = Path(args.data)
    train_img = root / "train" / "images"
    train_lbl = root / "train" / "labels"
    if not train_img.exists():
        raise SystemExit(f"Cannot find {train_img}")

    clashes = leak_check(root)
    if clashes:
        print("WARNING: identical files appear in train and valid/test:")
        for a, b in clashes[:10]:
            print(f"   train/{a}  ==  {b}")
        print("   Remove these from train before training (they leak test data).")
    else:
        print("Leak check: no identical files between train and valid/test (exact match only).")

    imgs = list_images(train_img)
    print(f"Train images: {len(imgs)}")
    crops = extract_waldo_crops(imgs, train_lbl)
    if not crops:
        raise SystemExit("No Waldo boxes found in train labels.")
    print(f"Waldo crops: {len(crops)}")

    backgrounds = [clean_background(p, train_lbl) for p in imgs]
    backgrounds = [b for b in backgrounds if b is not None]
    if args.extra_bg:
        extra = [load_plain_background(p) for p in list_images(args.extra_bg)]
        backgrounds += [b for b in extra if b is not None]
        print(f"Extra backgrounds: {len(extra)}")

    distractors = []
    if args.distractors:
        distractors = [cv2.imread(str(p)) for p in list_images(args.distractors)]
        distractors = [d for d in distractors if d is not None]
        print(f"Distractors: {len(distractors)}")

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    preview = []
    syn_sizes = []
    n_neg = 0
    for i in range(args.n):
        bg = rng.choice(backgrounds)
        if rng.random() < args.neg_frac:
            # negative: background (+ distractors) with no Waldo
            img, labels = bg.copy(), []
            if distractors:
                for _ in range(args.n_distractors):
                    d = rng.choice(distractors)
                    h, w = img.shape[:2]
                    s = rng.uniform(0.5, 1.2)
                    d2 = cv2.resize(d, (max(8, int(d.shape[1] * s)), max(8, int(d.shape[0] * s))))
                    if d2.shape[0] < h and d2.shape[1] < w:
                        paste(img, d2, rng.randint(0, w - d2.shape[1]), rng.randint(0, h - d2.shape[0]))
            n_neg += 1
        else:
            img, labels = make_one(bg, crops, rng, (args.scale_min, args.scale_max),
                                   args.max_waldo, distractors, args.n_distractors)
        save_pair(out, f"syn_{i:05d}", img, labels)
        if labels and len(preview) < 4:
            preview.append((img, labels))
        for b in labels:
            syn_sizes.append(b[2:])

    if args.with_real:
        for p in imgs:
            shutil.copy(p, out / "images" / p.name)
            lbl = train_lbl / (p.stem + ".txt")
            if lbl.exists():
                shutil.copy(lbl, out / "labels" / lbl.name)
        print(f"Copied {len(imgs)} real train images into {out}")

    real_sizes = []
    for p in imgs:
        for b in read_labels(train_lbl / (p.stem + ".txt")):
            real_sizes.append(b[2:])
    if syn_sizes and real_sizes:
        rs, ss = np.array(real_sizes), np.array(syn_sizes)
        print("Median Waldo box (fraction of image, w x h):")
        print(f"   real      {np.median(rs[:, 0]):.3f} x {np.median(rs[:, 1]):.3f}   (about {np.median(rs[:, 0]) * 640:.0f} x {np.median(rs[:, 1]) * 640:.0f} px on a 640 page)")
        print(f"   synthetic {np.median(ss[:, 0]):.3f} x {np.median(ss[:, 1]):.3f}")

    if args.preview:
        draw_preview(preview, out / "preview.jpg")
        print(f"Preview saved: {out / 'preview.jpg'}  (magenta box + green circle = Waldo label; CHECK these by eye)")

    # data.yaml that trains on out/ and validates on the ORIGINAL valid/test
    val_dir = root / "valid" / "images"
    if not val_dir.exists():
        val_dir = root / "val" / "images"
    test_dir = root / "test" / "images"
    yaml_text = (
        f"train: {(out / 'images').resolve()}\n"
        f"val: {val_dir.resolve()}\n"
        f"test: {test_dir.resolve()}\n"
        "nc: 1\n"
        "names: ['waldo']\n"
    )
    (out / "data.yaml").write_text(yaml_text)
    print(f"Wrote {args.n} synthetic images ({n_neg} negatives) to {out}")
    print(f"Wrote {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
