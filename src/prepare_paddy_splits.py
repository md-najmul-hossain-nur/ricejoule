"""
RiceJoule CPU-Only Dataset Audit, Deduplication & Group-Aware Split Builder.
Owner: Yusuf (Baseline, Evaluation & Data QC).

Purpose:
    1. Audit Paddy Doctor labeled training images (integrity, resolution, EXIF, class counts).
    2. Remove exact SHA-256 duplicates (flagging cross-label conflicts) and cluster
       near-duplicates via exact 64-bit dHash (Hamming distance <= threshold) + Union-Find.
    3. Build deterministic group-aware stratified 70/15/15 splits (train.csv, val.csv, test.csv)
       and a fixed validation probe panel (val_panel.csv, <= 20 images/class from val.csv).
    4. Save a visual preprocessing check (preprocessing_preview.png) comparing Original vs
       square-padded 224x224 vs 112x112 images.

Usage:
    # Local PC pure-Python self-test (no dataset, no GPU needed):
    python src/prepare_paddy_splits.py --self-test

    # On Kaggle Notebook (Accelerator = None / CPU-only):
    python src/prepare_paddy_splits.py \
        --paddy-dir /kaggle/input/competitions/paddy-disease-classification \
        --out-dir /kaggle/working/ricejoule_splits \
        --seed 42 --dhash-thresh 4
"""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLIT_COLUMNS = [
    "image_id",
    "label",
    "path",
    "rel_path",
    "width",
    "height",
    "sha256",
    "phash",
    "group_id",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_dhash_64(im) -> int:
    """64-bit horizontal difference hash (dHash) on an RGB/grayscale PIL Image."""
    from PIL import Image

    gray = im.convert("L").resize((9, 8), Image.BILINEAR)
    px = list(gray.getdata())
    bits = 0
    for r in range(8):
        base = r * 9
        for c in range(8):
            bits = (bits << 1) | (1 if px[base + c] > px[base + c + 1] else 0)
    return bits


def _hash_chunks(h: int, n_chunks: int):
    """Splits a 64-bit int into n_chunks disjoint bit slices (Pigeonhole Principle)."""
    base_w, rem = divmod(64, n_chunks)
    out = []
    shift = 0
    for i in range(n_chunks):
        w = base_w + (1 if i < rem else 0)
        mask = (1 << w) - 1
        out.append((i, (h >> shift) & mask))
        shift += w
    return out


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def deduplicate_and_group(records, dhash_thresh: int = 4):
    """
    1. Exact SHA-256 deduplication:
       - Same-label exact duplicates: keep canonical (smallest image_id), drop extras.
       - Cross-label exact duplicates (label conflict): drop all copies and log.
    2. Near-duplicate clustering:
       - Exact Multi-Index Hashing finds ALL pairs with Hamming(dhash_a, dhash_b) <= dhash_thresh.
       - Union-Find assigns a shared group_id to every connected component.
    """
    by_sha = defaultdict(list)
    for rec in records:
        by_sha[rec["sha256"]].append(rec)

    clean = []
    removed_exact_same = []
    removed_exact_conflict = []

    for sha, grp in sorted(by_sha.items()):
        labels = {r["label"] for r in grp}
        if len(labels) > 1:
            removed_exact_conflict.extend(grp)
        else:
            grp_sorted = sorted(grp, key=lambda r: r["image_id"])
            clean.append(grp_sorted[0])
            removed_exact_same.extend(grp_sorted[1:])

    clean.sort(key=lambda r: (r["label"], r["image_id"]))
    n = len(clean)
    uf = UnionFind(n)

    # Multi-index hashing guarantees 100% recall for Hamming distance <= dhash_thresh
    n_chunks = max(1, dhash_thresh + 1)
    buckets = defaultdict(list)
    hashes = [int(r["phash"], 16) for r in clean]

    for idx, h in enumerate(hashes):
        seen_candidates = set()
        for key in _hash_chunks(h, n_chunks):
            for prev_idx in buckets[key]:
                if prev_idx not in seen_candidates:
                    seen_candidates.add(prev_idx)
                    if (h ^ hashes[prev_idx]).bit_count() <= dhash_thresh:
                        uf.union(idx, prev_idx)
            buckets[key].append(idx)

    comp_members = defaultdict(list)
    for idx in range(n):
        comp_members[uf.find(idx)].append(idx)

    multi_clusters = 0
    mixed_label_clusters = []
    for root, idxs in sorted(comp_members.items()):
        gid = f"grp_{root:05d}"
        for idx in idxs:
            clean[idx]["group_id"] = gid
        if len(idxs) > 1:
            multi_clusters += 1
            lbls = sorted({clean[i]["label"] for i in idxs})
            if len(lbls) > 1:
                mixed_label_clusters.append(
                    {
                        "group_id": gid,
                        "size": len(idxs),
                        "labels": lbls,
                        "image_ids": [clean[i]["image_id"] for i in idxs],
                    }
                )

    stats = {
        "input_valid_images": len(records),
        "clean_images_retained": len(clean),
        "removed_exact_same_label": len(removed_exact_same),
        "removed_exact_label_conflict": len(removed_exact_conflict),
        "near_duplicate_clusters": multi_clusters,
        "near_duplicate_images_in_clusters": sum(
            len(v) for v in comp_members.values() if len(v) > 1
        ),
        "near_duplicate_mixed_label_clusters": mixed_label_clusters,
    }
    return clean, stats, removed_exact_same, removed_exact_conflict


def group_stratified_split(clean_records, seed: int = 42, ratios=None):
    """
    Deterministic greedy group-aware stratified split.
    Guarantees zero group_id overlap across splits while matching target class proportions.
    """
    ratios = ratios or SPLIT_RATIOS
    split_names = ("train", "val", "test")
    rng = random.Random(seed)

    groups = defaultdict(list)
    for rec in clean_records:
        groups[rec["group_id"]].append(rec)

    total_n = len(clean_records)
    class_totals = Counter(r["label"] for r in clean_records)
    target = {
        s: {c: ratios[s] * cnt for c, cnt in class_totals.items()} for s in split_names
    }
    current = {s: Counter() for s in split_names}
    current_total = {s: 0 for s in split_names}
    assigned = {s: [] for s in split_names}

    # Assign largest groups first with deterministic seeded tie-breaking
    group_items = list(groups.items())
    tie_keys = {gid: rng.random() for gid, _ in group_items}
    group_items.sort(key=lambda kv: (-len(kv[1]), tie_keys[kv[0]]))

    for gid, rows in group_items:
        g_counts = Counter(r["label"] for r in rows)
        best_split = None
        best_score = None
        for s in split_names:
            cls_score = sum(
                ((target[s][c] - current[s][c]) / max(target[s][c], 1.0)) * cnt
                for c, cnt in g_counts.items()
            )
            tot_target = ratios[s] * total_n
            tot_score = 0.10 * (tot_target - current_total[s]) / max(tot_target, 1.0)
            score = cls_score + tot_score
            if best_score is None or score > best_score:
                best_score = score
                best_split = s

        assigned[best_split].extend(rows)
        for c, cnt in g_counts.items():
            current[best_split][c] += cnt
        current_total[best_split] += len(rows)

    for s in split_names:
        assigned[s].sort(key=lambda r: (r["label"], r["image_id"]))
    return assigned


def sample_val_panel(val_records, max_per_class: int = 20, seed: int = 42):
    """Deterministically selects up to max_per_class images per class strictly from val.csv."""
    by_cls = defaultdict(list)
    for r in val_records:
        by_cls[r["label"]].append(r)

    rng = random.Random(seed)
    panel = []
    for c in sorted(by_cls):
        items = list(by_cls[c])
        rng.shuffle(items)
        panel.extend(items[: min(len(items), max_per_class)])
    panel.sort(key=lambda r: (r["label"], r["image_id"]))
    return panel


def write_csv(path: Path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def scan_paddy_dataset(paddy_dir: Path):
    """CPU-only structural scan of Paddy Doctor competition labeled training set."""
    from PIL import Image

    train_csv = paddy_dir / "train.csv"
    if not train_csv.exists():
        raise FileNotFoundError(f"Could not find {train_csv}. Check your Kaggle dataset path.")

    with train_csv.open("r", encoding="utf-8-sig", newline="") as f:
        raw_rows = list(csv.DictReader(f))

    valid_records = []
    corrupt_records = []
    resolutions = Counter()
    modes = Counter()
    exif_rotated = 0

    for idx, row in enumerate(raw_rows, start=1):
        img_id = row["image_id"].strip()
        label = row["label"].strip()
        rel_path = f"train_images/{label}/{img_id}"
        full_path = paddy_dir / rel_path

        if not full_path.exists():
            corrupt_records.append(
                {"image_id": img_id, "label": label, "path": str(full_path), "error": "missing_file"}
            )
            continue

        try:
            sha = _sha256_file(full_path)
            with Image.open(full_path) as im:
                im.load()
                exif = im.getexif()
                if exif and exif.get(274, 1) != 1:
                    exif_rotated += 1
                modes[im.mode] += 1
                rgb = im.convert("RGB")
                w, h = rgb.size
                resolutions[f"{w}x{h}"] += 1
                dhash_hex = f"{_compute_dhash_64(rgb):016x}"
            valid_records.append(
                {
                    "image_id": img_id,
                    "label": label,
                    "path": str(full_path),
                    "rel_path": rel_path,
                    "width": w,
                    "height": h,
                    "sha256": sha,
                    "phash": dhash_hex,
                    "group_id": "",
                }
            )
        except Exception as exc:
            corrupt_records.append(
                {"image_id": img_id, "label": label, "path": str(full_path), "error": str(exc)}
            )

        if idx % 2000 == 0 or idx == len(raw_rows):
            print(f"[Audit] Scanned {idx}/{len(raw_rows)} images...")

    scan_meta = {
        "raw_rows_in_train_csv": len(raw_rows),
        "valid_images": len(valid_records),
        "corrupt_or_missing_images": len(corrupt_records),
        "exif_non_default_orientation_count": exif_rotated,
        "color_modes": dict(modes),
        "top_10_resolutions": resolutions.most_common(10),
    }
    return valid_records, corrupt_records, scan_meta


def save_preprocessing_preview(train_records, out_path: Path, n_classes: int = 6):
    """Saves a side-by-side visual check: Original vs Square-Padded 224x224 vs 112x112."""
    try:
        import matplotlib.pyplot as plt
        from PIL import Image
    except ImportError:
        print("[WARN] matplotlib or Pillow not available; skipping preprocessing_preview.png")
        return

    by_cls = {}
    for r in train_records:
        if r["label"] not in by_cls:
            by_cls[r["label"]] = r
    chosen = [by_cls[c] for c in sorted(by_cls)[:n_classes]]

    fig, axes = plt.subplots(len(chosen), 3, figsize=(9, 2.6 * len(chosen)))
    if len(chosen) == 1:
        axes = [axes]

    for row_ax, rec in zip(axes, chosen):
        with Image.open(rec["path"]) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            s = max(w, h)
            canvas = Image.new("RGB", (s, s), (0, 0, 0))
            canvas.paste(rgb, ((s - w) // 2, (s - h) // 2))
            im224 = canvas.resize((224, 224), Image.BILINEAR)
            im112 = canvas.resize((112, 112), Image.BILINEAR)

        row_ax[0].imshow(rgb)
        row_ax[0].set_title(f"{rec['label']}\nOriginal ({w}x{h})", fontsize=9)
        row_ax[1].imshow(im224)
        row_ax[1].set_title("Square-Padded 224x224", fontsize=9)
        row_ax[2].imshow(im112)
        row_ax[2].set_title("Square-Padded 112x112", fontsize=9)
        for ax in row_ax:
            ax.axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Preview] Saved square-padding visual check -> {out_path}")


def build_and_save_splits(
    valid_records,
    corrupt_records,
    scan_meta,
    out_dir: Path,
    seed: int = 42,
    dhash_thresh: int = 4,
    max_panel_per_class: int = 20,
    make_preview: bool = True,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    clean, dedup_stats, rem_same, rem_conflict = deduplicate_and_group(
        valid_records, dhash_thresh=dhash_thresh
    )
    splits = group_stratified_split(clean, seed=seed)
    val_panel = sample_val_panel(splits["val"], max_per_class=max_panel_per_class, seed=seed)

    # Save manifest, split CSVs, val panel, and removal logs
    write_csv(out_dir / "data_manifest.csv", SPLIT_COLUMNS, clean)
    for name in ("train", "val", "test"):
        write_csv(out_dir / f"{name}.csv", SPLIT_COLUMNS, splits[name])
    write_csv(out_dir / "val_panel.csv", SPLIT_COLUMNS, val_panel)

    if corrupt_records:
        write_csv(
            out_dir / "corrupt_files.csv",
            ["image_id", "label", "path", "error"],
            corrupt_records,
        )
    if rem_same or rem_conflict:
        rem_rows = [dict(r, reason="exact_duplicate_same_label") for r in rem_same] + [
            dict(r, reason="exact_duplicate_label_conflict") for r in rem_conflict
        ]
        write_csv(out_dir / "removed_duplicates.csv", SPLIT_COLUMNS + ["reason"], rem_rows)

    # Compute class_counts.csv and identify minority classes strictly from train split
    classes = sorted({r["label"] for r in clean})
    tr_c = Counter(r["label"] for r in splits["train"])
    va_c = Counter(r["label"] for r in splits["val"])
    te_c = Counter(r["label"] for r in splits["test"])
    tr_vals = [tr_c[c] for c in classes]
    median_tr = sorted(tr_vals)[len(tr_vals) // 2] if tr_vals else 0
    imbalance_ratio = round(max(tr_vals) / max(min(tr_vals), 1), 3) if tr_vals else 0.0

    count_rows = []
    for c in classes:
        tr_n, va_n, te_n = tr_c[c], va_c[c], te_c[c]
        count_rows.append(
            {
                "label": c,
                "total_clean": tr_n + va_n + te_n,
                "train": tr_n,
                "val": va_n,
                "test": te_n,
                "train_pct": round(100.0 * tr_n / max(len(splits["train"]), 1), 2),
                "is_minority_train": int(tr_n < 0.5 * median_tr),
            }
        )
    write_csv(
        out_dir / "class_counts.csv",
        ["label", "total_clean", "train", "val", "test", "train_pct", "is_minority_train"],
        count_rows,
    )

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "dhash_hamming_threshold": dhash_thresh,
        "max_panel_per_class": max_panel_per_class,
        "scan_metadata": scan_meta,
        "deduplication_and_grouping": dedup_stats,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "val_panel_size": len(val_panel),
        "num_classes": len(classes),
        "train_imbalance_ratio": imbalance_ratio,
        "minority_classes_from_train": [r["label"] for r in count_rows if r["is_minority_train"]],
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if make_preview and splits["train"]:
        save_preprocessing_preview(splits["train"], out_dir / "preprocessing_preview.png")

    return summary


def run_self_test():
    """Pure-Python self-test verifying exact dedup, label conflicts, dHash grouping, and split integrity."""
    classes = [f"disease_{i}" for i in range(10)]
    records = []
    base_hash = 0x1000000000000000
    idx = 0
    for ci, c in enumerate(classes):
        n_cls = 40 if ci >= 8 else 100
        for k in range(n_cls):
            idx += 1
            # Spread hashes far apart (Hamming distance > 8) for distinct images
            h_val = (base_hash + idx * 0x0101010101010101) & ((1 << 64) - 1)
            records.append(
                {
                    "image_id": f"{c}_{k:04d}.jpg",
                    "label": c,
                    "path": f"/syn/{c}/{c}_{k:04d}.jpg",
                    "rel_path": f"train_images/{c}/{c}_{k:04d}.jpg",
                    "width": 480,
                    "height": 640,
                    "sha256": f"sha_{idx:08d}",
                    "phash": f"{h_val:016x}",
                    "group_id": "",
                }
            )

    # 1. Inject exact same-label duplicate (should drop 1 copy)
    dup_same = dict(records[0], image_id="dup_same.jpg", path="/syn/disease_0/dup_same.jpg")
    records.append(dup_same)

    # 2. Inject exact cross-label conflict (should drop BOTH copies)
    conflict_a = dict(records[1], image_id="conf_a.jpg", label="disease_0", sha256="sha_conflict")
    conflict_b = dict(records[1], image_id="conf_b.jpg", label="disease_1", sha256="sha_conflict")
    records.extend([conflict_a, conflict_b])

    # 3. Inject a 3-image near-duplicate burst-shot cluster (Hamming distance 2)
    burst_base = 0xAAAAAAAAAAAAAAAA
    for b_i, xor_mask in enumerate((0x0, 0x3, 0x5)):
        records.append(
            {
                "image_id": f"burst_{b_i}.jpg",
                "label": "disease_2",
                "path": f"/syn/disease_2/burst_{b_i}.jpg",
                "rel_path": f"train_images/disease_2/burst_{b_i}.jpg",
                "width": 480,
                "height": 640,
                "sha256": f"sha_burst_{b_i}",
                "phash": f"{(burst_base ^ xor_mask):016x}",
                "group_id": "",
            }
        )

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "splits"
        summary = build_and_save_splits(
            records,
            [],
            {"synthetic": True},
            out_dir,
            seed=42,
            dhash_thresh=4,
            max_panel_per_class=20,
            make_preview=False,
        )
        ds = summary["deduplication_and_grouping"]
        assert ds["removed_exact_same_label"] == 1, ds
        assert ds["removed_exact_label_conflict"] == 2, ds
        assert ds["near_duplicate_clusters"] >= 1, ds

        # Verify burst images all landed in the exact same split
        burst_splits = set()
        for s_name in ("train", "val", "test"):
            with (out_dir / f"{s_name}.csv").open("r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r["image_id"].startswith("burst_"):
                        burst_splits.add(s_name)
        assert len(burst_splits) == 1, f"Burst cluster leaked across splits: {burst_splits}"

        # Run verify_splits.py directly on generated splits
        repo_src = Path(__file__).resolve().parent
        sys.path.insert(0, str(repo_src))
        import verify_splits

        qc = verify_splits.audit_splits(out_dir, check_files=False)
        assert qc["passed"], f"verify_splits failed on generated splits: {qc['checks']}"

    print(
        "SELF-TEST PASSED: exact dedup, conflict removal, dHash grouping, "
        "70/15/15 split, and verify_splits QC all passed."
    )
    return 0


def main():
    ap = argparse.ArgumentParser(description="RiceJoule CPU-only Paddy Doctor audit & split builder.")
    ap.add_argument(
        "--paddy-dir",
        type=Path,
        default=Path("/kaggle/input/competitions/paddy-disease-classification"),
        help="Path to Paddy Doctor competition folder containing train.csv and train_images/",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/kaggle/working/ricejoule_splits"),
        help="Output folder for split CSVs, audit summary, and preview image",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dhash-thresh", type=int, default=4)
    ap.add_argument("--max-panel-per-class", type=int, default=20)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(run_self_test())

    valid, corrupt, scan_meta = scan_paddy_dataset(args.paddy_dir)
    summary = build_and_save_splits(
        valid,
        corrupt,
        scan_meta,
        args.out_dir,
        seed=args.seed,
        dhash_thresh=args.dhash_thresh,
        max_panel_per_class=args.max_panel_per_class,
        make_preview=True,
    )
    print("\n=== AUDIT SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()