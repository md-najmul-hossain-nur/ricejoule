"""
RiceJoule Split & Data-Leakage Auditor (Owner: Yusuf).

Purpose:
    Independently verify train.csv, val.csv, test.csv (and optional val_panel.csv)
    before any model training begins. Uses only the Python standard library so it
    can run cleanly on any local CPU environment or Kaggle session.

Usage:
    # Self-test on synthetic data (no real dataset required):
    python src/verify_splits.py --self-test

    # Audit Taj's real split folder:
    python src/verify_splits.py --split-dir path/to/splits --out split_qc_report.json
    python src/verify_splits.py --split-dir path/to/splits --check-files
"""

import argparse
import csv
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

REQUIRED_COLS = ("image_id", "label", "path")
OPTIONAL_LEAK_COLS = ("group_id", "sha256", "phash")
TARGET_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
RATIO_TOLERANCE = 0.03  # +/- 3 percentage points allowed for group-aware splitting
MAX_PANEL_PER_CLASS = 20


def load_csv_rows(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing required split file: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV or missing header: {csv_path}")
        rows = list(reader)
        return reader.fieldnames, rows


def audit_splits(split_dir: Path, check_files: bool = False):
    checks = []
    warnings = []
    summary = {"split_dir": str(split_dir), "splits": {}, "classes": {}}

    def record(name: str, passed: bool, detail: str):
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", "detail": detail})

    split_data = {}
    split_cols = {}
    for name in ("train", "val", "test"):
        cols, rows = load_csv_rows(split_dir / f"{name}.csv")
        split_cols[name] = set(cols)
        split_data[name] = rows

    # 1. Schema & non-empty check
    for name, rows in split_data.items():
        missing = [c for c in REQUIRED_COLS if c not in split_cols[name]]
        record(
            f"{name}: schema has {REQUIRED_COLS}",
            len(missing) == 0,
            "OK" if not missing else f"Missing columns: {missing}",
        )
        record(f"{name}: non-empty", len(rows) > 0, f"{len(rows)} rows")

        null_rows = sum(
            1 for r in rows if any(not str(r.get(c, "")).strip() for c in REQUIRED_COLS)
        )
        record(
            f"{name}: no null/empty required fields",
            null_rows == 0,
            f"{null_rows} rows with empty required fields",
        )

    # 2. Intra-split duplicate checks
    for name, rows in split_data.items():
        for col in ("image_id", "path"):
            vals = [r[col].strip() for r in rows if col in r]
            dup_count = len(vals) - len(set(vals))
            record(
                f"{name}: no duplicate {col} within split",
                dup_count == 0,
                f"{dup_count} duplicates found",
            )

    # 3. Cross-split leakage checks (image_id, path, and optional group_id / sha256 / phash)
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    leak_cols = list(("image_id", "path"))
    for col in OPTIONAL_LEAK_COLS:
        if all(col in split_cols[s] for s in ("train", "val", "test")):
            leak_cols.append(col)
        elif col == "group_id":
            warnings.append(
                "No 'group_id' column found in splits; cannot verify near-duplicate group separation."
            )

    for col in leak_cols:
        sets = {
            s: {r[col].strip() for r in split_data[s] if r.get(col, "").strip()}
            for s in ("train", "val", "test")
        }
        for a, b in pairs:
            overlap = sets[a] & sets[b]
            record(
                f"leakage ({col}): {a} ∩ {b} == 0",
                len(overlap) == 0,
                f"{len(overlap)} overlapping values"
                + (f" (sample: {sorted(overlap)[:3]})" if overlap else ""),
            )

    # 4. Split ratio verification
    total = sum(len(rows) for rows in split_data.values())
    summary["total_images"] = total
    for name, rows in split_data.items():
        ratio = len(rows) / max(total, 1)
        summary["splits"][name] = {"count": len(rows), "ratio": round(ratio, 4)}
        diff = abs(ratio - TARGET_RATIOS[name])
        record(
            f"{name}: ratio near {TARGET_RATIOS[name]:.2f} (±{RATIO_TOLERANCE:.2f})",
            diff <= RATIO_TOLERANCE,
            f"actual={ratio:.4f} ({len(rows)}/{total})",
        )

    # 5. Class consistency, stratification & minority-class identification (train only)
    class_counts = {
        s: Counter(r["label"].strip() for r in split_data[s]) for s in ("train", "val", "test")
    }
    train_classes = set(class_counts["train"].keys())
    for s in ("val", "test"):
        other_classes = set(class_counts[s].keys())
        record(
            f"classes: {s} matches train class set",
            other_classes == train_classes,
            f"train={len(train_classes)}, {s}={len(other_classes)}",
        )

    all_classes = sorted(train_classes)
    train_vals = [class_counts["train"][c] for c in all_classes]
    imbalance_ratio = (max(train_vals) / max(min(train_vals), 1)) if train_vals else 0.0
    median_train = sorted(train_vals)[len(train_vals) // 2] if train_vals else 0
    minority_classes = [c for c in all_classes if class_counts["train"][c] < 0.5 * median_train]

    max_prop_drift = 0.0
    for c in all_classes:
        tr_n = class_counts["train"][c]
        va_n = class_counts["val"][c]
        te_n = class_counts["test"][c]
        tr_p = tr_n / max(len(split_data["train"]), 1)
        va_p = va_n / max(len(split_data["val"]), 1)
        te_p = te_n / max(len(split_data["test"]), 1)
        drift = max(abs(tr_p - va_p), abs(tr_p - te_p))
        max_prop_drift = max(max_prop_drift, drift)
        summary["classes"][c] = {
            "train": tr_n,
            "val": va_n,
            "test": te_n,
            "total": tr_n + va_n + te_n,
            "train_pct": round(100.0 * tr_p, 2),
            "is_minority_train": c in minority_classes,
        }

    summary["num_classes"] = len(all_classes)
    summary["train_imbalance_ratio"] = round(imbalance_ratio, 3)
    summary["minority_classes_defined_from_train"] = minority_classes
    record(
        "stratification: class proportion drift <= 0.025",
        max_prop_drift <= 0.025,
        f"max drift={max_prop_drift:.4f}",
    )

    # 6. Optional validation panel check (if val_panel.csv exists)
    panel_path = split_dir / "val_panel.csv"
    if panel_path.exists():
        p_cols, p_rows = load_csv_rows(panel_path)
        p_ids = {r["image_id"].strip() for r in p_rows}
        val_ids = {r["image_id"].strip() for r in split_data["val"]}
        train_ids = {r["image_id"].strip() for r in split_data["train"]}
        test_ids = {r["image_id"].strip() for r in split_data["test"]}
        p_counts = Counter(r["label"].strip() for r in p_rows)

        record(
            "val_panel: strict subset of val.csv",
            p_ids.issubset(val_ids),
            f"{len(p_ids - val_ids)} panel IDs not in val.csv",
        )
        record(
            "val_panel: zero overlap with train/test",
            len(p_ids & train_ids) == 0 and len(p_ids & test_ids) == 0,
            f"train_overlap={len(p_ids & train_ids)}, test_overlap={len(p_ids & test_ids)}",
        )
        over_cap = {c: n for c, n in p_counts.items() if n > MAX_PANEL_PER_CLASS}
        record(
            f"val_panel: <= {MAX_PANEL_PER_CLASS} images per class",
            len(over_cap) == 0,
            f"counts={dict(p_counts)}",
        )
        summary["val_panel_size"] = len(p_rows)
    else:
        warnings.append("val_panel.csv not found in split directory (optional check skipped).")

    # 7. Optional on-disk file existence check (useful on Kaggle)
    if check_files:
        missing_files = []
        for s, rows in split_data.items():
            for r in rows:
                if not os.path.exists(r["path"]):
                    missing_files.append(r["path"])
        record(
            "filesystem: all image paths exist",
            len(missing_files) == 0,
            f"{len(missing_files)} missing files",
        )

    passed_all = all(c["status"] == "PASS" for c in checks)
    return {"passed": passed_all, "summary": summary, "checks": checks, "warnings": warnings}


def run_self_test():
    """Creates a clean synthetic 10-class dataset split in a temp folder and verifies the auditor."""
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        classes = [f"disease_{i}" for i in range(10)]
        split_rows = {"train": [], "val": [], "test": []}
        panel_rows = []
        gid = 0
        for ci, c in enumerate(classes):
            n_total = 100 if ci < 8 else 40  # simulate 2 minority classes
            n_tr, n_va = int(0.70 * n_total), int(0.15 * n_total)
            for k in range(n_total):
                gid += 1
                row = {
                    "image_id": f"{c}_{k:04d}.jpg",
                    "label": c,
                    "path": f"/synthetic/{c}/{c}_{k:04d}.jpg",
                    "group_id": f"grp_{gid}",
                }
                if k < n_tr:
                    split_rows["train"].append(row)
                elif k < n_tr + n_va:
                    split_rows["val"].append(row)
                else:
                    split_rows["test"].append(row)
            panel_rows.extend(split_rows["val"][-min(20, n_va) :])

        for name, rows in split_rows.items():
            with (td / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["image_id", "label", "path", "group_id"])
                w.writeheader()
                w.writerows(rows)
        with (td / "val_panel.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["image_id", "label", "path", "group_id"])
            w.writeheader()
            w.writerows(panel_rows)

        report_clean = audit_splits(td, check_files=False)
        assert report_clean["passed"], f"Expected clean synthetic split to pass: {report_clean}"

        # Now inject deliberate leakage (copy 1 train row into test) and confirm auditor catches it
        with (td / "test.csv").open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["image_id", "label", "path", "group_id"])
            w.writerow(split_rows["train"][0])
        report_leaked = audit_splits(td, check_files=False)
        assert not report_leaked["passed"], "Auditor failed to catch injected data leakage!"

        print("SELF-TEST PASSED: clean split accepted, injected train->test leakage caught.")
        return 0


def main():
    ap = argparse.ArgumentParser(description="RiceJoule split & leakage auditor.")
    ap.add_argument("--split-dir", type=Path, help="Folder containing train.csv, val.csv, test.csv")
    ap.add_argument("--out", type=Path, help="Optional JSON output report path")
    ap.add_argument("--check-files", action="store_true", help="Verify image file paths on disk")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic verification tests")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(run_self_test())

    if not args.split_dir:
        ap.error("Provide --split-dir or run with --self-test")

    report = audit_splits(args.split_dir, check_files=args.check_files)
    for c in report["checks"]:
        print(f"[{c['status']}] {c['check']} -> {c['detail']}")
    for w in report["warnings"]:
        print(f"[WARN] {w}")
    print(
        f"\nOverall Status: {'PASS' if report['passed'] else 'FAIL'} | "
        f"Total={report['summary']['total_images']} | "
        f"Classes={report['summary']['num_classes']} | "
        f"Train Imbalance Ratio={report['summary']['train_imbalance_ratio']}"
    )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to {args.out}")

    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()