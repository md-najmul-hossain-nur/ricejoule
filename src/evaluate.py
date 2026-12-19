"""
RiceJoule Evaluation & Statistical Aggregation Module (Owner: Yusuf).

Purpose:
    1. Compute complete per-class and aggregate classification metrics
       (Accuracy, Macro-F1, Macro-Precision, Macro-Recall, Per-Class Recall/Precision/F1,
       Worst-Class Recall, and Confusion Matrix) without hiding minority-class failures.
    2. Aggregate completed run folders into run_registry.csv, seed-wise mean/std summaries,
       paired differences (ricejoule - random_mix, etc.), and optional Macro-F1 vs Joule plots.

Usage:
    # Run built-in mathematical & aggregation self-test (pure Python, CPU-only):
    python src/evaluate.py --self-test

    # Aggregate formal runs directory:
    python src/evaluate.py --runs-dir path/to/runs --out-dir results/
"""

import argparse
import csv
import json
import math
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

STRATEGIES = ("small_only", "large_only", "random_mix", "ricejoule")
REGISTRY_COLUMNS = [
    "run_id",
    "owner",
    "model",
    "strategy",
    "budget_key",
    "budget_J",
    "seed",
    "status",
    "actual_energy_J",
    "unused_J",
    "overshoot_J",
    "probe_J",
    "train_J",
    "save_J",
    "elapsed_s",
    "images_processed",
    "large_ratio",
    "val_macro_f1",
    "val_worst_recall",
    "test_macro_f1",
    "test_worst_recall",
    "gpu",
    "gpu_uuid",
    "temp_split",
    "output_link",
    "notes",
]


def compute_classification_metrics(y_true, y_pred, class_names):
    """
    Pure-Python exact classification metrics (zero_division=0.0, matching scikit-learn).
    y_true, y_pred: sequences of integer class indices in [0, len(class_names)-1].
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")
    if len(y_true) == 0:
        raise ValueError("Cannot compute metrics on empty predictions.")

    k = len(class_names)
    cm = [[0 for _ in range(k)] for _ in range(k)]
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt)][int(yp)] += 1

    per_class = {}
    precisions, recalls, f1s = [], [], []
    total_correct = 0

    for c in range(k):
        tp = cm[c][c]
        total_correct += tp
        support = sum(cm[c])
        pred_pos = sum(cm[r][c] for r in range(k))

        prec = tp / pred_pos if pred_pos > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        per_class[class_names[c]] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    worst_idx = min(range(k), key=lambda idx: recalls[idx])
    return {
        "n_samples": len(y_true),
        "accuracy": round(total_correct / len(y_true), 4),
        "macro_precision": round(sum(precisions) / k, 4),
        "macro_recall": round(sum(recalls) / k, 4),
        "macro_f1": round(sum(f1s) / k, 4),
        "worst_class_recall": round(recalls[worst_idx], 4),
        "worst_class_name": class_names[worst_idx],
        "per_class": per_class,
        "confusion_matrix": {"labels": list(class_names), "matrix": cm},
    }


def _mean_std(vals):
    clean = [float(v) for v in vals if v is not None and v != ""]
    if not clean:
        return None, None
    mean_v = statistics.mean(clean)
    std_v = statistics.stdev(clean) if len(clean) >= 2 else 0.0
    return round(mean_v, 4), round(std_v, 4)


def _write_csv(path: Path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def aggregate_runs(runs_dir: Path, out_dir: Path, metric_key: str = "val_macro_f1"):
    """
    Scans run subdirectories containing metrics.json, builds:
      - run_registry.csv
      - summary_mean_std.csv
      - paired_differences.csv
      - optional macro_f1_vs_joule.png (if matplotlib is installed)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_files = sorted(runs_dir.glob("*/metrics.json"))
    if not metric_files:
        print(f"[INFO] No metrics.json files found under {runs_dir}. Nothing to aggregate.")
        _write_csv(out_dir / "run_registry.csv", REGISTRY_COLUMNS, [])
        return {"n_runs": 0, "warnings": ["No runs found."]}

    registry_rows = []
    warnings = []
    gpu_types = set()

    for mp in metric_files:
        data = json.loads(mp.read_text(encoding="utf-8"))
        s = data.get("summary", {})
        status = s.get("status", "unknown")
        overshoot = float(s.get("overshoot_J", 0.0) or 0.0)
        notes = []
        if status != "finished":
            notes.append(f"status={status}")
        if overshoot > 0.0:
            notes.append(f"overshoot={overshoot}J")
        if s.get("temp_split") is True:
            notes.append("TEMP_SPLIT_NOT_FINAL")

        gpu_name = s.get("gpu", "")
        if gpu_name:
            gpu_types.add(gpu_name)

        registry_rows.append(
            {
                "run_id": s.get("run_id", mp.parent.name),
                "owner": s.get("owner", ""),
                "model": s.get("model", ""),
                "strategy": s.get("strategy", ""),
                "budget_key": s.get("budget_key", ""),
                "budget_J": s.get("budget_J", ""),
                "seed": s.get("seed", ""),
                "status": status,
                "actual_energy_J": s.get("actual_energy_J", ""),
                "unused_J": s.get("unused_J", ""),
                "overshoot_J": overshoot,
                "probe_J": s.get("probe_J", ""),
                "train_J": s.get("train_J", ""),
                "save_J": s.get("save_J", ""),
                "elapsed_s": s.get("elapsed_s", ""),
                "images_processed": s.get("images", s.get("images_processed", "")),
                "large_ratio": s.get("large_ratio", ""),
                "val_macro_f1": s.get("val_macro_f1", ""),
                "val_worst_recall": s.get("val_worst_recall", ""),
                "test_macro_f1": s.get("test_macro_f1", ""),
                "test_worst_recall": s.get("test_worst_recall", ""),
                "gpu": gpu_name,
                "gpu_uuid": s.get("gpu_uuid", ""),
                "temp_split": s.get("temp_split", ""),
                "output_link": str(mp.parent),
                "notes": "; ".join(notes),
            }
        )

    if len(gpu_types) > 1:
        warnings.append(
            f"Multiple GPU types detected ({sorted(gpu_types)}). Separate by hardware group!"
        )
    if any(r["temp_split"] is True for r in registry_rows):
        warnings.append("One or more runs used temp_split=True. Do NOT report as final results.")

    _write_csv(out_dir / "run_registry.csv", REGISTRY_COLUMNS, registry_rows)

    # Filter strictly valid finished runs for summary statistics
    valid_rows = [r for r in registry_rows if r["status"] == "finished"]
    grouped = defaultdict(list)
    for r in valid_rows:
        grouped[(r["model"], r["gpu"], r["budget_J"], r["strategy"])].append(r)

    summary_cols = [
        "model",
        "gpu",
        "budget_J",
        "strategy",
        "n_seeds",
        "actual_energy_J_mean",
        "actual_energy_J_std",
        "metric_key",
        "metric_mean",
        "metric_std",
        "worst_recall_mean",
        "worst_recall_std",
        "probe_J_mean",
    ]
    summary_rows = []
    worst_key = "test_worst_recall" if metric_key.startswith("test_") else "val_worst_recall"

    for (model, gpu, budget_J, strategy), rows in sorted(grouped.items()):
        j_m, j_s = _mean_std([r["actual_energy_J"] for r in rows])
        f_m, f_s = _mean_std([r[metric_key] for r in rows])
        w_m, w_s = _mean_std([r[worst_key] for r in rows])
        p_m, _ = _mean_std([r["probe_J"] for r in rows])
        summary_rows.append(
            {
                "model": model,
                "gpu": gpu,
                "budget_J": budget_J,
                "strategy": strategy,
                "n_seeds": len(rows),
                "actual_energy_J_mean": j_m,
                "actual_energy_J_std": j_s,
                "metric_key": metric_key,
                "metric_mean": f_m,
                "metric_std": f_s,
                "worst_recall_mean": w_m,
                "worst_recall_std": w_s,
                "probe_J_mean": p_m,
            }
        )
    _write_csv(out_dir / "summary_mean_std.csv", summary_cols, summary_rows)

    # Seed-wise paired differences inside each matched block (model, gpu, budget_J, seed)
    blocks = defaultdict(dict)
    for r in valid_rows:
        blocks[(r["model"], r["gpu"], r["budget_J"], r["seed"])][r["strategy"]] = r

    paired_cols = [
        "model",
        "gpu",
        "budget_J",
        "seed",
        "metric_key",
        "ricejoule",
        "random_mix",
        "large_only",
        "small_only",
        "ricejoule_minus_random",
        "ricejoule_minus_large",
        "ricejoule_minus_small",
    ]
    paired_rows = []
    for (model, gpu, budget_J, seed), st_map in sorted(blocks.items()):
        vals = {
            st: (float(st_map[st][metric_key]) if st in st_map and st_map[st][metric_key] != "" else None)
            for st in STRATEGIES
        }

        def diff(a, b):
            return round(a - b, 4) if (a is not None and b is not None) else ""

        paired_rows.append(
            {
                "model": model,
                "gpu": gpu,
                "budget_J": budget_J,
                "seed": seed,
                "metric_key": metric_key,
                "ricejoule": vals["ricejoule"] if vals["ricejoule"] is not None else "",
                "random_mix": vals["random_mix"] if vals["random_mix"] is not None else "",
                "large_only": vals["large_only"] if vals["large_only"] is not None else "",
                "small_only": vals["small_only"] if vals["small_only"] is not None else "",
                "ricejoule_minus_random": diff(vals["ricejoule"], vals["random_mix"]),
                "ricejoule_minus_large": diff(vals["ricejoule"], vals["large_only"]),
                "ricejoule_minus_small": diff(vals["ricejoule"], vals["small_only"]),
            }
        )
    _write_csv(out_dir / "paired_differences.csv", paired_cols, paired_rows)

    # Optional Macro-F1 vs Joule plot (only if matplotlib is available)
    try:
        import matplotlib.pyplot as plt

        by_model = defaultdict(list)
        for r in summary_rows:
            if r["metric_mean"] is not None and r["actual_energy_J_mean"] is not None:
                by_model[(r["model"], r["gpu"])].append(r)

        for (model, gpu), m_rows in by_model.items():
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            for st in STRATEGIES:
                pts = sorted(
                    [r for r in m_rows if r["strategy"] == st],
                    key=lambda x: float(x["actual_energy_J_mean"]),
                )
                if not pts:
                    continue
                xs = [float(p["actual_energy_J_mean"]) for p in pts]
                ys = [float(p["metric_mean"]) for p in pts]
                es = [float(p["metric_std"] or 0.0) for p in pts]
                ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=st)
            ax.set_xlabel("Actual GPU Energy (J)")
            ax.set_ylabel(metric_key.replace("_", " ").title())
            ax.set_title(f"{model} ({gpu}) — Performance vs. Fixed GPU Energy")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend()
            fig_path = out_dir / f"{metric_key}_vs_joule_{model}.png"
            fig.savefig(fig_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
    except ImportError:
        warnings.append("matplotlib not installed; skipped PNG chart generation (CSVs created).")

    return {"n_runs": len(registry_rows), "n_valid": len(valid_rows), "warnings": warnings}


def run_self_test():
    """Verifies exact metrics math and multi-seed paired aggregation on synthetic data."""
    classes = ["blast", "brown_spot", "normal"]
    y_true = [0, 0, 0, 1, 1, 2, 2, 2]
    y_pred = [0, 0, 1, 1, 0, 2, 2, 2]
    # Class 0: TP=2, FP=1, FN=1 -> P=2/3, R=2/3, F1=2/3
    # Class 1: TP=1, FP=1, FN=1 -> P=1/2, R=1/2, F1=1/2
    # Class 2: TP=3, FP=0, FN=0 -> P=1.0, R=1.0, F1=1.0
    m = compute_classification_metrics(y_true, y_pred, classes)
    assert math.isclose(m["accuracy"], 6 / 8, abs_tol=1e-4), m
    assert math.isclose(m["macro_f1"], (2 / 3 + 0.5 + 1.0) / 3, abs_tol=1e-4), m
    assert m["worst_class_name"] == "brown_spot" and math.isclose(m["worst_class_recall"], 0.5, abs_tol=1e-4), m
    assert m["confusion_matrix"]["matrix"] == [[2, 1, 0], [1, 1, 0], [0, 0, 3]], m

    # Test aggregation on synthetic matched block runs (no model training)
    with tempfile.TemporaryDirectory() as tmp:
        runs_dir = Path(tmp) / "runs"
        out_dir = Path(tmp) / "out"
        for seed in (42, 123):
            for st, f1 in (("small_only", 0.60), ("large_only", 0.90), ("random_mix", 0.91), ("ricejoule", 0.93)):
                rd = runs_dir / f"resnet18_{st}_B15000_s{seed}"
                rd.mkdir(parents=True)
                payload = {
                    "summary": {
                        "run_id": rd.name,
                        "owner": "yusuf",
                        "model": "resnet18",
                        "strategy": st,
                        "budget_J": 15000,
                        "seed": seed,
                        "status": "finished",
                        "actual_energy_J": 14950.0,
                        "unused_J": 50.0,
                        "overshoot_J": 0.0,
                        "probe_J": 160.0,
                        "train_J": 14780.0,
                        "save_J": 10.0,
                        "elapsed_s": 240.0,
                        "images": 6400,
                        "large_ratio": 0.5,
                        "val_macro_f1": f1 + (0.01 if seed == 123 else 0.0),
                        "val_worst_recall": 0.80,
                        "gpu": "Tesla T4",
                        "temp_split": False,
                    }
                }
                (rd / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")

        res = aggregate_runs(runs_dir, out_dir, metric_key="val_macro_f1")
        assert res["n_runs"] == 8 and res["n_valid"] == 8, res
        with (out_dir / "paired_differences.csv").open("r", encoding="utf-8") as f:
            paired = list(csv.DictReader(f))
        assert len(paired) == 2
        assert all(math.isclose(float(r["ricejoule_minus_random"]), 0.02, abs_tol=1e-4) for r in paired), paired

    print("SELF-TEST PASSED: classification metrics, confusion matrix, and paired aggregation verified.")
    return 0


def main():
    ap = argparse.ArgumentParser(description="RiceJoule evaluation & aggregation tool.")
    ap.add_argument("--runs-dir", type=Path, help="Folder containing run subdirectories with metrics.json")
    ap.add_argument("--out-dir", type=Path, default=Path("results"), help="Output directory for CSVs and plots")
    ap.add_argument("--metric-key", default="val_macro_f1", help="val_macro_f1 or test_macro_f1")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(run_self_test())
    if not args.runs_dir:
        ap.error("Provide --runs-dir or run with --self-test")

    res = aggregate_runs(args.runs_dir, args.out_dir, metric_key=args.metric_key)
    for w in res["warnings"]:
        print(f"[WARN] {w}")
    print(f"Aggregated {res['n_runs']} runs ({res.get('n_valid', 0)} valid) -> {args.out_dir}")


if __name__ == "__main__":
    main()