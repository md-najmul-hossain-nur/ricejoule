"""
RiceJoule Independent Policy & Notebook QC Unit Tests (Owner: Yusuf).

Purpose:
    Extracts and tests Nur's adaptive_policy.py directly from
    Nootbook/ricejoule-01-energy-pilot-dev.ipynb (pure Python, CPU-only, no torch needed).

Usage:
    python tests/test_policy.py
"""

import csv
import json
import random
import tempfile
import types
import unittest
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "Nootbook" / "ricejoule-01-energy-pilot-dev.ipynb"


def load_adaptive_policy_from_notebook(nb_path: Path):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        lines = src.splitlines()
        if lines and lines[0].startswith("%%writefile") and "adaptive_policy.py" in lines[0]:
            code = "\n".join(lines[1:])
            mod = types.ModuleType("adaptive_policy")
            exec(compile(code, "adaptive_policy.py (from notebook)", "exec"), mod.__dict__)
            return mod
    raise RuntimeError(f"Could not find adaptive_policy.py cell in {nb_path}")


class TestRiceJoulePolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.AP = load_adaptive_policy_from_notebook(NOTEBOOK_PATH)
        cls.K = 10
        cls.items_by_class = {
            c: list(range(c * 100, c * 100 + (40 if c >= 8 else 100))) for c in range(cls.K)
        }

    def test_class_queues_determinism_and_reshuffle(self):
        q1 = self.AP.ClassQueues(self.items_by_class, seed=42)
        q2 = self.AP.ClassQueues(self.items_by_class, seed=42)
        # Take more than minority class size (40) to force reshuffle
        seq1 = [q1.take(9, 64) for _ in range(2)]
        seq2 = [q2.take(9, 64) for _ in range(2)]
        self.assertEqual(seq1, seq2)
        self.assertEqual(len(seq1[0]), 64)
        self.assertTrue(set(seq1[0]).issubset(set(self.items_by_class[9])))

    def test_all_strategies_equal_class_exposure_and_size_quotas(self):
        classes = list(range(self.K))
        gain = {c: (0.30 if c % 2 == 0 else 0.05) for c in classes}
        alloc = self.AP.allocate(gain, random.Random(42), n_per_class=64)

        for strat in self.AP.STRATEGIES:
            q = self.AP.ClassQueues(self.items_by_class, seed=42)
            block = self.AP.build_block(
                strat, q, classes, random.Random(49), alloc=(alloc if strat == "ricejoule" else None)
            )
            self.assertEqual(len(block), 640, f"{strat}: block must have 640 items")

            # Every class must receive exactly 64 images
            cls_counts = Counter(c for _, _, c in block)
            self.assertEqual(set(cls_counts.keys()), set(classes))
            self.assertTrue(all(v == 64 for v in cls_counts.values()), f"{strat}: uneven class counts")

            size_counts = Counter(s for _, s, _ in block)
            if strat == "small_only":
                self.assertEqual(size_counts[112], 640)
                self.assertEqual(size_counts[224], 0)
            elif strat == "large_only":
                self.assertEqual(size_counts[112], 0)
                self.assertEqual(size_counts[224], 640)
            elif strat == "random_mix":
                self.assertEqual(size_counts[112], 320)
                self.assertEqual(size_counts[224], 320)
                for c in classes:
                    c_sizes = Counter(s for _, s, cl in block if cl == c)
                    self.assertEqual(c_sizes[112], 32)
                    self.assertEqual(c_sizes[224], 32)
            elif strat == "ricejoule":
                self.assertEqual(size_counts[112], 320)
                self.assertEqual(size_counts[224], 320)
                for c in classes:
                    c_sizes = Counter(s for _, s, cl in block if cl == c)
                    if c % 2 == 0:  # high gain classes
                        self.assertEqual((c_sizes[112], c_sizes[224]), (16, 48))
                    else:
                        self.assertEqual((c_sizes[112], c_sizes[224]), (48, 16))

    def test_ricejoule_warmup_is_50_50_per_class(self):
        q = self.AP.ClassQueues(self.items_by_class, seed=42)
        block = self.AP.build_block("ricejoule", q, list(range(self.K)), random.Random(49), alloc=None)
        for c in range(self.K):
            c_sizes = Counter(s for _, s, cl in block if cl == c)
            self.assertEqual((c_sizes[112], c_sizes[224]), (32, 32))

    def test_identical_item_order_across_strategies_same_seed(self):
        seqs = {}
        for strat in self.AP.STRATEGIES:
            q = self.AP.ClassQueues(self.items_by_class, seed=123)
            block = self.AP.build_block(strat, q, list(range(self.K)), random.Random(130), alloc=None)
            seqs[strat] = [idx for idx, _, _ in block]
        for strat in self.AP.STRATEGIES[1:]:
            self.assertEqual(seqs["small_only"], seqs[strat])

    def test_seeded_tie_breaking_in_allocate(self):
        tied_gain = {c: 0.10 for c in range(self.K)}
        a1 = self.AP.allocate(tied_gain, random.Random(42))
        a2 = self.AP.allocate(tied_gain, random.Random(42))
        self.assertEqual(a1, a2)
        high_count = sum(1 for ns, nl in a1.values() if nl == 48)
        low_count = sum(1 for ns, nl in a1.values() if nl == 16)
        self.assertEqual((high_count, low_count), (5, 5))

    def test_make_batches_homogeneous_and_lossless(self):
        q = self.AP.ClassQueues(self.items_by_class, seed=42)
        block = self.AP.build_block("random_mix", q, list(range(self.K)), random.Random(49))
        batches = self.AP.make_batches(block, random.Random(49), batch_size=32)

        self.assertEqual(len(batches), 20)  # 640 / 32
        self.assertEqual(sum(len(idxs) for idxs, _ in batches), 640)

        # Every batch must carry one valid uniform size and exactly 32 items
        for idxs, bsz in batches:
            self.assertIn(bsz, (self.AP.SMALL, self.AP.LARGE))
            self.assertEqual(len(idxs), 32)

        # Exact multiset equality of (row_index, size) pairs handles mid-block queue wraps
        expected_pairs = Counter((idx, sz) for idx, sz, _ in block)
        actual_pairs = Counter((idx, bsz) for idxs, bsz in batches for idx in idxs)
        self.assertEqual(actual_pairs, expected_pairs, "Batching altered (image, size) pairs!")
    def test_probe_schedule_fires_strictly_once(self):
        sched = self.AP.ProbeSchedule((0.10, 0.35, 0.60, 0.85))
        self.assertIsNone(sched.next_due(0.05))
        fired = []
        for frac in (0.10, 0.12, 0.35, 0.36, 0.61, 0.86, 0.95):
            while True:
                f = sched.next_due(frac)
                if f is None:
                    break
                fired.append(f)
                sched.mark_done(f)
        self.assertEqual(fired, [0.10, 0.35, 0.60, 0.85])

    def test_policy_log_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "policy_log.csv"
            log = self.AP.PolicyLog(str(p))
            r112 = [0.5] * self.K
            r224 = [0.7 if c < 5 else 0.5 for c in range(self.K)]
            gain = self.AP.compute_gain(r112, r224)
            alloc = self.AP.allocate(gain, random.Random(42))
            log.write("run_test", 0.10, 1500.0, r112, r224, gain, alloc)
            with p.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), self.K)
            self.assertEqual(sum(int(r["high"]) for r in rows), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)