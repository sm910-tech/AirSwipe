"""Train + evaluate the learned motion model on simulated human motion.

    python training/train_motion_model.py [--out gesture_engine/motion_model_default.json]

Everything is deterministic given the seeds below. The report is printed and written to
docs/TRAINING_REPORT.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gesture_engine import GestureClassifier, GestureConfig                      # noqa: E402
from gesture_engine.simulate import build_dataset, evaluate_events, sample_sequences  # noqa: E402
from gesture_engine.training import train_mlp                                     # noqa: E402

SEEDS = {"train": 11, "val": 22, "test": 33, "shift": 44}


def summarise(r):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "per_kind"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "gesture_engine" / "motion_model_default.json"))
    ap.add_argument("--train-seqs", type=int, default=8000)
    ap.add_argument("--eval-seqs", type=int, default=800)
    ap.add_argument("--report", default=str(ROOT.parent / "docs" / "TRAINING_REPORT.json"))
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    train = sample_sequences(np.random.default_rng(SEEDS["train"]), a.train_seqs, wide=True)
    val = sample_sequences(np.random.default_rng(SEEDS["val"]), 1000, wide=True)
    Xtr, ytr = build_dataset(train)
    Xva, yva = build_dataset(val)
    print(f"train samples {Xtr.shape} (pos {ytr.mean():.3f})   val samples {Xva.shape}   {time.time()-t0:.0f}s")

    model = train_mlp(Xtr, ytr, hidden=(16, 8), epochs=80, lr=3e-3, val=(Xva, yva), seed=0,
                      meta={"trained_on": "simulated human motion", "train_sequences": a.train_seqs,
                            "seeds": SEEDS, "note": "not trained on real hand recordings"})
    p = model.predict_batch(Xva)
    acc = float(((p > .5) == (yva > .5)).mean())
    print(f"val frame-level accuracy at 0.5: {acc:.4f}")

    report = {"train_samples": int(len(ytr)), "val_frame_accuracy": acc, "sets": {}}
    for name, shift in (("test", False), ("shift", True)):
        seqs = sample_sequences(np.random.default_rng(SEEDS[name]), a.eval_seqs, shift=shift)
        rules = evaluate_events(lambda: GestureClassifier(GestureConfig(), model=None), seqs)
        row = {"rules": summarise(rules)}
        for sens in (0.2, 0.5, 0.8):
            cfg = GestureConfig(sensitivity=sens)
            row[f"learned@sens{sens}"] = summarise(evaluate_events(lambda: GestureClassifier(cfg, model=model), seqs))
        report["sets"][name] = row
        print(f"\n== {name}{' (distribution shift)' if shift else ''}: {a.eval_seqs} sequences, {rules['minutes']:.1f} min")
        for k, v in row.items():
            print(f"  {k:18s} recall {v['recall']:.3f}  FP/min {v['fp_per_minute']:.3f}  wrong-dir {v['wrong_direction']}  "
                  f"latency med {v['latency_median_s']}s p90 {v['latency_p90_s']}s")
    if not a.no_save:
        model.save(a.out)
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(report, indent=2))
        print("\nsaved", a.out, "and", a.report)
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
