"""
ECA Regression Pipeline – master runner.

Steps
-----
  1  build_features  : extract 70-dim static features + create train/val/test split
  2  train           : train FT-Transformer, print learning curves, save model
  3  evaluate        : load model, generate all evaluation charts + test metrics

Usage
-----
  python run.py              # run all three steps
  python run.py --from 2     # resume from step 2 (features already built)
  python run.py --only 3     # run evaluation only
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

STEPS = [
    (1, "scripts/01_build_features.py", "Build Features + Split"),
    (2, "scripts/02_train.py",          "Train FT-Transformer"),
    (3, "scripts/03_evaluate.py",       "Evaluate + Charts"),
]

ROOT = Path(__file__).parent


def run_step(num: int, script: str, name: str) -> bool:
    print(f"\n{'='*60}")
    print(f"  Step {num}: {name}")
    print(f"{'='*60}")
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, str(ROOT / script)],
        cwd=str(ROOT),
    )
    elapsed = time.time() - t0
    ok = result.returncode == 0
    print(f"\n  [{'OK' if ok else 'FAILED'}] Step {num} in {elapsed:.1f}s")
    return ok


def main():
    parser = argparse.ArgumentParser(description="ECA regression pipeline")
    parser.add_argument("--from", dest="from_step", type=int, default=1,
                        help="Start from this step (inclusive, default 1)")
    parser.add_argument("--only", type=int, default=None,
                        help="Run only this step number")
    args = parser.parse_args()

    if args.only is not None:
        steps = [s for s in STEPS if s[0] == args.only]
    else:
        steps = [s for s in STEPS if s[0] >= args.from_step]

    if not steps:
        print("No steps selected.")
        return

    print(f"Running steps: {[s[0] for s in steps]}")
    t0 = time.time()

    for num, script, name in steps:
        if not run_step(num, script, name):
            print(f"\nPipeline aborted at step {num}.")
            sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  All steps complete in {(time.time()-t0)/60:.1f} min.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
