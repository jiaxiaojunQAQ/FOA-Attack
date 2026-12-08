#!/usr/bin/env python3
"""Demo run: the same SOTAttack with the views of a step run one by one or as one batch, and FOA-Attack.

    python demo.py                                  # seq then batch, 3 images, 300 steps
    python demo.py --images 2 --steps 100           # shorter
    python demo.py --modes batch --images 5         # one mode only
    python demo.py --modes foa,seq,batch            # FOA-Attack gets the same number of encoder passes
    python demo.py --dry-run                        # print the commands, run nothing

Time per image = median gap between two saved images (model loading not counted), so use --images >= 2.
Every call writes to a new folder, so nothing is skipped by the resume logic.
"""
import argparse
import glob
import os
import statistics
import subprocess
import time

from ablation_runs import HERE, build_cmd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=int, default=3, help="number of image pairs (1-100)")
    ap.add_argument("--steps", type=int, default=300, help="optimisation steps of SOTAttack")
    ap.add_argument("--views", type=int, default=5, help="extra views M")
    ap.add_argument("--lam", default="0.5", help="fixed lambda, or 'adaptive'")
    ap.add_argument("--modes", default="seq,batch", help="comma list of: seq, batch, foa")
    ap.add_argument("--foa-steps", type=int, help="default: steps * (views + 2) / 2, same encoder passes")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    if set(modes) - {"seq", "batch", "foa"}:
        ap.error("--modes accepts only seq, batch, foa")
    foa_steps = a.foa_steps or round(a.steps * (a.views + 2) / 2)
    mix = ["optim.mix=adaptive"] if a.lam == "adaptive" else ["optim.mix=fixed", f"optim.fixed_lambda={a.lam}"]
    root = os.path.join(HERE, a.out, time.strftime("%Y%m%d_%H%M%S"))

    results = []
    for mode in modes:
        work = os.path.join(root, mode)
        if mode == "foa":
            steps = foa_steps
            cmd = build_cmd("foa_T300", a.seed, work, f"cuda:{a.gpu}", a.images, [f"optim.steps={steps}"])
            passes = 6 * steps
        else:
            steps = a.steps
            extra = [*mix, f"optim.steps={steps}", f"optim.num_crops={a.views}",
                     f"optim.batch_views={'true' if mode == 'batch' else 'false'}"]
            cmd = build_cmd("goc", a.seed, work, f"cuda:{a.gpu}", a.images, extra)
            passes = 3 * (a.views + 2) * steps
        print(f"\n===== {mode.upper()}: {a.images} images, {steps} steps, {passes} encoder passes per image =====")
        print(" ".join(cmd[1:]), flush=True)
        if a.dry_run:
            continue
        start = time.time()
        subprocess.run(cmd, cwd=HERE, check=True)
        total = time.time() - start
        saved = sorted(os.path.getmtime(f) for f in glob.glob(os.path.join(work, "img", "**", "*.png"), recursive=True))
        gaps = [b - c for c, b in zip(saved, saved[1:])]
        results.append((mode, steps, passes, len(saved), statistics.median(gaps) if gaps else None, total))

    if results:
        print(f"\n{'mode':<7}{'steps':>7}{'passes':>8}{'images':>8}{'s/image':>10}{'total s':>10}")
        for mode, steps, passes, n, sec, total in results:
            print(f"{mode:<7}{steps:>7}{passes:>8}{n:>8}{(f'{sec:.1f}' if sec else '-'):>10}{total:>10.0f}")
        print(f"\nImages: {root}")


if __name__ == "__main__":
    main()
