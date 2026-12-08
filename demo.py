#!/usr/bin/env python3
"""Demo run: the same SOTAttack with the views of a step run one by one or as one batch, and FOA-Attack.

    python demo.py                                  # seq then batch, 3 images, 300 steps
    python demo.py --images 2 --steps 100           # shorter
    python demo.py --modes batch --images 5         # one mode only
    python demo.py --modes foa,seq,batch            # FOA-Attack gets the same number of encoder passes
    python demo.py --modes foa --images 1           # FOA-Attack only
    python demo.py --src cat.jpg --tgt truck.jpg    # your own images (a file or a folder each)
    python demo.py --out /data/demo                 # where to write
    python demo.py --dry-run                        # print the commands, run nothing

Pairs are the i-th source with the i-th target (numeric file order). They are copied to <run>/input as
000.png, 001.png, ... so that every mode attacks exactly the same pairs.

Time per image = median gap between two saved images (model loading not counted), so use --images >= 2.
Every call writes to a new folder, so nothing is skipped by the resume logic.
"""
import argparse
import glob
import os
import re
import shutil
import statistics
import subprocess
import time

from ablation_runs import HERE, build_cmd


IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def list_images(path):
    """One image file, or every image under a folder, in numeric order."""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(path):
        return [path]
    files = [f for f in glob.glob(os.path.join(path, "**", "*"), recursive=True) if f.lower().endswith(IMAGE_EXT)]
    return sorted(files, key=lambda f: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", f)])


def stage(files, folder):
    """Copy to <folder>/imgs/000.png, ... (both attack scripts read this layout; FOA only saves .png names)."""
    os.makedirs(os.path.join(folder, "imgs"), exist_ok=True)
    for i, src in enumerate(files):
        dst = os.path.join(folder, "imgs", f"{i:03d}.png")
        if src.lower().endswith(".png"):
            shutil.copyfile(src, dst)
        else:
            from PIL import Image
            Image.open(src).convert("RGB").save(dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=int, default=3, help="number of image pairs")
    ap.add_argument("--start", type=int, default=0, help="index of the first pair")
    ap.add_argument("--src", default=os.path.join(HERE, "resources/images/bigscale_100"), help="source image or folder")
    ap.add_argument("--tgt", default=os.path.join(HERE, "resources/images/target_images_100"), help="target image or folder")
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

    src, tgt = list_images(a.src), list_images(a.tgt)
    src, tgt = src[a.start:a.start + a.images], tgt[a.start:a.start + a.images]
    n = min(len(src), len(tgt))
    if n == 0:
        ap.error("no image pair: check --src, --tgt and --start")
    src, tgt = src[:n], tgt[:n]
    stage(src, os.path.join(root, "input", "source"))
    stage(tgt, os.path.join(root, "input", "target"))
    data = [f"data.cle_data_path={os.path.join(root, 'input', 'source')}",
            f"data.tgt_data_path={os.path.join(root, 'input', 'target')}"]
    print(f"{n} pair(s):")
    for i, (s_path, t_path) in enumerate(zip(src, tgt)):
        print(f"  {i:03d}  source {s_path}\n       target {t_path}")

    results, links = [], []
    for mode in modes:
        work = os.path.join(root, mode)
        if mode == "foa":
            steps = foa_steps
            cmd = build_cmd("foa_T300", a.seed, work, f"cuda:{a.gpu}", n, [*data, f"optim.steps={steps}"])
            passes = 6 * steps
        else:
            steps = a.steps
            extra = [*data, *mix, f"optim.steps={steps}", f"optim.num_crops={a.views}",
                     f"optim.batch_views={'true' if mode == 'batch' else 'false'}"]
            cmd = build_cmd("goc", a.seed, work, f"cuda:{a.gpu}", n, extra)
            passes = 3 * (a.views + 2) * steps
        print(f"\n===== {mode.upper()}: {n} images, {steps} steps, {passes} encoder passes per image =====")
        print(" ".join(cmd[1:]), flush=True)
        if a.dry_run:
            continue
        start = time.time()
        subprocess.run(cmd, cwd=HERE, check=True)
        total = time.time() - start
        outputs = sorted(glob.glob(os.path.join(work, "img", "**", "*.png"), recursive=True), key=os.path.getmtime)
        links += [(mode, f) for f in outputs]
        saved = [os.path.getmtime(f) for f in outputs]
        gaps = [b - c for c, b in zip(saved, saved[1:])]
        results.append((mode, steps, passes, len(saved), statistics.median(gaps) if gaps else None, total))

    if results:
        print(f"\n{'mode':<7}{'steps':>7}{'passes':>8}{'images':>8}{'s/image':>10}{'total s':>10}")
        for mode, steps, passes, n, sec, total in results:
            print(f"{mode:<7}{steps:>7}{passes:>8}{n:>8}{(f'{sec:.1f}' if sec else '-'):>10}{total:>10.0f}")
        text = "".join(f"{mode:<7}{path}\n" for mode, path in links)
        print(f"\nAdversarial images:\n{text}")
        print(f"Inputs : {os.path.join(root, 'input')}\nRun    : {root}")
        with open(os.path.join(root, "links.txt"), "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
