"""Make a real-data subset of the curb-detection dataset for the lifelong learning PoC.

Takes evenly spaced real (Cityscapes) and synthetic samples, copies their image and
label files, and writes the same index layout (paths relative to each split). The full
dataset (about 2 GB) is prepared by the example's scripts/02_prepare_dataset.py.

Usage, from the Ianvs root:
    python examples/cityscapes-synthia/lifelong_learning_bench/curb-detection/scripts/02_prepare_dataset.py
    python tests/simulation/lifelong_curb_poc/make_subset.py \
        dataset/curb-detection dataset/curb-detection-4pct 24 8
"""
import os
import shutil
import sys


def main(src, dst, n_train, n_test):
    for split, total in (("train_data", n_train), ("test_data", n_test)):
        with open(os.path.join(src, split, "index.txt"), encoding="utf-8") as index:
            lines = [line for line in index.read().splitlines() if line.strip()]
        real = [line for line in lines if "/real_" in line.split()[0]]
        sim = [line for line in lines if "/real_" not in line.split()[0]]
        half = total // 2
        pick = real[::max(1, len(real) // half)][:half] + sim[::max(1, len(sim) // half)][:half]
        os.makedirs(os.path.join(dst, split, "images"), exist_ok=True)
        for line in pick:
            for rel in line.split():
                shutil.copy2(os.path.join(src, split, rel), os.path.join(dst, split, rel))
        with open(os.path.join(dst, split, "index.txt"), "w", encoding="utf-8") as index:
            index.write("\n".join(pick) + "\n")
        print(f"{split}: {len(pick)} samples of {len(lines)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
