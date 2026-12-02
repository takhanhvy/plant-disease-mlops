"""Cree un sous-ensemble de PlantVillage (N classes) decoupe en train/val/test.

Exemple :
    python training/prepare_data.py --raw-dir data/raw/PlantVillage --out-dir data/processed \
        --num-classes 10 --max-per-class 400
"""
import argparse
import random
import shutil
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", required=True, help="Dossier avec un sous-dossier par classe")
    p.add_argument("--out-dir", default="data/processed")
    p.add_argument("--classes", nargs="*", help="Liste explicite de classes (sinon les N premieres)")
    p.add_argument("--num-classes", type=int, default=10)
    p.add_argument("--max-per-class", type=int, default=400)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    raw = Path(args.raw_dir)
    out = Path(args.out_dir)
    random.seed(args.seed)

    all_classes = sorted(d.name for d in raw.iterdir() if d.is_dir())
    classes = args.classes or all_classes[: args.num_classes]
    print(f"{len(classes)} classes retenues : {classes}")

    if out.exists():
        shutil.rmtree(out)

    for cls in classes:
        files = [f for f in (raw / cls).iterdir() if f.suffix.lower() in IMG_EXT]
        random.shuffle(files)
        files = files[: args.max_per_class]
        n_test = int(len(files) * args.test)
        n_val = int(len(files) * args.val)
        splits = {
            "test": files[:n_test],
            "val": files[n_test : n_test + n_val],
            "train": files[n_test + n_val :],
        }
        for split, split_files in splits.items():
            dst = out / split / cls
            dst.mkdir(parents=True, exist_ok=True)
            for f in split_files:
                shutil.copy2(f, dst / f.name)
        print(f"  {cls}: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))

    print(f"OK -> {out}")


if __name__ == "__main__":
    main()
