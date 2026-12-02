"""Telecharge automatiquement un sous-ensemble de PlantVillage depuis GitHub puis prepare
train/val/test (appelle prepare_data.py).

Source : https://github.com/spmohanty/plantvillage-dataset (dossier raw/color, 38 classes)

On ne telecharge PAS tout le repo (~1 Go) : clone partiel (--filter=blob:none, sans images),
puis sparse-checkout limite aux N images tirees au hasard dans chaque classe choisie.

    python training/download_data.py                       # 10 classes x 400 images
    python training/download_data.py --max-per-class 200   # plus rapide
    python training/download_data.py --list-classes        # voir les 38 classes

Necessite git >= 2.27.
"""
import argparse
import functools
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

print = functools.partial(print, flush=True)  # noqa: A001 (ordre des logs avec le sous-process)

REPO_URL = "https://github.com/spmohanty/plantvillage-dataset.git"
SUBDIR = "raw/color"
DEFAULT_CLASSES = [
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___healthy",
]


def git(*args, cwd=None, input=None) -> str:
    res = subprocess.run(["git", *args], cwd=cwd, input=input, check=True,
                         capture_output=True, text=True, encoding="utf-8")
    return res.stdout


def escape_pattern(path: str) -> str:
    # Pattern sparse-checkout "non-cone" (syntaxe .gitignore) : on echappe les jokers
    for ch in "\\*?[]!#":
        path = path.replace(ch, "\\" + ch)
    return "/" + path


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--repo-dir", default="data/raw/plantvillage-dataset")
    p.add_argument("--out-dir", default="data/processed")
    p.add_argument("--classes", nargs="*", default=DEFAULT_CLASSES)
    p.add_argument("--max-per-class", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--list-classes", action="store_true")
    p.add_argument("--skip-prepare", action="store_true", help="Ne pas lancer prepare_data.py")
    args = p.parse_args()

    repo = Path(args.repo_dir)
    if not (repo / ".git").exists():
        print(f"Clone partiel de {REPO_URL} (sans les images)...")
        repo.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "--filter=blob:none", "--no-checkout", "--depth", "1", REPO_URL, str(repo))

    # Liste de tous les fichiers (les "trees" sont deja la, aucune image telechargee)
    files = git("ls-tree", "-r", "-z", "--name-only", "HEAD", SUBDIR, cwd=repo).split("\0")
    by_class = defaultdict(list)
    for f in filter(None, files):
        by_class[f.split("/")[2]].append(f)

    if args.list_classes:
        for cls in sorted(by_class):
            print(f"{len(by_class[cls]):5d}  {cls}")
        return

    unknown = [c for c in args.classes if c not in by_class]
    if unknown:
        sys.exit(f"Classes inconnues : {unknown}\n(voir --list-classes)")

    rng = random.Random(args.seed)
    selected = []
    for cls in args.classes:
        imgs = sorted(by_class[cls])
        selected += rng.sample(imgs, min(args.max_per_class, len(imgs)))
    print(f"{len(selected)} images a telecharger ({len(args.classes)} classes)...")

    git("sparse-checkout", "set", "--no-cone", "--stdin", cwd=repo,
        input="\n".join(escape_pattern(f) for f in selected) + "\n")
    git("checkout", cwd=repo)  # telecharge uniquement les images selectionnees

    raw_dir = repo / SUBDIR
    print(f"Images disponibles dans {raw_dir}")

    if not args.skip_prepare:
        subprocess.run([sys.executable, str(here / "prepare_data.py"),
                        "--raw-dir", str(raw_dir), "--out-dir", args.out_dir,
                        "--classes", *args.classes,
                        "--max-per-class", str(args.max_per_class),
                        "--seed", str(args.seed)], check=True)


if __name__ == "__main__":
    main()
