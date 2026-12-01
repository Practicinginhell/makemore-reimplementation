"""Demo: generate names from a saved model.

    python sample.py weights/mlp_batchnorm.pt
    python sample.py weights/mlp_batchnorm.pt -n 30 --prefix ka --seed 7
    python sample.py --compare                       # every saved model, same seed
"""

import argparse
from pathlib import Path

import torch

from makemore.train import load_checkpoint, sample

WEIGHTS = Path(__file__).resolve().parent / "weights"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", type=Path)
    ap.add_argument("-n", type=int, default=15, help="how many names")
    ap.add_argument("--prefix", default="", help="force names to start with these letters")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compare", action="store_true", help="sample from every saved model")
    args = ap.parse_args()

    paths = sorted(WEIGHTS.glob("*.pt")) if args.compare else [args.checkpoint]
    if not paths or paths[0] is None:
        ap.error("give a checkpoint, or --compare")
    prefix = args.prefix.lower()
    for path in paths:
        model, vocab, ckpt = load_checkpoint(path)
        bad = set(prefix) - set(vocab.itos[1:])
        if bad:
            ap.error(f"prefix has characters the model never saw: {sorted(bad)}")
        g = torch.Generator().manual_seed(args.seed)
        names = sample(model, vocab, n=args.n, prefix=prefix, g=g)
        dev = ckpt.get("metrics", {}).get("dev_loss")
        print(f"== {path.stem}" + (f"  (dev loss {dev:.3f})" if dev else ""))
        print("   " + ", ".join(names))


if __name__ == "__main__":
    main()
