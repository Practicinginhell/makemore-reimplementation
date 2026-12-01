"""Run one or more experiments and track them in MLflow.

    python train.py mlp_kaiming                      # one experiment
    python train.py mlp --set steps=20000            # change a setting
    python train.py --all                            # every experiment, lectures 1-3 + extensions
    python train.py --list                           # what exists
"""

import argparse
import ast

from makemore.experiments import EXPERIMENTS, run


def parse_set(items: list[str]) -> dict:
    overrides = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        try:
            overrides[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[key] = value  # plain strings such as init=kaiming
    return overrides


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("experiments", nargs="*", help="experiment names (see --list)")
    ap.add_argument("--all", action="store_true", help="run every experiment in order")
    ap.add_argument("--list", action="store_true", help="list experiments and exit")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--run-name", default=None, help="MLflow run name and output folder")
    args = ap.parse_args()

    if args.list:
        for name, cfg in EXPERIMENTS.items():
            print(f"{name:16} lecture {cfg['lecture']!s:9} {cfg['description']}")
        return
    names = list(EXPERIMENTS) if args.all else args.experiments
    if not names:
        ap.error("name at least one experiment, or use --all / --list")
    if args.run_name and len(names) > 1:
        ap.error("--run-name only works with a single experiment")
    overrides = parse_set(args.set)
    for name in names:
        kwargs = {"seed": args.seed} if args.seed is not None else {}
        s = run(name, overrides, run_name=args.run_name, **kwargs)
        print(f"{name:16} params {s['n_params']:>7,}  train {s['train_loss']:.4f}  "
              f"dev {s['dev_loss']:.4f}  test {s['test_loss']:.4f}  ({s['train_seconds']}s)")
        print("  samples:", ", ".join(s["samples"]))


if __name__ == "__main__":
    main()
