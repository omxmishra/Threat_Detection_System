import argparse

from src.data import prepare
from src.evaluate import evaluate
from src.models import NAMES, train


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("prepare")
    cmd.add_argument("--force", action="store_true")
    cmd = sub.add_parser("train")
    cmd.add_argument("--models", nargs="+", choices=NAMES)
    cmd.add_argument("--seeds", nargs="+", type=int)
    cmd.add_argument("--force", action="store_true")
    sub.add_parser("evaluate")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(force=args.force)
    elif args.command == "train":
        train(names=args.models, seeds=args.seeds, force=args.force)
    elif args.command == "evaluate":
        evaluate()


if __name__ == "__main__":
    main()