import argparse
import json
from pathlib import Path

from .experiment import experiment, frontier, init


def parser():
    app = argparse.ArgumentParser(prog="heuristic")
    commands = app.add_subparsers(dest="command", required=True)
    discover = commands.add_parser("discover", help="search, freeze, validate and export a real task")
    discover.add_argument("problem", choices=("mnist", "pen"))
    discover.add_argument("run", type=Path)
    discover.add_argument("--assets", type=Path, default=Path.home()/".cache"/"heuristic")
    discover.add_argument("--seed", type=int, default=42)
    discover.add_argument("--drops", type=int, default=16, help="pen holdout drops per condition")
    discover.add_argument("--generations", type=int, default=36, help="pen evolution generations")
    start = commands.add_parser("init", help="snapshot a trusted task and evaluate baseline 0")
    start.add_argument("task", type=Path)
    start.add_argument("run", type=Path)
    start.add_argument("--budget", type=int, default=20, help="trial count including baseline")
    start.add_argument("--timeout", type=int, default=5, help="seconds per batch")
    start.add_argument("--memory-mb", type=int, default=256, help="worker address space in MiB")
    start.add_argument("--seed", type=int, default=42)
    trial = commands.add_parser("try", help="evaluate candidate on development inputs")
    trial.add_argument("run", type=Path)
    trial.add_argument("source", type=Path)
    trial.add_argument("--hypothesis", required=True)
    trial.add_argument("--parent", type=int, default=0)
    commands.add_parser("list", help="show trials and Pareto frontier").add_argument("run", type=Path)
    freeze = commands.add_parser("freeze", help="lock selection and close search")
    freeze.add_argument("run", type=Path)
    freeze.add_argument("id", type=int)
    commands.add_parser("validate", help="consume one holdout evaluation").add_argument("run", type=Path)
    export = commands.add_parser("export", help="write standalone solver and manifest")
    export.add_argument("run", type=Path)
    export.add_argument("dest", type=Path)
    return app


def dispatch(args):
    if args.command == "discover":
        from .discover import discover
        return discover(args.problem, args.run, args.assets, args.seed, args.drops, args.generations)
    if args.command == "init":
        return init(args.task, args.run, args.budget, args.timeout, args.memory_mb, args.seed)
    with experiment(args.run) as exp:
        match args.command:
            case "try":
                return exp.trial(args.source.read_text(encoding="utf-8"), args.hypothesis, args.parent)
            case "list":
                return dict(trials=exp.rows, frontier=frontier(exp.rows))
            case "freeze":
                return exp.freeze(args.id)
            case "validate":
                return exp.validate()
            case "export":
                return exp.export(args.dest)


def compact(obj):
    if isinstance(obj, list):
        return [compact(v) for v in obj]
    if isinstance(obj, dict):
        return {k: compact(v) for k, v in obj.items() if k != "losses" or not isinstance(v, list)}
    return obj


def main():
    app = parser()
    try:
        result = dispatch(app.parse_args())
    except (OSError, ValueError, KeyError) as exc:
        app.error(str(exc))
    print(json.dumps(compact(result), ensure_ascii=False, indent=2))
    if result.get("status") == "error" or result.get("passed") is False:
        raise SystemExit(1)
