"""Run the PA-CLIP zero-shot fine-grained classification suite."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from paclip.data import FG, resolve_paths
from paclip.report import report
from paclip.templates import specific_templates


def run(args, datasets, device):
    from paclip.engine import evaluate
    return evaluate(args, datasets, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("datasets.json"))
    parser.add_argument("--data-root", type=Path, help="Base for relative paths (default: config directory)")
    parser.add_argument("--tasks", nargs="+", choices=FG, default=FG)
    parser.add_argument("--model-path", required=True, help="PA-CLIP checkpoint directory or Hub ID")
    parser.add_argument("--model-base", help="Tokenizer and processor source (default: checkpoint)")
    parser.add_argument("--devices", nargs="+", default=["auto"], help="auto, cpu, or e.g. cuda:0 cuda:1")
    parser.add_argument("--batch-size", type=int, default=64, help="Classification image batch size")
    parser.add_argument("--templates", choices=["imagenet", *specific_templates], default="imagenet")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    datasets = resolve_paths(args.config, args.data_root or args.config.parent, args.tasks)
    devices = args.devices[:len(datasets)]
    if len(devices) == 1:
        results = run(args, datasets, devices[0])
    else:
        results = {}
        with ProcessPoolExecutor(len(devices), mp_context=multiprocessing.get_context("spawn")) as pool:
            items = list(datasets.items())
            jobs = [pool.submit(run, args, dict(items[i::len(devices)]), device)
                    for i, device in enumerate(devices)]
            for job in jobs:
                results.update(job.result())
    report(results, args.templates, args.output)


if __name__ == "__main__":
    main()
