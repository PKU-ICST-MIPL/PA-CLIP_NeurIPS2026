"""Write metrics only. Do not export paths, environment variables or model metadata."""

import json
from statistics import mean

from .data import FG


def report(results, templates, output):
    lines = ["# PA-CLIP fine-grained classification", ""]
    averages = {}
    fg = [key for key in FG if key in results]
    if fg:
        lines += [f"## Classification ({templates} prompts)", "",
                  "| Dataset | Images | Top-1 (%) |", "|---|---:|---:|"]
        for key in fg:
            row = results[key]
            lines.append(f"| {key} | {row['images']} | {100 * row['top1']:.1f} |")
        if len(fg) == len(FG):
            averages["top1"] = mean(results[key]["top1"] for key in fg)
            lines.append(f"| Mean | | {100 * averages['top1']:.1f} |")
        lines.append("")
    payload = {"templates": templates, "datasets": results, "averages": averages}
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary = "\n".join(lines) + "\n"
    (output / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
