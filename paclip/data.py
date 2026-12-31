"""Dataset manifests and adapters for the test splits."""

import json
from pathlib import Path

FG = ("cub", "aircraft", "dogs", "pets", "nabirds", "flowers", "cars")


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def resolve_paths(config, root, tasks):
    manifest = read_json(config)
    return {
        name: {key: root / Path(value).expanduser() for key, value in manifest[name].items()}
        for name in tasks
    }


def classification_data(images, annotations, classes):
    names = read_json(classes)
    indices = {label: i for i, label in enumerate(names)}
    labels = {row["image"]: indices[row["label"]]
              for row in read_lines(annotations) if row["split"] == "test"}
    return names, [(images / path, label) for path, label in labels.items()]
