<h1 align="center">PA-CLIP</h1>

<h2 align="center">Learning Fine-Grained Vision-Language Alignment<br>from Discriminative Part Descriptions</h2>

<p align="center">
  <strong>Sibo Yin</strong> &nbsp;·&nbsp; <strong>Yuxin Peng</strong><sup>†</sup><br>
  Wangxuan Institute of Computer Technology, Peking University<br>
  <sup>†</sup> Corresponding author
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#data-format">Data format</a> ·
  <a href="LICENSE">License</a>
</p>

<p align="center">
  <a href="assets/pa-clip-overview.png">
    <img src="assets/pa-clip-overview.png" width="100%" alt="PA-CLIP aligns a bird image with short and long captions, and aligns its beak, eyes, and wings with individual part descriptions.">
  </a>
</p>

**PA-CLIP** learns from descriptions of both the whole object and its parts. In the example above, the global captions describe a Western Kingbird perched on a fence. The part descriptions focus on details such as the shape of its beak and the markings on its wings.

> [!NOTE]
> This release includes the **zero-shot classification code and prompt templates** for seven benchmarks. We’re preparing the **training code, model checkpoints, and datasets** and will release them publicly soon.

## Quick start

### 1. Install dependencies

Use Python 3.10 or newer and install PyTorch for your hardware. The reference environment uses Python 3.10, PyTorch 2.8, and Transformers 4.41.0.

```bash
python -m pip install -r requirements.txt
cp datasets.json datasets.local.json
```

### 2. Set up the data and checkpoint

Use [datasets.json](datasets.json) as a template and edit `datasets.local.json`. For the example below, only the `cub` entry is needed. Paths are relative to `--data-root` when provided, or to the config directory otherwise.

| Argument | What to provide |
| --- | --- |
| `--model-path` | A PA-CLIP checkpoint directory or Hub ID with `config.json` and safetensors weights |
| `--model-base` | The matching FG-CLIP tokenizer and image processor. Omit this if both are in the checkpoint |
| `--data-root` | The directory containing your benchmark data |
| `--output` | A separate results directory for each run |

### 3. Evaluate on CUB

```bash
python evaluate.py \
    --config datasets.local.json --data-root ./data \
    --model-path ./checkpoints/pa-clip-base \
    --model-base ./checkpoints/fg-clip-base \
    --tasks cub --output ./results/base-cub
```

Open `summary.md` for a table of Top-1 accuracies in percent or `metrics.json` for the scores as fractions.

<details>
<summary><strong>Run all seven benchmarks on two GPUs</strong></summary>

Omit `--tasks` to evaluate every benchmark. Each GPU loads one copy of the model and runs a subset of the tasks.

```bash
python evaluate.py \
    --config datasets.local.json --data-root ./data \
    --model-path ./checkpoints/pa-clip-large \
    --model-base ./checkpoints/fg-clip-large \
    --devices cuda:0 cuda:1 --output ./results/large
```

</details>

<details>
<summary><strong>Choose a device, batch size, or prompt set</strong></summary>

- **Device** · By default, the evaluator uses one CUDA device if available and falls back to CPU. Use `--devices cpu` to select CPU explicitly.
- **Batch size** · The default is 64 images. Try `--batch-size 16` to reduce memory use.
- **Prompts** · The default is `--templates imagenet`. To try a category-specific prompt set, use a matching task such as `--tasks cub --templates birds`.

</details>

## Benchmarks

Select one or more datasets with `--tasks`, for example `--tasks cub nabirds`. The last column lists optional [prompt templates](paclip/templates.py) for individual tasks.

| Benchmark | Category | `--tasks` | Optional `--templates` |
| --- | --- | --- | --- |
| CUB-200-2011 | Birds | `cub` | `birds` |
| FGVC-Aircraft | Aircraft | `aircraft` | `aircraft` |
| Stanford Dogs | Dogs | `dogs` | `dogs` |
| Oxford-IIIT Pet | Cats and dogs | `pets` | `pets` |
| NABirds | Birds | `nabirds` | `birds` |
| Flowers 102 | Flowers | `flowers` | `flowers` |
| Stanford Cars | Cars | `cars` | `cars` |

## Data format

Each dataset entry points to an image directory, a JSON Lines annotation file, and a JSON class list. For example, the following files describe an Oxford-IIIT Pet sample.

**Dataset entry** · `datasets.local.json`

```json
{
  "pets": {
    "images": "oxford_pets",
    "annotations": "oxford_pets/pets.jsonl",
    "classes": "oxford_pets/pets_classes.json"
  }
}
```

**Class names** · `pets_classes.json` (excerpt)

```json
["beagle", "pug"]
```

**Annotation** · One line from `pets.jsonl`

```json
{"image":"images/beagle_01.jpg","label":"beagle","split":"test"}
```

Image paths are relative to the configured `images` directory. Each label must match a class name exactly. Only rows with `"split":"test"` are evaluated. Adjust the example paths to your local filenames, including the legacy spellings `aricraft.jsonl` and `standford_dogs`.

## Acknowledgments

The model builds on FG-CLIP. The prompts follow OpenAI CLIP. The CLIP implementation retains the original OpenAI and Hugging Face notices.

Code is licensed under [Apache 2.0](LICENSE). Datasets and checkpoints have separate licenses.
