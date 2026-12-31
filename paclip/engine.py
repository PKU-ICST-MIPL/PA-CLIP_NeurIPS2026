"""Feature extraction for zero-shot fine-grained classification."""

import torch
from PIL import Image
from torch.nn.functional import normalize
from tqdm import tqdm
from transformers import AutoTokenizer, CLIPImageProcessor

from .data import classification_data
from .model import FGCLIPModel
from .templates import imagenet_templates, specific_templates


class Evaluator:
    def __init__(self, checkpoint, processor, device):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(processor, trust_remote_code=False)
        self.processor = CLIPImageProcessor.from_pretrained(processor)
        self.model = FGCLIPModel.from_pretrained(checkpoint, use_safetensors=True).eval().to(self.device)

    def text(self, prompts):
        ids = self.tokenizer(
            prompts, max_length=77, padding="max_length", truncation=True,
            return_tensors="pt",
        ).input_ids.to(self.device)
        return normalize(self.model.get_text_features(ids))

    def images(self, paths):
        batch = []
        for path in paths:
            with Image.open(path) as image:
                # The suite resizes to a square before the backbone-specific processor.
                batch.append(image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC))
        values = self.processor.preprocess(batch, return_tensors="pt").pixel_values
        return normalize(self.model.get_image_features(values.to(self.device)))

    def classify(self, name, paths, batch_size, templates):
        names, samples = classification_data(**paths)
        prompts = imagenet_templates if templates == "imagenet" else specific_templates[templates]
        weights = []
        for label in tqdm(names, desc=f"{name} prompts"):
            features = self.text([prompt.format(label) for prompt in prompts])
            weights.append(normalize(features.mean(dim=0), dim=0))
        classifier = torch.stack(weights, dim=1)
        hits = 0
        for start in tqdm(range(0, len(samples), batch_size), desc=name):
            paths_batch, targets = zip(*samples[start:start + batch_size])
            logits = 100.0 * self.images(paths_batch) @ classifier
            predictions = logits.softmax(dim=1).argmax(dim=1)
            hits += (predictions.cpu() == torch.tensor(targets)).sum().item()
        return {"images": len(samples), "top1": hits / len(samples)}


@torch.inference_mode()
def evaluate(args, datasets, device):
    evaluator = Evaluator(args.model_path, args.model_base or args.model_path, device)
    return {
        name: evaluator.classify(name, paths, args.batch_size, args.templates)
        for name, paths in datasets.items()
    }
