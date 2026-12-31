"""Inference-only adaptation of the FG-CLIP dual encoder."""

from torch import nn

from .modeling_clip import CLIPPreTrainedModel, CLIPTextTransformer, CLIPVisionTransformer


class FGCLIPModel(CLIPPreTrainedModel):
    # Full checkpoints contain auxiliary parameters unused by classification.
    _keys_to_ignore_on_load_unexpected = [
        r"^text_model\.embeddings\.position_embedding_(ori|res)\.weight$",
        r"^text_filip_projection\.weight$",
        r"^logit_scale(_finegraind|_hardneg)?$",
    ]

    def __init__(self, config):
        super().__init__(config)
        text, vision = config.text_config, config.vision_config
        text.eos_token_id = text.pad_token_id = 49407
        text.bos_token_id = 49406
        self.text_model = CLIPTextTransformer(text)
        self.vision_model = CLIPVisionTransformer(vision)
        self.visual_projection = nn.Linear(vision.hidden_size, config.projection_dim, bias=False)
        self.text_projection = nn.Linear(text.hidden_size, config.projection_dim, bias=False)
        self.post_init()

    def get_image_features(self, pixel_values):
        return self.visual_projection(self.vision_model(pixel_values=pixel_values)[1])

    def get_text_features(self, input_ids):
        return self.text_projection(self.text_model(input_ids=input_ids)[1])
