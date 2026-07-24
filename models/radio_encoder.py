import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, List
sys.path.append(os.getcwd())
from einops import rearrange
from transformers import SiglipTextModel, AutoTokenizer
from .radio.hf_model import RADIOModel, RADIOConfig
from safetensors.torch import load_file
import json


class RADIOEncoder(nn.Module):
    '''
    Vision encoder: RADIOv4-SO400M (frozen, 431M)
    Text encoder: SigLIP2-base (frozen, 282M, 768-dim native)
    Multi-scale guidance: extracted from RADIO intermediate layers
    '''

    def __init__(self, device: str):
        super().__init__()

        # ---- load RADIOv4-SO400M backbone ----
        with open('pretrained_models/radio_config.json') as f:
            cfg = json.load(f)
        self.radio_model = RADIOModel(RADIOConfig(
            **{k: v for k, v in cfg.items() if not k.startswith('_')}))
        sd = load_file('pretrained_models/radio_model.safetensors')
        self.radio_model.load_state_dict(sd, strict=False)
        self.radio_model.eval().to(device)
        for param in self.radio_model.parameters():
            param.requires_grad = False

        self.patch_size = 16
        self.embed_dim = 1152  # SO400M feature dim
        self.device = device
        self.feature_size = 768  # output dim for fusion compatibility

        # ---- guidance layer indices ----
        total_blocks = 27
        self.guidance_indices = [
            total_blocks * 1 // 4,   # layer  6 → guid3 (early)
            total_blocks * 2 // 4,   # layer 13 → guid2 (mid)
            total_blocks * 7 // 8,   # layer 23 → guid1 (deep)
        ]

        # ---- guidance projections (trainable, ~2M) ----
        # guid1: 512ch @ 24×24 (deep, for fusion Swin blocks)
        # guid2: 256ch @ 48×48 (mid, for decoder Up1)
        # guid3: 128ch @ 96×96 (early, for decoder Up2)
        self.guidance_projections = nn.ModuleList([
            nn.Conv2d(1152, 512, kernel_size=1),  # guid1
            nn.Conv2d(1152, 256, kernel_size=1),  # guid2
            nn.Conv2d(1152, 128, kernel_size=1),  # guid3
        ]).to(device)
        self.guidance_sizes = [(24, 24), (48, 48), (96, 96)]

        # ---- visual projection (trainable, ~0.9M): 1152 → 768 ----
        self.visual_proj = nn.Conv1d(1152, 768, kernel_size=1).to(device)

        # ---- SigLIP2-base text encoder (frozen, 282M, 768-dim) ----
        siglip_model = SiglipTextModel.from_pretrained(
            '/workspace/siglip2-base', local_files_only=True)
        siglip_model.eval().to(device)
        for param in siglip_model.parameters():
            param.requires_grad = False
        self.siglip_text = siglip_model
        self.siglip_tokenizer = AutoTokenizer.from_pretrained(
            '/workspace/siglip2-base', local_files_only=True)

    def train(self, mode=True):
        self.training = False
        return self

    def eval(self):
        self.train(False)
        return self

    def encode_image(self, image: Tensor, return_guidance: bool = False):
        '''
        Args:
            image: [B, 3, H, W] in [0, 1] range
            return_guidance: if True, return (visual, guidance_list)
        '''
        BS = image.shape[0]
        x = F.interpolate(image, size=(384, 384), mode='bilinear',
                          align_corners=True)

        if not return_guidance:
            _, features = self.radio_model.radio_model(
                x, feature_fmt='NCHW')
            visual = features.features  # [B, 1152, 24, 24]
            visual = self.visual_proj(
                rearrange(visual, 'b d h w -> b d (h w)')
            ).reshape(BS, 768, 24, 24)
            return visual

        # ---- full forward + intermediates in one pass ----
        out = self.radio_model.radio_model.forward_intermediates(
            x,
            indices=self.guidance_indices,
            output_fmt='NCHW',
            intermediates_only=False,
        )
        final, intermediates = out

        # visual features from final output
        visual = final.features  # [B, 1152, 24, 24]
        visual = self.visual_proj(
            rearrange(visual, 'b d h w -> b d (h w)')
        ).reshape(BS, 768, 24, 24)

        # build guidance list (guid1, guid2, guid3 matching Swin order)
        guid_list = []
        # guid1 from deepest intermediate (index 2), guid2 from mid (index 1), guid3 from early (index 0)
        intermediate_order = [2, 1, 0]  # deep→shallow = guid1→guid3
        for i, si in enumerate(intermediate_order):
            feat = intermediates[si]  # [B, 1152, 24, 24]
            g = F.interpolate(feat, size=self.guidance_sizes[i],
                              mode='bilinear', align_corners=True).contiguous()
            g = self.guidance_projections[i](g)
            guid_list.append(g)

        return visual, guid_list

    def encode_prompt(self, prompts: List[List[str]]) -> Tensor:
        '''
        Uses SigLIP2-base text encoder.
        Returns: [B, T, 768] — native 768-dim, no projection needed
        '''
        prompts = [prompt_list[1:] for prompt_list in prompts]
        B, T = len(prompts), len(prompts[0])

        flat_texts = []
        for prompt_list in prompts:
            flat_texts.extend(prompt_list)

        inputs = self.siglip_tokenizer(
            flat_texts, padding='max_length', truncation=True,
            max_length=64, return_tensors='pt')
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            x = self.siglip_text(**inputs)
            x = x.pooler_output  # [B*T, 768]

        x = rearrange(x, '(B T) D -> B T D', B=B, T=T)
        return x

    def forward(self, image: Tensor, prompts: List[List[str]]) -> Tuple[Tensor, Tensor]:
        text_embs = self.encode_prompt(prompts)
        visual_featmap = self.encode_image(image)
        return visual_featmap, text_embs
