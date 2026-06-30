import torch
from typing import Tuple, List
from omegaconf import DictConfig
from torch import nn
from models.vlm import get_vlm
from models.fusion import get_fusion_module
from models.decoder import get_decoder

def weights_init_kaiming(m):

    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Upsample) or isinstance(m, nn.ConvTranspose2d) or isinstance(m, nn.Conv1d):
        torch.nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
    elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.LayerNorm):
        torch.nn.init.normal_(m.weight, 1.0, 0.02)
        torch.nn.init.constant_(m.bias, 0.0)

class Oryon(torch.nn.Module):
    def __init__(self, args : DictConfig, device : str):
        
        super().__init__()
        
        self.args = args.model
        self.device = device
        self.vlm = get_vlm(self.args, self.device)
        self.vlm_type = self.args.image_encoder.vlm
        self.fusion = get_fusion_module(self.args, self.device)
        self.decoder = get_decoder(self.args, self.device)
        self.init_all()

    def get_trainable_parameters(self) -> list:

        param_list = []
        param_list.extend(self.fusion.parameters())
        param_list.extend(self.decoder.parameters())
        if self.vlm_type == 'radio':
            param_list.extend(self.vlm.guidance_projections.parameters())
            param_list.extend(self.vlm.visual_proj.parameters())

        return param_list

    def train(self, mode=True):
        
        self.training = mode
        self.vlm.train(mode)
        self.fusion.train(mode)
        self.decoder.train(mode)
        
        return self

    def eval(self):

        self.train(False)

    def get_image_input(self, xs : dict) -> Tuple[dict, dict]:
        
        input_a = {'rgb': xs['anchor']['rgb'].to(self.device)}
        input_q = {'rgb': xs['query']['rgb'].to(self.device)}

        return (input_a, input_q)

    def init_all(self):
        if self.vlm_type == 'radio':
            self.vlm.guidance_projections.apply(weights_init_kaiming)
            self.vlm.visual_proj.apply(weights_init_kaiming)
        self.fusion.clip_conv.apply(weights_init_kaiming)
        
        if self.args.use_catseg_ckpt:
            ckpt = torch.load('pretrained_models/catseg.pth', map_location=self.device)
            new_state_dict = dict()
            old_fusion_key = 'sem_seg_head.predictor.transformer'
            new_fusion_key = 'fusion'
            old_dec_key = 'fusion.decoder'
            new_dec_key = 'decoder.decoder'
            
            for k,v in ckpt['model'].items():
                if k.startswith(old_fusion_key):
                    new_k = k.replace(old_fusion_key, new_fusion_key)
                    if new_k.startswith(old_dec_key):
                        new_k = new_k.replace(old_dec_key, new_dec_key)
                    if new_k.startswith('fusion.head'):
                        new_k = new_k.replace('fusion.head', 'decoder.head')
                    new_state_dict[new_k] = v
            
            if self.args.image_encoder.vlm == 'clip':
                old_clip_key = 'sem_seg_head.predictor.clip_model'
                new_clip_key = 'vlm.clip_model'
                for k,v in ckpt['model'].items():
                    if k.startswith(old_clip_key):
                        new_k = k.replace(old_clip_key,new_clip_key)
                        new_state_dict[new_k] = v
                            
            self.load_state_dict(new_state_dict,strict=False)
        else:
            self.fusion.apply(weights_init_kaiming)
            self.decoder.apply(weights_init_kaiming)

    def forward(self, xs: dict):
        
        prompt_emb = self.vlm.encode_prompt(xs['prompt'])
        prompt_emb = prompt_emb.unsqueeze(1)

        if self.vlm_type == 'radio':
            visual_a, guid_a = self.vlm.encode_image(xs['anchor']['rgb'], return_guidance=True)
            visual_q, guid_q = self.vlm.encode_image(xs['query']['rgb'], return_guidance=True)
        else:
            visual_a = self.vlm.encode_image(xs['anchor']['rgb'])
            visual_q = self.vlm.encode_image(xs['query']['rgb'])
            guid_a = self.get_guidance_embeds(xs['anchor']['rgb'])
            guid_q = self.get_guidance_embeds(xs['query']['rgb'])

        feats_a = self.fusion.forward(visual_a, prompt_emb, guid_a)
        feats_q = self.fusion.forward(visual_q, prompt_emb, guid_q)

        mask_a, featmap_a = self.decoder.forward(feats_a, guid_a)
        mask_q, featmap_q = self.decoder.forward(feats_q, guid_q)
        
        assert featmap_a.shape[2:] == self.args.image_encoder.img_size

        return {
            'featmap_a' : featmap_a,
            'featmap_q' : featmap_q,
            'mask_a' : mask_a,
            'mask_q' : mask_q
        }

    def get_guidance_embeds(self, img_: torch.Tensor) -> List[torch.Tensor]:
        '''
        Swin-B guidance (for CLIP mode). Not used when vlm=radio.
        '''
        from torchvision.models import swin_b, Swin_B_Weights
        from torchvision.transforms.functional import normalize
        from torch.nn.functional import interpolate
        from torchvision.models.feature_extraction import create_feature_extractor

        if not hasattr(self, '_guidance_backbone'):
            swin = swin_b(weights=Swin_B_Weights.DEFAULT)
            for param in swin.parameters():
                param.requires_grad = False
            return_nodes = {
                'features.1.1.add_1': 'guidance3',
                'features.2.reduction': 'guidance2',
                'features.4.reduction': 'guidance1',
            }
            backbone = create_feature_extractor(swin, return_nodes=return_nodes)
            backbone.eval()
            self._guidance_backbone = backbone.to(self.device)

        img = img_.clone()
        img = interpolate(img, size=(384, 384), mode='bicubic', align_corners=True)
        img = normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        outs = self._guidance_backbone(img)

        guid1 = outs['guidance1'].transpose(2, 3).transpose(1, 2)
        guid2 = outs['guidance2'].transpose(2, 3).transpose(1, 2)
        guid3 = outs['guidance3'].transpose(2, 3).transpose(1, 2)

        return [guid1, guid2, guid3]
