import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from einops import rearrange
# # img: (N,C,H,W), mask: (N,1,H,W) with 0/1 or [0,1]
# img_premul = img * mask
# img_r = F.interpolate(img_premul, size=new_size, mode='bilinear', align_corners=False, antialias=True)
# mask_r = F.interpolate(mask,        size=new_size, mode='bilinear', align_corners=False)

# eps = 1e-8
# out = img_r / (mask_r + eps)
# # keep masked regions exactly zero if you like
# out = out * (mask_r > 1e-6)


class ijepaEncoder(nn.Module):
    def __init__(self, 
                 name, 
                 ckpt_path,
                 use_target_encoder = False, 
                 **kwargs):
        super().__init__()
        from .ijepa import vit_huge, vit_giant, vit_predictor
        if name == 'ijepa_huge_224_14':
            img_size, patch_size, embed_dim = 224, 14, 1280
            encoder =  vit_huge(patch_size=14, img_size = [224],  **kwargs)
            predictor = vit_predictor(num_patches=encoder.patch_embed.num_patches,
                                    embed_dim=encoder.embed_dim,
                                    num_heads=encoder.num_heads,
                                    predictor_embed_dim=384,
                                    depth=12)
        elif name == 'ijepa_huge_448_16':
            img_size, patch_size, embed_dim = 448, 16, 1280
            encoder = vit_huge(patch_size=16, img_size = [448], **kwargs)
            predictor = vit_predictor(num_patches=encoder.patch_embed.num_patches,
                                    embed_dim=encoder.embed_dim,
                                    num_heads=encoder.num_heads,
                                    predictor_embed_dim=384,
                                    depth=12)
        elif name == 'ijepa_giant_224_16':
            img_size, patch_size, embed_dim = 224, 16, 1408
            encoder = vit_giant(patch_size=16, img_size = [224], **kwargs)
            predictor = vit_predictor(num_patches=encoder.patch_embed.num_patches,
                                    embed_dim=encoder.embed_dim,
                                    num_heads=encoder.num_heads,
                                    predictor_embed_dim=384,
                                    depth=16)
        else:
            raise ValueError(f"Unknown encoder name: {name}")
        self.encoder = encoder
        self.predictor = predictor

        # load checkpoints
        ijepa_ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        encoder_key = 'target_encoder' if  use_target_encoder else 'encoder'
        encoder_ckpt = {k.replace("module.", ""): v for k, v in ijepa_ckpt[encoder_key].items()}
        predictor_ckpt = {k.replace("module.", ""): v for k, v in ijepa_ckpt['predictor'].items()}
        self.encoder.load_state_dict(encoder_ckpt, strict=True)
        self.predictor.load_state_dict(predictor_ckpt, strict=True)
        del encoder_ckpt, predictor_ckpt, ijepa_ckpt

        self.name = name
        self.img_size = (img_size, img_size)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_patches = self.encoder.patch_embed.num_patches
        self.use_target_encoder = use_target_encoder


    def forward(self, imgs, masks = None):
        ''' 
            - mask_in : binary (0: keep, 1: remove)
            - mask_pred: binary (0: ... , 1: pred)
        '''
        x = imgs
        B, _, H, W = x.shape
        if (H, W) != self.img_size:
            x = F.interpolate(x, size=self.img_size, mode='bicubic')
        embed_dim = self.encoder.embed_dim
        
        if masks is not None:
            # TODO: mask resolution
            # mask_patch_num = masks.shape[1]
            # mask_h = mask_w = int(mask_patch_num ** 0.5)
            # if mask_patch_num != self.num_patches:
            #     masks = masks.reshape(B, mask_h, mask_w).unsqueeze(1)

            unseen_idx = masks.nonzero()[:,1].reshape(B, -1) # jepa mask, unseen indices
            seen_idx = (1-masks).nonzero()[:,1].reshape(B, -1) # jepa unmask, seen indices
        else:
            seen_idx = None
        f_seen = self.encoder(x, masks=seen_idx)
        f_unseen_pred = self.predictor(f_seen, masks_x = seen_idx, masks = unseen_idx)

        seq_len = f_seen.shape[1] + f_unseen_pred.shape[1]
        f_pred_full = torch.empty((B, seq_len, embed_dim )).to(x.device, dtype=x.dtype)
        f_pred_full[(1 - masks).nonzero(as_tuple=True)] = f_seen.reshape(-1, embed_dim)
        f_pred_full[masks.nonzero(as_tuple=True)] = f_unseen_pred.reshape(-1, embed_dim)

        return f_pred_full
    
#     alpha = 1.0 - mask          # 1 = visible, 0 = hidden

# # premultiply by visibility
# img_premul = img * alpha

# # resize
# img_r   = F.interpolate(img_premul, size=new_size, mode='bilinear',
#                         align_corners=False, antialias=True)
# alpha_r = F.interpolate(alpha,      size=new_size, mode='bilinear',
#                         align_corners=False)

# # unpremultiply (avoid divide-by-zero)
# eps = 1e-8
# out = img_r / (alpha_r + eps)

# # reapply hidden regions exactly (optional)
# mask_r = F.interpolate(mask, size=new_size, mode='nearest')  # or bilinear+threshold
# out = out * (1.0 - mask_r)

def resize_img_w_mask(img, mask, new_size):
    alpha = 1.0 - mask.float()          # 1 = visible, 0 = hidden
    # premultiply by visibility
    img_premul = img * alpha

    # resize
    img_r   = F.interpolate(img_premul, size=new_size, mode='bilinear',
                            align_corners=False, antialias=True)
    alpha_r = F.interpolate(alpha,      size=new_size, mode='bilinear',
                            align_corners=False)

    # unpremultiply (avoid divide-by-zero)
    eps = 1e-8
    out = img_r / (alpha_r + eps)

    # reapply hidden regions exactly (optional)
    mask_r = F.interpolate(mask.to(img), size=new_size, mode='nearest')  # or bilinear+threshold
    out = out * (1.0 - mask_r)
    return out, mask_r

class dinov2Encoder(nn.Module):
    def __init__(self, 
    
        name= 'dinov2_vitg14_reg',
        img_size = 224, # 224 ?
        bf16 = False,
        pretrained = True,
        interpolate_mode = 'nearest',
    ):
        super().__init__()
        self.interpolate_mode = interpolate_mode
        self.encoder = torch.hub.load('facebookresearch/dinov2', name, pretrained= pretrained)
        if bf16:
            self.encoder = self.encoder.to(dtype=torch.bfloat16)

        self.name = name
        self.patch_size = self.encoder.patch_size
        # self.img_size = self.encoder.patch_embed.img_size
        self.img_resolution = (img_size, img_size)
        self.embed_dim = self.encoder.embed_dim

        # self.num_patches = self.encoder.patch_embed.num_patches
        token_h = token_w = (img_size // self.patch_size) 
        self.token_resolution = (token_h, token_w)
        #    self.num_patches = token_h * token_w

        #    self.target_token_resolution = (target_token_size, target_token_size)

        self.enable_grad = False
    
    def forward(self, imgs, masks= None):
        if self.enable_grad:
            return self._forward_impl(imgs, masks)
        else:
            with torch.no_grad():
                out = self._forward_impl(imgs, masks)
            return out
        
    def _forward_impl(self, imgs, masks = None):
        ''' imgs (normalized)
            masks: [B, N]
        '''
        original_dtype = imgs.dtype
        for p in self.encoder.parameters():
            dtype = p.dtype
            break
        x = imgs
        # normalize # NOT USED
        # x = (x - self.img_mean.to(x)) / self.img_std.to(x)
        B, c, H, W = x.shape
        assert c == 3
        # if masks is not None:
        #     mask_h = mask_w = int(masks.shape[1] ** 0.5)
        #     assert self.token_resolution == (mask_h, mask_w), f"token_resolution {self.token_resolution} should match mask resolution {(mask_h, mask_w)}"
        #     # assert self.target_token_resolution == (mask_h, mask_w), f"target_token_resolution {self.target_token_resolution} should match mask resolution {(mask_h, mask_w)}"
        #     # if self.target_token_resolution != self.token_resolution:
        #     #     masks = masks.float()
        #     #     masks = masks.reshape(B, *self.target_token_resolution).unsqueeze(1)
        #     #     masks = F.interpolate(masks, size=self.token_resolution, mode='nearest').squeeze(1).reshape(B, -1)
        if (H, W) != self.img_resolution:
            if masks is not None:
                # debugged: resize_img_w_mask is not good, naive interpolation is better
                # mask_h = mask_w = int(masks.shape[1] ** 0.5)
                # img_masks = masks.reshape(B, mask_h, mask_w, 1).permute(0, 3, 1, 2)
                # img_masks = F.interpolate(img_masks.float(), size=(H, W), mode='nearest')
                # x, _ = resize_img_w_mask(x, img_masks, self.img_resolution)
                # masks = masks.bool()
                # per token resize
                # 1) patchify
                tok_h, tok_w = self.token_resolution
                x = rearrange(x, 'b c (h p1) (w p2) -> (b h w) c p1 p2', h=tok_h, w=tok_w)
                # 2) interpolate per patch
                x = F.interpolate(x, size=self.patch_size, mode= self.interpolate_mode)
                # 3) unpatchify
                x = rearrange(x, '(b h w) c p1 p2 -> b c (h p1) (w p2)', b=B, h=tok_h, w=tok_w)
                # 4) check mask
                assert masks.shape == (B, tok_h * tok_w)
                masks = masks.bool()
            else:
                x = F.interpolate(x, size=self.img_resolution, mode='bicubic')
        
        out = self.encoder.forward_features(x.to(dtype=dtype), masks)
        f_pred_full = out['x_norm_patchtokens']

        # if self.target_token_resolution != self.token_resolution:
        #     f_pred_full = f_pred_full.reshape(B, self.token_resolution[0], self.token_resolution[1], -1).permute(0, 3, 1, 2)
        #     f_pred_full = F.interpolate(f_pred_full, size=self.target_token_resolution, mode='bilinear')
        #     f_pred_full = f_pred_full.permute(0, 2, 3, 1).reshape(B, -1, self.embed_dim)

        return f_pred_full.to(dtype=original_dtype)
    

class ibotEncoder(nn.Module):
    pass


def ijepa_huge_224_14(**kwargs):
    return ijepaEncoder(name='ijepa_huge_224_14', **kwargs)

def ijepa_huge_448_16(**kwargs):
    return ijepaEncoder(name='ijepa_huge_448_16', **kwargs)

def ijepa_giant_224_16(**kwargs):
    return ijepaEncoder(name='ijepa_giant_224_16', **kwargs)

def dinov2_vitg14_reg(**kwargs):
    return dinov2Encoder( name = 'dinov2_vitg14_reg', **kwargs)
