from functools import partial

import numpy as np
from tqdm import tqdm
import scipy.stats as stats
import math
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from torchvision.utils import save_image
from timm.models.vision_transformer import Block

from models.diffloss import DiffLoss

from .mar import MAR

def mask_by_order(mask_len, order, bsz, seq_len):
    masking = torch.zeros(bsz, seq_len).cuda()
    masking = torch.scatter(masking, dim=-1, index=order[:, :mask_len.long()], src=torch.ones(bsz, seq_len).cuda()).bool()
    return masking

class MAR_SSL(MAR):
    def __init__(self, 
                 ssl_feat_embed_dim,
                 ssl_feat_proj_dim = None,
                 ssl_feat_proj_depth = 1,
                 ssl_feat_cond_method = "concat",
                 **kwargs):
        super().__init__(**kwargs)
        # configs
        if ssl_feat_cond_method == "residual":
            ssl_feat_proj_dim = kwargs['encoder_embed_dim']
        if ssl_feat_proj_depth == 0:
            ssl_feat_proj_dim = ssl_feat_embed_dim
        
        self.ssl_feat_cond_method = ssl_feat_cond_method
        self.ssl_feat_proj_dim = ssl_feat_proj_dim

        # ssl feat projection layer
        layer_list = []
        for i in range(ssl_feat_proj_depth):
            if i == ssl_feat_proj_depth - 1 : # last
                layer_list += [nn.Linear(ssl_feat_embed_dim, ssl_feat_proj_dim)]
            else:
                layer_list += [nn.Linear(ssl_feat_embed_dim, ssl_feat_embed_dim), nn.SiLU()]
        self.ssl_feat_proj = nn.Sequential(*layer_list) # empty nn.Sequential is an Identity mapping
        self.ssl_feat_proj.apply(self._init_weights)
        
        # additional embed after conditioning 
        decoder_embed_dim_after_cond = kwargs['decoder_embed_dim']
        if ssl_feat_cond_method == "concat":
            decoder_embed_dim_after_cond += ssl_feat_proj_dim
        self.decoder_embed_after_cond = nn.Linear(decoder_embed_dim_after_cond, kwargs['decoder_embed_dim'], bias=True)
        self.decoder_embed_after_cond.apply(self._init_weights)

    def forward_mae_decoder(self, x, mask, ssl_feat):

        x = self.decoder_embed(x)
        mask_with_buffer = torch.cat([torch.zeros(x.size(0), self.buffer_size, device=x.device), mask], dim=1)

        # pad mask tokens
        mask_tokens = self.mask_token.repeat(mask_with_buffer.shape[0], mask_with_buffer.shape[1], 1).to(x.dtype)
        x_after_pad = mask_tokens.clone()
        x_after_pad[(1 - mask_with_buffer).nonzero(as_tuple=True)] = x.reshape(x.shape[0] * x.shape[1], x.shape[2])

        # decoder position embedding
        x = x_after_pad + self.decoder_pos_embed_learned

        # --- ssl_feat cond ---
        x_buffer, x = x.split([self.buffer_size,self.seq_len], dim=1)
        if self.ssl_feat_cond_method == "concat":
            x = torch.cat([x, ssl_feat], dim=-1)
        elif self.ssl_feat_cond_method == "residual":
            x = x + ssl_feat
        x = self.decoder_embed_after_cond(x)
        x = torch.cat([x_buffer, x], dim=1)
        # ---------------------

        # apply Transformer blocks
        if self.grad_checkpointing and not torch.jit.is_scripting():
            for block in self.decoder_blocks:
                x = checkpoint(block, x)
        else:
            for block in self.decoder_blocks:
                x = block(x)
        x = self.decoder_norm(x)

        x = x[:, self.buffer_size:]
        x = x + self.diffusion_pos_embed_learned
        return x
    
    def forward(self, x, labels, 
                imgs, ssl_encoder):
        ''' 
            x: latent representation
            imgs: unnormalized raw image [0, 1]
        '''

        # class embed
        class_embedding = self.class_emb(labels)

        # patchify and mask (drop) tokens
        x = self.patchify(x)
        gt_latents = x.clone().detach()
        orders = self.sample_orders(bsz=x.size(0))
        mask = self.random_masking(x, orders)

        # --- ssl encoder ---
        ssl_feat = ssl_encoder(imgs, mask)
        ssl_feat = self.ssl_feat_proj(ssl_feat)
        # --------------------
        
        # mae encoder
        x = self.forward_mae_encoder(x, mask, class_embedding)
        
        # mae decoder
        z = self.forward_mae_decoder(x, mask, ssl_feat)

        # diffloss
        loss = self.forward_loss(z=z, target=gt_latents, mask=mask)

        return loss
    
    def sample_tokens(self, bsz, num_iter=64, cfg=1.0, cfg_schedule="linear", labels=None, temperature=1.0, progress=False,
                      ssl_encoder=None, masked_latent_decode_fn= None, debug_tokens= None, ):

        # init and sample generation orders
        mask = torch.ones(bsz, self.seq_len).cuda()
        tokens = torch.zeros(bsz, self.seq_len, self.token_embed_dim).cuda()
        if debug_tokens is not None:
            tokens = debug_tokens
        orders = self.sample_orders(bsz)
        # vae_latent_null = torch.load('models/vae_latent_null.pt').cuda()
        # tokens = vae_latent_null.repeat(bsz, 1, 1,1).permute(0, 2, 3, 1).reshape(bsz, 256, 16).cuda()
        def sample_orders(bsz):
            # generate a batch of random generation orders
            orders = []
            for _ in range(bsz):
                order = np.array(list(range(self.seq_len)))
                # np.random.shuffle(order)
                p = 4
                order = order.reshape(self.seq_h, self.seq_w)
                order = order.reshape(self.seq_h // p, p, self.seq_w // p, p).transpose(0, 2, 1, 3).flatten()
                orders.append(order)
            orders = torch.Tensor(np.array(orders)).cuda().long()
            return orders
        orders = sample_orders(bsz)

        indices = list(range(num_iter))
        if progress:
            indices = tqdm(indices)
        # generate latents
        for step in indices:
            cur_tokens = tokens.clone()

            # --- ssl encoder ----
            imgs = masked_latent_decode_fn( self.unpatchify(tokens), mask) # denormalized [0, 1]
            save_image(imgs, f"debug_imgs/{step}.png")
            ssl_feat = ssl_encoder(imgs, mask)
            ssl_feat = self.ssl_feat_proj(ssl_feat)            
            # --------------------
            
            # class embedding and CFG
            if labels is not None:
                class_embedding = self.class_emb(labels)
            else:
                class_embedding = self.fake_latent.repeat(bsz, 1)
            if not cfg == 1.0:
                tokens = torch.cat([tokens, tokens], dim=0)
                class_embedding = torch.cat([class_embedding, self.fake_latent.repeat(bsz, 1)], dim=0)
                mask = torch.cat([mask, mask], dim=0)
                ssl_feat = torch.cat([ssl_feat, ssl_feat], dim=0)

            # mae encoder
            x = self.forward_mae_encoder(tokens, mask, class_embedding)

            # mae decoder
            z = self.forward_mae_decoder(x, mask, ssl_feat)

            # mask ratio for the next round, following MaskGIT and MAGE.
            mask_ratio = np.cos(math.pi / 2. * (step + 1) / num_iter)
            mask_len = torch.Tensor([np.floor(self.seq_len * mask_ratio)]).cuda()

            # masks out at least one for the next iteration
            mask_len = torch.maximum(torch.Tensor([1]).cuda(),
                                     torch.minimum(torch.sum(mask, dim=-1, keepdims=True) - 1, mask_len))

            # get masking for next iteration and locations to be predicted in this iteration
            mask_next = mask_by_order(mask_len[0], orders, bsz, self.seq_len)
            if step >= num_iter - 1:
                mask_to_pred = mask[:bsz].bool()
            else:
                mask_to_pred = torch.logical_xor(mask[:bsz].bool(), mask_next.bool())
            mask = mask_next
            if not cfg == 1.0:
                mask_to_pred = torch.cat([mask_to_pred, mask_to_pred], dim=0)

            # sample token latents for this step
            z = z[mask_to_pred.nonzero(as_tuple=True)]
            # cfg schedule follow Muse
            if cfg_schedule == "linear":
                cfg_iter = 1 + (cfg - 1) * (self.seq_len - mask_len[0]) / self.seq_len
            elif cfg_schedule == "constant":
                cfg_iter = cfg
            else:
                raise NotImplementedError
            sampled_token_latent = self.diffloss.sample(z, temperature, cfg_iter)
            if not cfg == 1.0:
                sampled_token_latent, _ = sampled_token_latent.chunk(2, dim=0)  # Remove null class samples
                mask_to_pred, _ = mask_to_pred.chunk(2, dim=0)
            
            if step < 55:
                tokens = cur_tokens.clone()
                continue
            cur_tokens[mask_to_pred.nonzero(as_tuple=True)] = sampled_token_latent
            tokens = cur_tokens.clone()

        # unpatchify
        tokens = self.unpatchify(tokens)
        return tokens


def mar_ssl_custom(**kwargs):
    model = MAR_SSL(mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model

def mar_ssl_small(**kwargs):
    model = MAR_SSL(
        encoder_embed_dim=384, encoder_depth=12, encoder_num_heads=6,
        decoder_embed_dim=384, decoder_depth=12, decoder_num_heads=6,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model

def mar_ssl_base(**kwargs):
    model = MAR_SSL(
        encoder_embed_dim=768, encoder_depth=12, encoder_num_heads=12,
        decoder_embed_dim=768, decoder_depth=12, decoder_num_heads=12,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def mar_ssl_large(**kwargs):
    model = MAR_SSL(
        encoder_embed_dim=1024, encoder_depth=16, encoder_num_heads=16,
        decoder_embed_dim=1024, decoder_depth=16, decoder_num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def mar_ssl_huge(**kwargs):
    model = MAR_SSL(
        encoder_embed_dim=1280, encoder_depth=20, encoder_num_heads=16,
        decoder_embed_dim=1280, decoder_depth=20, decoder_num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model
