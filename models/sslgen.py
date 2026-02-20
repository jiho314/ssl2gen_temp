
from logging import config
import math
from einops import rearrange
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

from .denoiser import Denoiser
from .lora import apply_lora_to_vit

from torch.utils.checkpoint import checkpoint
from timm.models.vision_transformer import Block
import numpy as np
from tqdm import tqdm

def set_requires_grad(module: nn.Module, flag: bool):
    for p in module.parameters():
        p.requires_grad = flag

def iter_named_trainable_params(module: nn.Module):
    for n, p in module.named_parameters():
        if p.requires_grad:
            yield n, p


def mask_by_order(mask_len, order, bsz, seq_len, device = 'cpu'):
    masking = torch.zeros(bsz, seq_len, device=device)
    masking = torch.scatter(masking, dim=-1, index=order[:, :mask_len.long()], src=torch.ones(bsz, seq_len).to(device=device)).bool()
    return masking


def get_2d_sincos_pos_embed(embed_dim, grid_size, prefix_tokens=0):
    """
    Generate 2D sinusoidal positional embeddings for image tokens only.

    Args:
        embed_dim: embedding dimension
        grid_size: int, grid height and width (assumes square grid)
        prefix_tokens: number of prefix tokens to prepend with zeros (no pos embed)

    Returns:
        pos_embed: [1, prefix_tokens + grid_size*grid_size, embed_dim]
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # w first for consistency with flatten order
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)  # [H*W, D]

    if prefix_tokens > 0:
        # Prepend zeros for prefix tokens (no positional embedding for them)
        prefix_zeros = np.zeros([prefix_tokens, embed_dim])
        pos_embed = np.concatenate([prefix_zeros, pos_embed], axis=0)

    return pos_embed[np.newaxis, :, :]  # [1, N, D]


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    """
    Generate 2D sinusoidal positional embeddings from a grid.

    Args:
        embed_dim: embedding dimension (must be divisible by 2)
        grid: [2, 1, H, W] position grid

    Returns:
        pos_embed: [H*W, embed_dim]
    """
    assert embed_dim % 2 == 0

    # Use half of dimensions for each coordinate
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # [H*W, D/2]
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # [H*W, D/2]

    pos_embed = np.concatenate([emb_h, emb_w], axis=1)  # [H*W, D]
    return pos_embed


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    Generate 1D sinusoidal positional embeddings from positions.

    Args:
        embed_dim: embedding dimension (output)
        pos: position array of any shape

    Returns:
        emb: [len(pos.flatten()), embed_dim]
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # [D/2]

    pos = pos.flatten()  # [N]
    out = np.outer(pos, omega)  # [N, D/2]

    emb_sin = np.sin(out)  # [N, D/2]
    emb_cos = np.cos(out)  # [N, D/2]

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # [N, D]
    return emb


class SSLGen(nn.Module):
    def __init__(
        self,
        sslenc,
        sslenc_patch_size,
        sslenc_embed_dim,

        decoder_depth = 4,
        decoder_embed_dim = 512,
        decoder_num_heads = 8,
        reg_token_num = 4,
        class_token_num = 4,
        class_drop_prob = 0.1,
        class_num = 1000,
        class_emb_for_sslenc = False,
        grad_checkpointing=False,
        mask_ratio_min = 0.7,
        mask_ratio_std = 0.25,
        
        img_size = 224,
        token_size = 16, # not patch size
        resize_interpolate_mode = 'nearest',

        denoiser_config : dict = {
            'depth': 4,
            'width': 1024,
            'P_std': 0.8,
            'P_mean': 0.8,
            't_eps': 0.05,
        },

        sslenc_training_mode = "freeze", # "full" | "lora" | "freeze"
        lora_r = 8,
        lora_alpha = 16,
        lora_dropout = 0.0,

        denoiser_batch_mul = 1,

        pos_embed_type = "learnable",  # "learnable" | "sinusoidal_2d"
    ):
        super().__init__()
        
        self.sslenc = sslenc
        self.sslenc_patch_size = sslenc_patch_size
        self.img_size = img_size
        self.token_size = token_size
        self.patch_size = img_size // token_size
        self.token_dim = 3 * (self.patch_size **2)
        
        self.seq_len = token_size * token_size
        self.img_size_ssl = token_size * self.sslenc_patch_size
        self.resize_interpolate_mode = resize_interpolate_mode
        
        loc = 1.0
        scale = mask_ratio_std  # <-- change this to change variance
        low, high = mask_ratio_min, 1.0

        a = (low - loc) / scale
        b = (high - loc) / scale
        self.mask_ratio_generator = stats.truncnorm(a, b, loc=loc, scale=scale)

        self.reg_token = nn.Parameter(torch.randn(1, reg_token_num, decoder_embed_dim))
        self.class_token_num = class_token_num
        self.class_emb_for_sslenc = class_emb_for_sslenc
        self.class_emb = nn.Embedding(class_num, decoder_embed_dim)
        if class_emb_for_sslenc:
            self.class_emb_sslenc = nn.Embedding(class_num, sslenc_embed_dim)
            self.fake_latent_sslenc = nn.Parameter(torch.randn(1, sslenc_embed_dim))
            self.class_emb_sslenc_pos_embed = nn.Parameter(torch.zeros(1, class_token_num, sslenc_embed_dim))
        self.fake_latent = nn.Parameter(torch.randn(1, decoder_embed_dim))
        self.class_drop_prob = class_drop_prob
        
        self.decoder_prefix_token_num = class_token_num + reg_token_num
        self.pos_embed_type = pos_embed_type

        if pos_embed_type == "learnable":
            self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.decoder_prefix_token_num + self.seq_len, decoder_embed_dim))
        elif pos_embed_type == "sinusoidal_2d":
            # Fixed 2D sinusoidal positional embeddings
            pos_embed = get_2d_sincos_pos_embed(
                embed_dim=decoder_embed_dim,
                grid_size=token_size,
                prefix_tokens=self.decoder_prefix_token_num
            )
            self.register_buffer('decoder_pos_embed', torch.from_numpy(pos_embed).float())
        else:
            raise ValueError(f"Unknown pos_embed_type: {pos_embed_type}. Use 'learnable' or 'sinusoidal_2d'")

        self.decoder_proj = nn.Linear(sslenc_embed_dim, decoder_embed_dim)
        self.decoder_blocks = nn.ModuleList([
            Block(
                dim=decoder_embed_dim,
                num_heads=decoder_num_heads
            ) for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)

        self.grad_checkpointing = grad_checkpointing

        # self.denoiser_pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, decoder_embed_dim))
        self.denoiser = Denoiser(
            in_channels = self.token_dim,
            c_channels = decoder_embed_dim,
            **denoiser_config
        )
        self.denoiser_batch_mul = denoiser_batch_mul

        self.set_ssl_encoder_mode(sslenc_training_mode, lora_r, lora_alpha, lora_dropout)
        self.initialize_weights()
        
    def initialize_weights(self):
        """Initialize weights for decoder components only. Does not touch sslenc."""
        # Decoder class embedding and tokens
        torch.nn.init.normal_(self.class_emb.weight, std=.02)
        torch.nn.init.normal_(self.fake_latent, std=.02)
        torch.nn.init.normal_(self.reg_token, std=.02)

        # Encoder class embedding (if enabled)
        if self.class_emb_for_sslenc:
            torch.nn.init.normal_(self.class_emb_sslenc.weight, std=.02)
            torch.nn.init.normal_(self.class_emb_sslenc_pos_embed, std=.02)
            torch.nn.init.normal_(self.fake_latent_sslenc, std=.02)

        # Decoder positional embedding
        if self.pos_embed_type == "learnable":
            torch.nn.init.normal_(self.decoder_pos_embed, std=.02)

        # Initialize decoder blocks (Linear and LayerNorm), skip sslenc
        for name, module in self.named_modules():
            if name.startswith('sslenc'):
                continue
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
                if module.weight is not None:
                    nn.init.constant_(module.weight, 1.0)

    def set_ssl_encoder_mode(self, mode: str,
                             lora_r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.0,
                             lora_targets=("qkv", "proj", "fc1", "fc2")):
        """
        mode: "freeze" | "full" | "lora"
        """
        mode = mode.lower()
        if mode not in {"freeze", "full", "lora"}:
            raise ValueError(f"Unknown mode: {mode}")

        if mode == "full":
            set_requires_grad(self.sslenc, True)

        elif mode == "lora":
            # freeze encoder
            set_requires_grad(self.sslenc, False)
            # inject LoRA into selected Linear layers
            apply_lora_to_vit(self.sslenc, target_linear_names=lora_targets,
                              r=lora_r, alpha=lora_alpha, dropout=lora_dropout)
            # ensure LoRA params are trainable (base weights remain frozen)
            for n, p in self.sslenc.named_parameters():
                if "lora_A" in n or "lora_B" in n:
                    p.requires_grad = True
        else:            
            set_requires_grad(self.sslenc, False)

    def sslenc_forward(self, x, masks = None, cls_tok=None):
        raise NotImplementedError()

    def patchify(self, x):
        bsz, c, h, w = x.shape # c == 3
        p = self.patch_size
        h_, w_ = h // p, w // p

        x = x.reshape(bsz, c, h_, p, w_, p)
        x = torch.einsum('nchpwq->nhwcpq', x)
        x = x.reshape(bsz, h_ * w_, c * p ** 2)
        return x  # [n, l, d]

    def unpatchify(self, x):
        bsz = x.shape[0]
        p = self.patch_size
        c = self.token_dim // (p ** 2) # c == 3
        h_, w_ = self.token_size, self.token_size 

        x = x.reshape(bsz, h_, w_, c, p, p)
        x = torch.einsum('nhwcpq->nchpwq', x)
        x = x.reshape(bsz, c, h_ * p, w_ * p)
        return x  # [n, c, h, w]

    def sample_orders(self, bsz, device='cpu'):
        # generate a batch of random generation orders
        orders = []
        for _ in range(bsz):
            order = np.array(list(range(self.seq_len)))
            np.random.shuffle(order)
            orders.append(order)
        orders = torch.Tensor(np.array(orders)).to(device=device, dtype=torch.long)
        return orders

    def random_masking(self, bsz, seq_len, orders, device='cpu'):
        # generate token mask
        # bsz, seq_len, embed_dim = x.shape
        mask_rate = self.mask_ratio_generator.rvs(1)[0]
        num_masked_tokens = int(np.ceil(seq_len * mask_rate))
        mask = torch.zeros(bsz, seq_len, device=device)
        mask = torch.scatter(mask, dim=-1, index=orders[:, :num_masked_tokens],
                             src=torch.ones(bsz, seq_len, device=device))
        return mask
    
    def decoder_forward(self, x, cls_tok):
        b = x.size(0)
        # Note: class dropping is handled in forward(), not here
        # to ensure synchronized dropping between encoder and decoder

        reg = self.reg_token.expand(b, -1, -1)
        cls_tok = cls_tok.unsqueeze(1).expand(-1, self.class_token_num, -1)
        reg = torch.cat((cls_tok, reg), dim=1)
        
        x = self.decoder_proj(x)
        x = torch.cat((reg, x), dim=1)
        x = x + self.decoder_pos_embed.clone().expand(b, -1, -1)
        
        if self.grad_checkpointing and not torch.jit.is_scripting():
            for block in self.decoder_blocks:
                x = checkpoint(block, x)
        else:
            for block in self.decoder_blocks:
                x = block(x)
        x = self.decoder_norm(x)
        x = x[:, self.decoder_prefix_token_num:]
        # x = x + self.denoiser_pos_embed.expand(b, -1, -1)
        return x

    def forward(self, x, classes):        
        b = x.size(0)
        orders = self.sample_orders(bsz=b, device=x.device)
        mask = self.random_masking(bsz=b, seq_len=self.seq_len, orders=orders, device=x.device)
        
        # gt token
        x_gt = self.patchify(x)
        x_gt = x_gt.clone().detach()

        x = self.resize_image_gen_to_sslenc(x)
        # class cond
        cls_tok = self.class_emb(classes)
        if self.training:
            drop_label_mask = torch.rand(b, device = x.device) < self.class_drop_prob
            drop_label_mask = drop_label_mask.unsqueeze(-1).to(dtype=x.dtype)
            cls_tok = drop_label_mask * self.fake_latent + (1 - drop_label_mask) * cls_tok
            
        if self.class_emb_for_sslenc:
            cls_tok_sslenc = self.class_emb_sslenc(classes)
            if self.training:
                cls_tok_sslenc = drop_label_mask * self.fake_latent_sslenc + (1 - drop_label_mask) * cls_tok_sslenc
            cls_tok_sslenc = cls_tok_sslenc.unsqueeze(1).expand(-1, self.class_token_num, -1)
            cls_tok_sslenc = cls_tok_sslenc + self.class_emb_sslenc_pos_embed.clone().expand(b, -1, -1)
        else:
            cls_tok_sslenc = None

        x = self.sslenc_forward(x, mask, cls_tok_sslenc) # B C H W -> B N D
        c = self.decoder_forward(x, cls_tok)  # B N D
        
        c = c.flatten(0, 1)  # (B*N) D
        x_gt = x_gt.flatten(0, 1)  # (B*N) D
        mask = mask.flatten(0, 1)  # (B*N)
        
        c = c.repeat(self.denoiser_batch_mul, 1)
        x_gt = x_gt.repeat(self.denoiser_batch_mul, 1)
        mask = mask.repeat(self.denoiser_batch_mul)

        loss = self.denoiser(
            c=c,
            target=x_gt,
            mask=mask
        )

        return loss
    
    def resize_image_per_patch(self, x, patch_size, target_patch_size, interpolate_mode='nearest', ):
        b = x.size(0)
        tok_h = x.size(2) // patch_size
        tok_w = x.size(3) // patch_size
        x = rearrange(x, 'b c (h p1) (w p2) -> (b h w) c p1 p2', p1=patch_size, p2=patch_size)
        # 2) interpolate per patch
        x = F.interpolate(x, size=target_patch_size, mode=interpolate_mode)
        # 3) unpatchify
        x = rearrange(x, '(b h w) c p1 p2 -> b c (h p1) (w p2)', b=b, h=tok_h, w=tok_w)
        return x
    
    def resize_image_gen_to_sslenc(self, x ):
        if self.img_size == self.img_size_ssl:
            return x
        x = self.resize_image_per_patch(x, self.patch_size, self.sslenc_patch_size, self.resize_interpolate_mode)
        return x
    
    def sample_debug(self,
        bsz=1,
        num_iter=64,
        denoiser_step=50,
        cfg_scale=1.0,
        cfg_schedule="linear",
        classes=None,
        denoiser_sampler="euler",
        temperature=1.0,
        progress=False,
        save_every=1,  # Save every N iterations
        save_iters=None,  # Specific iterations to save, e.g., range(55, 64) or [0, 10, 20, 55, 56, ...]
        save_last_n=None,  # Save last N iterations (e.g., save_last_n=10 saves iters 54-63)
    ):
        """
        Debug version of sample that returns intermediate states for visualization.

        Args:
            save_every: Save every N iterations (default: 1 = save all)
            save_iters: List/range of specific iterations to save (overrides save_every)
            save_last_n: Save the last N iterations (overrides save_every)

        Returns:
            final_image: [B, C, H, W] final generated image
            intermediates: List of dicts containing per-iteration info
        """
        # Determine which iterations to save
        if save_iters is not None:
            iters_to_save = set(save_iters)
        elif save_last_n is not None:
            iters_to_save = set(range(num_iter - save_last_n, num_iter))
        else:
            iters_to_save = None  # Will use save_every logic
        device = self.fake_latent.device

        mask = torch.ones(bsz, self.seq_len, device=device)
        tokens = torch.zeros(bsz, self.seq_len, self.token_dim, device=device)
        orders = self.sample_orders(bsz, device=device)

        indices = list(range(num_iter))
        if progress:
            indices = tqdm(indices)

        intermediates = []

        # Save initial state (iter -1)
        intermediates.append({
            'iter': -1,
            'image': self.unpatchify(tokens.clone()).cpu(),
            'mask': mask.clone().cpu(),  # 1 = not yet generated
            'newly_generated_mask': torch.zeros_like(mask).cpu(),
            'num_generated': 0,
            'orders': orders.clone().cpu(),
        })

        for step in indices:
            cur_tokens = tokens.clone()
            prev_mask = mask.clone()

            # class embedding and CFG
            if classes is not None:
                cls_tok = self.class_emb(classes)
            else:
                cls_tok = self.fake_latent.repeat(bsz, 1)

            if not cfg_scale == 1.0:
                tokens_for_enc = torch.cat([tokens, tokens], dim=0)
                cls_tok_for_enc = torch.cat([cls_tok, self.fake_latent.repeat(bsz, 1)], dim=0)
                mask_for_enc = torch.cat([mask, mask], dim=0)
            else:
                tokens_for_enc = tokens
                cls_tok_for_enc = cls_tok
                mask_for_enc = mask

            # Encoder class token (if enabled)
            if self.class_emb_for_sslenc:
                if classes is not None:
                    cls_tok_sslenc = self.class_emb_sslenc(classes)
                else:
                    cls_tok_sslenc = self.fake_latent_sslenc.repeat(bsz, 1)
                if not cfg_scale == 1.0:
                    cls_tok_sslenc = torch.cat([cls_tok_sslenc, self.fake_latent_sslenc.repeat(bsz, 1)], dim=0)
                cls_tok_sslenc = cls_tok_sslenc.unsqueeze(1).expand(-1, self.class_token_num, -1)
                cls_tok_sslenc = cls_tok_sslenc + self.class_emb_sslenc_pos_embed.clone().expand(cls_tok_sslenc.size(0), -1, -1)
            else:
                cls_tok_sslenc = None

            img = self.unpatchify(tokens_for_enc)
            img = self.resize_image_gen_to_sslenc(img)
            enc_tokens = self.sslenc_forward(img, mask_for_enc, cls_tok_sslenc)
            c = self.decoder_forward(enc_tokens, cls_tok_for_enc)

            # mask ratio for the next round
            mask_ratio = np.cos(math.pi / 2. * (step + 1) / num_iter)
            mask_len = torch.Tensor([np.floor(self.seq_len * mask_ratio)]).to(device=device)

            mask_len = torch.maximum(torch.Tensor([1]).to(device=device),
                                     torch.minimum(torch.sum(mask, dim=-1, keepdims=True) - 1, mask_len))

            mask_next = mask_by_order(mask_len[0], orders, bsz, self.seq_len, device=device)

            if step >= num_iter - 1:
                mask_to_pred = mask[:bsz].bool()
            else:
                mask_to_pred = torch.logical_xor(mask[:bsz].bool(), mask_next.bool())

            if not cfg_scale == 1.0:
                mask_to_pred_for_c = torch.cat([mask_to_pred, mask_to_pred], dim=0)
                c_masked = c[mask_to_pred_for_c.nonzero(as_tuple=True)]
            else:
                c_masked = c[mask_to_pred.nonzero(as_tuple=True)]

            # cfg schedule
            if cfg_schedule == "linear":
                cfg_iter = 1 + (cfg_scale - 1) * (self.seq_len - mask_len[0]) / self.seq_len
            elif cfg_schedule == "constant":
                cfg_iter = cfg_scale
            else:
                raise NotImplementedError

            sampled_token_latent = self.denoiser.sample(c_masked, denoiser_step, cfg_iter, denoiser_sampler)

            if not cfg_scale == 1.0:
                # Only take first half (non-null class)
                sampled_token_latent = sampled_token_latent[:mask_to_pred.sum()]

            cur_tokens[mask_to_pred.nonzero(as_tuple=True)] = sampled_token_latent
            tokens = cur_tokens.clone()
            mask = mask_next

            # Save intermediate state
            should_save = False
            if iters_to_save is not None:
                should_save = step in iters_to_save
            else:
                should_save = (step + 1) % save_every == 0 or step == num_iter - 1

            if should_save:
                num_generated = int(torch.sum(~mask[:bsz].bool()).item())
                newly_generated = torch.logical_and(prev_mask[:bsz].bool(), ~mask[:bsz].bool())

                intermediates.append({
                    'iter': step,
                    'image': self.unpatchify(tokens.clone()).cpu(),
                    'mask': mask[:bsz].clone().cpu(),
                    'newly_generated_mask': newly_generated.float().cpu(),
                    'num_generated': num_generated,
                    'num_new_this_iter': int(newly_generated.sum().item()),
                })

        final_image = self.unpatchify(tokens)
        return final_image, intermediates

    def sample(self, 
        bsz, 
        num_iter=64, 
        denoiser_step=50, 
        cfg_scale=1.0, 
        cfg_schedule="linear", 
        classes=None,
        denoiser_sampler = "euler",
        temperature=1.0, progress=False
    ):
        device = self.fake_latent.device

        mask = torch.ones(bsz, self.seq_len, device=device)
        tokens = torch.zeros(bsz, self.seq_len, self.token_dim, device=device)
        orders = self.sample_orders(bsz, device=device)

        indices = list(range(num_iter))
        if progress:
            indices = tqdm(indices)

        # generate latents
        for step in indices:
            cur_tokens = tokens.clone()

            # class embedding and CFG
            if classes is not None:
                cls_tok = self.class_emb(classes)
            else:
                cls_tok = self.fake_latent.repeat(bsz, 1)
            if not cfg_scale == 1.0:
                tokens = torch.cat([tokens, tokens], dim=0)
                cls_tok = torch.cat([cls_tok, self.fake_latent.repeat(bsz, 1)], dim=0)
                mask = torch.cat([mask, mask], dim=0)

            if self.class_emb_for_sslenc:
                if classes is not None:
                    cls_tok_sslenc = self.class_emb_sslenc(classes)
                else:
                    cls_tok_sslenc = self.fake_latent_sslenc.repeat(bsz, 1)
                if not cfg_scale == 1.0:
                    cls_tok_sslenc = torch.cat([cls_tok_sslenc, self.fake_latent_sslenc.repeat(bsz, 1)], dim=0)
                cls_tok_sslenc = cls_tok_sslenc.unsqueeze(1).expand(-1, self.class_token_num, -1)
                cls_tok_sslenc = cls_tok_sslenc + self.class_emb_sslenc_pos_embed.clone().expand(cls_tok_sslenc.size(0), -1, -1)
            else:
                cls_tok_sslenc = None
                
            img = self.unpatchify(tokens) # to image space for ssl encoder
            img = self.resize_image_gen_to_sslenc(img) # resize gen image to ssl encoder image size
            tokens = self.sslenc_forward(img, mask, cls_tok_sslenc)
            c = self.decoder_forward(tokens, cls_tok)

            # mask ratio for the next round, following MaskGIT and MAGE.
            mask_ratio = np.cos(math.pi / 2. * (step + 1) / num_iter)
            mask_len = torch.Tensor([np.floor(self.seq_len * mask_ratio)]).to(device=device)

            # masks out at least one for the next iteration
            mask_len = torch.maximum(torch.Tensor([1]).to(device=device),
                                     torch.minimum(torch.sum(mask, dim=-1, keepdims=True) - 1, mask_len))

            # get masking for next iteration and locations to be predicted in this iteration
            mask_next = mask_by_order(mask_len[0], orders, bsz, self.seq_len, device=device)
            if step >= num_iter - 1:
                mask_to_pred = mask[:bsz].bool()
            else:
                mask_to_pred = torch.logical_xor(mask[:bsz].bool(), mask_next.bool())
            mask = mask_next
            if not cfg_scale == 1.0:
                mask_to_pred = torch.cat([mask_to_pred, mask_to_pred], dim=0)

            # sample token latents for this step
            c = c[mask_to_pred.nonzero(as_tuple=True)]

            # cfg schedule follow Muse
            if cfg_schedule == "linear":
                cfg_iter = 1 + (cfg_scale - 1) * (self.seq_len - mask_len[0]) / self.seq_len
            elif cfg_schedule == "constant":
                cfg_iter = cfg_scale
            else:
                raise NotImplementedError
            sampled_token_latent = self.denoiser.sample(c, denoiser_step, cfg_iter, denoiser_sampler )
            if not cfg_scale == 1.0:
                # sampled_token_latent, _ = sampled_token_latent.chunk(2, dim=0)  # Remove null class samples
                mask_to_pred, _ = mask_to_pred.chunk(2, dim=0)

            cur_tokens[mask_to_pred.nonzero(as_tuple=True)] = sampled_token_latent
            tokens = cur_tokens.clone()

        # unpatchify
        tokens = self.unpatchify(tokens)
        return tokens
    


class DinoGen(SSLGen):
    def __init__(
        self,
        dino_model = "dinov2_vitg14_reg",
        learn_mask_token = False,
        pretrained = True,
        **kwargs
    ):
        dino = torch.hub.load('facebookresearch/dinov2', dino_model, pretrained=pretrained)
        super().__init__(
            sslenc = dino,
            sslenc_patch_size = dino.patch_embed.patch_size[0],
            sslenc_embed_dim = dino.embed_dim,
            **kwargs
        )
        self.learn_mask_token = learn_mask_token
        if self.learn_mask_token:
            self.sslenc.mask_token.requires_grad = True
    
    def sslenc_forward(self, x, masks = None, cls_tok = None):

        sslenc = self.sslenc
        masks = masks.bool()
        # prepare_tokens_with_masks
        B, nc, w, h = x.shape
        x = sslenc.patch_embed(x)
        if masks is not None:
            x = torch.where(masks.unsqueeze(-1), sslenc.mask_token.to(x.dtype).unsqueeze(0), x)

        x = torch.cat((sslenc.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = x + sslenc.interpolate_pos_encoding(x, w, h)

        if sslenc.register_tokens is not None:
            x = torch.cat(
                (
                    x[:, :1],
                    sslenc.register_tokens.expand(x.shape[0], -1, -1),
                    x[:, 1:],
                ),
                dim=1,
            )     

        # forward 
        if cls_tok is not None:
            cls_tok_num = cls_tok.size(1)
            x = torch.cat((cls_tok, x), dim=1)
        for blk in sslenc.blocks:
            x = blk(x)

        if cls_tok is not None:
            x = x[:, cls_tok_num:]
        x_norm = sslenc.norm(x)
        x_norm_patchtokens = x_norm[:, sslenc.num_register_tokens + 1 :]
        return x_norm_patchtokens

        # return {
        #     "x_norm_clstoken": x_norm[:, 0],
        #     "x_norm_regtokens": x_norm[:, 1 : self.num_register_tokens + 1],
        #     "x_norm_patchtokens": x_norm[:, self.num_register_tokens + 1 :],
        #     "x_prenorm": x,
        #     "masks": masks,
        # }


if __name__ == "__main__":
    import torch
    from models.sslgen import DinoGen
    model = DinoGen()
    model = model.cuda()
    x = torch.randn(2, 3, 224, 224).cuda()
    classes = torch.randint(0, 1000, (2,)).cuda()
    loss = model(x, classes)
    out = model.sample(bsz=2, num_iter=8, classes=classes, progress=True)
    import pdb ; pdb.set_trace()