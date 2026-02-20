import math
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .sslgen import SSLGen, mask_by_order


class SSLGenNew(SSLGen):
    """
    SSLGen with optional encoder class conditioning.

    Adds:
    - enc_class_emb: Optional class embedding for SSL encoder (independent from decoder class_emb)
    - enc_class_fake: Fake/null token for encoder CFG
    - enc_class_pos_embed: Positional embedding for encoder class tokens

    Note: class_drop_prob is shared for both encoder and decoder class token dropout.
    """
    def __init__(
        self,
        sslenc,
        sslenc_patch_size,
        sslenc_embed_dim,
        # Encoder class token (optional)
        use_enc_class_emb=True,
        enc_class_token_num=1,
        **kwargs
    ):
        super().__init__(
            sslenc=sslenc,
            sslenc_patch_size=sslenc_patch_size,
            sslenc_embed_dim=sslenc_embed_dim,
            **kwargs
        )

        self.use_enc_class_emb = use_enc_class_emb
        self.enc_class_token_num = enc_class_token_num

        if use_enc_class_emb:
            num_classes = self.class_emb.num_embeddings
            self.enc_class_emb = nn.Embedding(num_classes, sslenc_embed_dim)
            self.enc_class_fake = nn.Parameter(torch.randn(1, sslenc_embed_dim))
            self.enc_class_pos_embed = nn.Parameter(torch.zeros(1, enc_class_token_num, sslenc_embed_dim))
        else:
            self.enc_class_emb = None
            self.enc_class_fake = None
            self.enc_class_pos_embed = None

    def get_enc_class_token(self, classes, training=True):
        """
        Get encoder class token embedding with optional dropout.

        Args:
            classes: Class indices [B]
            training: Whether in training mode

        Returns:
            enc_cls_tok: [B, enc_class_token_num, D] or None if not using encoder class emb
        """
        if not self.use_enc_class_emb:
            return None

        b = classes.size(0)
        enc_cls_tok = self.enc_class_emb(classes)  # [B, D]

        if training:
            # Use same class_drop_prob as decoder
            drop_mask = torch.rand(b, device=classes.device) < self.class_drop_prob
            drop_mask = drop_mask.unsqueeze(-1).to(dtype=enc_cls_tok.dtype)
            enc_cls_tok = drop_mask * self.enc_class_fake + (1 - drop_mask) * enc_cls_tok

        # Expand to [B, enc_class_token_num, D]
        enc_cls_tok = enc_cls_tok.unsqueeze(1).expand(-1, self.enc_class_token_num, -1)
        return enc_cls_tok

    def get_enc_class_token_null(self, bsz):
        """Get null/fake encoder class token for CFG."""
        if not self.use_enc_class_emb:
            return None
        return self.enc_class_fake.unsqueeze(0).expand(bsz, self.enc_class_token_num, -1)

    def sslenc_forward(self, x, masks=None, enc_cls_tok=None):
        """Override in subclass to inject enc_cls_tok into encoder."""
        raise NotImplementedError()

    def forward(self, x, classes):
        b = x.size(0)
        orders = self.sample_orders(bsz=b, device=x.device)
        mask = self.random_masking(bsz=b, seq_len=self.seq_len, orders=orders, device=x.device)

        # gt token
        x_gt = self.patchify(x)
        x_gt = x_gt.clone().detach()

        # Encoder class token (optional)
        enc_cls_tok = self.get_enc_class_token(classes, training=self.training)

        x = self.resize_image_gen_to_sslenc(x)
        x = self.sslenc_forward(x, mask, enc_cls_tok=enc_cls_tok)

        # Decoder class embedding (always used)
        cls_tok = self.class_emb(classes)
        c = self.decoder_forward(x, cls_tok)

        c = c.flatten(0, 1)
        x_gt = x_gt.flatten(0, 1)
        mask = mask.flatten(0, 1)

        c = c.repeat(self.denoiser_batch_mul, 1)
        x_gt = x_gt.repeat(self.denoiser_batch_mul, 1)
        mask = mask.repeat(self.denoiser_batch_mul)

        loss = self.denoiser(
            c=c,
            target=x_gt,
            mask=mask
        )

        return loss

    def sample(self,
        bsz,
        num_iter=64,
        denoiser_step=50,
        cfg_scale=1.0,
        cfg_schedule="linear",
        classes=None,
        denoiser_sampler="euler",
        temperature=1.0,
        progress=False
    ):
        device = self.fake_latent.device

        mask = torch.ones(bsz, self.seq_len, device=device)
        tokens = torch.zeros(bsz, self.seq_len, self.token_dim, device=device)
        orders = self.sample_orders(bsz, device=device)

        indices = list(range(num_iter))
        if progress:
            indices = tqdm(indices)

        for step in indices:
            cur_tokens = tokens.clone()

            # Encoder and decoder class tokens
            if classes is not None:
                enc_cls_tok = self.get_enc_class_token(classes, training=False)
                cls_tok = self.class_emb(classes)
            else:
                enc_cls_tok = self.get_enc_class_token_null(bsz)
                cls_tok = self.fake_latent.repeat(bsz, 1)

            if not cfg_scale == 1.0:
                tokens = torch.cat([tokens, tokens], dim=0)
                # Encoder: conditional + unconditional
                if enc_cls_tok is not None:
                    enc_cls_tok_null = self.get_enc_class_token_null(bsz)
                    enc_cls_tok = torch.cat([enc_cls_tok, enc_cls_tok_null], dim=0)
                # Decoder: conditional + unconditional
                cls_tok = torch.cat([cls_tok, self.fake_latent.repeat(bsz, 1)], dim=0)
                mask = torch.cat([mask, mask], dim=0)

            img = self.unpatchify(tokens)
            img = self.resize_image_gen_to_sslenc(img)
            tokens = self.sslenc_forward(img, mask, enc_cls_tok=enc_cls_tok)
            c = self.decoder_forward(tokens, cls_tok)

            mask_ratio = np.cos(math.pi / 2. * (step + 1) / num_iter)
            mask_len = torch.Tensor([np.floor(self.seq_len * mask_ratio)]).to(device=device)

            mask_len = torch.maximum(torch.Tensor([1]).to(device=device),
                                     torch.minimum(torch.sum(mask, dim=-1, keepdims=True) - 1, mask_len))

            mask_next = mask_by_order(mask_len[0], orders, bsz, self.seq_len, device=device)
            if step >= num_iter - 1:
                mask_to_pred = mask[:bsz].bool()
            else:
                mask_to_pred = torch.logical_xor(mask[:bsz].bool(), mask_next.bool())
            mask = mask_next
            if not cfg_scale == 1.0:
                mask_to_pred = torch.cat([mask_to_pred, mask_to_pred], dim=0)

            c = c[mask_to_pred.nonzero(as_tuple=True)]

            if cfg_schedule == "linear":
                cfg_iter = 1 + (cfg_scale - 1) * (self.seq_len - mask_len[0]) / self.seq_len
            elif cfg_schedule == "constant":
                cfg_iter = cfg_scale
            else:
                raise NotImplementedError

            sampled_token_latent = self.denoiser.sample(c, denoiser_step, cfg_iter, denoiser_sampler)
            if not cfg_scale == 1.0:
                mask_to_pred, _ = mask_to_pred.chunk(2, dim=0)

            cur_tokens[mask_to_pred.nonzero(as_tuple=True)] = sampled_token_latent
            tokens = cur_tokens.clone()

        tokens = self.unpatchify(tokens)
        return tokens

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
        save_every=1,
        save_iters=None,
        save_last_n=None,
    ):
        if save_iters is not None:
            iters_to_save = set(save_iters)
        elif save_last_n is not None:
            iters_to_save = set(range(num_iter - save_last_n, num_iter))
        else:
            iters_to_save = None

        device = self.fake_latent.device

        mask = torch.ones(bsz, self.seq_len, device=device)
        tokens = torch.zeros(bsz, self.seq_len, self.token_dim, device=device)
        orders = self.sample_orders(bsz, device=device)

        indices = list(range(num_iter))
        if progress:
            indices = tqdm(indices)

        intermediates = []
        intermediates.append({
            'iter': -1,
            'image': self.unpatchify(tokens.clone()).cpu(),
            'mask': mask.clone().cpu(),
            'newly_generated_mask': torch.zeros_like(mask).cpu(),
            'num_generated': 0,
            'orders': orders.clone().cpu(),
        })

        for step in indices:
            cur_tokens = tokens.clone()
            prev_mask = mask.clone()

            if classes is not None:
                enc_cls_tok = self.get_enc_class_token(classes, training=False)
                cls_tok = self.class_emb(classes)
            else:
                enc_cls_tok = self.get_enc_class_token_null(bsz)
                cls_tok = self.fake_latent.repeat(bsz, 1)

            if not cfg_scale == 1.0:
                tokens_for_enc = torch.cat([tokens, tokens], dim=0)
                if enc_cls_tok is not None:
                    enc_cls_tok_null = self.get_enc_class_token_null(bsz)
                    enc_cls_tok_for_enc = torch.cat([enc_cls_tok, enc_cls_tok_null], dim=0)
                else:
                    enc_cls_tok_for_enc = None
                cls_tok_for_enc = torch.cat([cls_tok, self.fake_latent.repeat(bsz, 1)], dim=0)
                mask_for_enc = torch.cat([mask, mask], dim=0)
            else:
                tokens_for_enc = tokens
                enc_cls_tok_for_enc = enc_cls_tok
                cls_tok_for_enc = cls_tok
                mask_for_enc = mask

            img = self.unpatchify(tokens_for_enc)
            img = self.resize_image_gen_to_sslenc(img)
            enc_tokens = self.sslenc_forward(img, mask_for_enc, enc_cls_tok=enc_cls_tok_for_enc)
            c = self.decoder_forward(enc_tokens, cls_tok_for_enc)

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

            if cfg_schedule == "linear":
                cfg_iter = 1 + (cfg_scale - 1) * (self.seq_len - mask_len[0]) / self.seq_len
            elif cfg_schedule == "constant":
                cfg_iter = cfg_scale
            else:
                raise NotImplementedError

            sampled_token_latent = self.denoiser.sample(c_masked, denoiser_step, cfg_iter, denoiser_sampler)

            if not cfg_scale == 1.0:
                sampled_token_latent = sampled_token_latent[:mask_to_pred.sum()]

            cur_tokens[mask_to_pred.nonzero(as_tuple=True)] = sampled_token_latent
            tokens = cur_tokens.clone()
            mask = mask_next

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


class DinoGenNew(SSLGenNew):
    """
    DinoGen with optional learnable class tokens injected into DINOv2 encoder.

    Inherits from SSLGenNew:
    - enc_class_emb: Optional class embedding for encoder
    - class_emb: Class embedding for decoder (from SSLGen)
    """
    def __init__(
        self,
        dino_model="dinov2_vitg14_reg",
        learn_mask_token=False,
        pretrained=True,
        **kwargs
    ):
        dino = torch.hub.load('facebookresearch/dinov2', dino_model, pretrained=pretrained)
        super().__init__(
            sslenc=dino,
            sslenc_patch_size=dino.patch_embed.patch_size[0],
            sslenc_embed_dim=dino.embed_dim,
            **kwargs
        )
        self.learn_mask_token = learn_mask_token
        if self.learn_mask_token:
            self.sslenc.mask_token.requires_grad = True

    def sslenc_forward(self, x, masks=None, enc_cls_tok=None):
        """
        Forward pass through DINOv2 with optional class token injection.

        Sequence: [cls_token, enc_cls_tokens (optional), register_tokens, patch_tokens]

        Args:
            x: Input image [B, C, H, W]
            masks: Mask for masked positions [B, N]
            enc_cls_tok: Encoder class token [B, num_tokens, D] or None

        Returns:
            features: Patch token features [B, N, D]
        """
        enc = self.sslenc
        B, nc, w, h = x.shape

        # Patch embedding
        x = enc.patch_embed(x)

        # Apply masking if provided
        if masks is not None:
            x = torch.where(masks.bool().unsqueeze(-1), enc.mask_token.to(x.dtype).unsqueeze(0), x)

        # Add cls token
        cls_tokens = enc.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # Add positional embedding to cls + patches
        x = x + enc.interpolate_pos_encoding(x, w, h)

        # Track prefix token count (starts with cls_token)
        num_prefix = 1

        # Inject encoder class tokens with their own positional embedding (if enabled)
        if enc_cls_tok is not None:
            enc_cls_tok = enc_cls_tok + self.enc_class_pos_embed
            prefix_tokens = x[:, :num_prefix]
            patch_tokens = x[:, num_prefix:]
            x = torch.cat([prefix_tokens, enc_cls_tok, patch_tokens], dim=1)
            num_prefix += enc_cls_tok.size(1)

        # Add register tokens (original DINOv2 registers, no pos embed)
        if enc.register_tokens is not None:
            prefix_tokens = x[:, :num_prefix]
            patch_tokens = x[:, num_prefix:]
            register_tokens = enc.register_tokens.expand(B, -1, -1)
            x = torch.cat([prefix_tokens, register_tokens, patch_tokens], dim=1)
            num_prefix += enc.num_register_tokens

        # Forward through transformer blocks
        if enc.chunked_blocks:
            for block_chunk in enc.blocks:
                x = block_chunk(x)
        else:
            for blk in enc.blocks:
                x = blk(x)

        x = enc.norm(x)

        # Extract patch tokens only (skip all prefix tokens)
        return x[:, num_prefix:]


if __name__ == "__main__":
    # Test with encoder class embedding
    model = DinoGenNew(
        use_enc_class_emb=True,
        enc_class_token_num=1,
        class_drop_prob=0.1,  # shared for both encoder and decoder
    )
    model = model.cuda()

    x = torch.randn(2, 3, 224, 224).cuda()
    classes = torch.randint(0, 1000, (2,)).cuda()

    loss = model(x, classes)
    print(f"Loss (with enc_class_emb): {loss.item()}")

    # Test without encoder class embedding
    model_no_enc = DinoGenNew(
        use_enc_class_emb=False,
    )
    model_no_enc = model_no_enc.cuda()

    loss_no_enc = model_no_enc(x, classes)
    print(f"Loss (without enc_class_emb): {loss_no_enc.item()}")

    out = model.sample(bsz=2, num_iter=8, classes=classes, progress=True)
    print(f"Output shape: {out.shape}")
