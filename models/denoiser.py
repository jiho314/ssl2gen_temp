import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import math
    
class Denoiser(nn.Module):
    def __init__(
        self,
        in_channels,
        c_channels,
        
        depth,
        width,          
        P_std = 0.8,
        P_mean = 0.8,
        cfg_interval=(0.0, 1.0),
        t_eps=0.05,
        noise_scale=1.0,
        grad_checkpointing=False
    ):
        super(Denoiser, self).__init__()
        self.in_channels = in_channels
        self.net = SimpleMLPAdaLN(
            in_channels=in_channels,
            model_channels=width,
            out_channels=in_channels,  # for vlb loss
            c_channels=c_channels,
            num_res_blocks=depth,
            grad_checkpointing=grad_checkpointing
        )

        self.P_std = P_std
        self.P_mean = P_mean
        self.t_eps = t_eps
        self.noise_scale = noise_scale
        self.cfg_interval = cfg_interval

    def sample_t(self, n: int, device=None):
        z = torch.randn(n, device=device) * self.P_std + self.P_mean
        return torch.sigmoid(z)
        
    def forward(self, c, target, mask=None):
        # t = torch.randint(0, self.train_diffusion.num_timesteps, (target.shape[0],), device=target.device)
        t = self.sample_t(target.size(0), device=target.device).view(-1, *([1] * (target.ndim - 1)))
        e = torch.randn_like(target) * self.noise_scale

        z = t * target + (1 - t) * e
        v = (target - z) / (1 - t).clamp_min(self.t_eps)

        x_pred = self.net(z, t.flatten(), c)
        v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)
        
        loss = (v - v_pred) ** 2
        loss = loss.mean(dim=(1))
        if mask is not None:
            loss = (loss * mask).sum() / mask.sum()
        return loss.mean()
        
    @torch.no_grad()
    def _forward_sample(self, z, t, c, cfg_scale=1.0, c_uncond=None):
        x_cond = self.net(z, t.flatten(), c)
        v_cond = (x_cond - z) / (1.0 - t).clamp_min(self.t_eps)
            
        # uncond
        if cfg_scale != 1.0:
            x_uncond = self.net(z, t.flatten(), c_uncond)
            v_uncond = (x_uncond - z) / (1.0 - t).clamp_min(self.t_eps)

            # cfg interval
            # low, high = self.cfg_interval
            low, high = 0.0, 1.0
            interval_mask = (t < high) & ((low == 0) | (t > low))
            cfg_scale_interval = torch.where(interval_mask, cfg_scale, 1.0)

            return v_uncond + cfg_scale_interval * (v_cond - v_uncond)
        else:
            return v_cond

    @torch.no_grad()
    def _euler_step(self, z, t, t_next, c, cfg_scale=1.0, c_uncond=None):
        v_pred = self._forward_sample(z, t, c, cfg_scale=cfg_scale, c_uncond=c_uncond)
        z_next = z + (t_next - t) * v_pred
        return z_next
    
    @torch.no_grad()
    def _heun_step(self, z, t, t_next, c, cfg_scale=1.0, c_uncond=None):
        v_pred_t = self._forward_sample(z, t, c, cfg_scale=cfg_scale, c_uncond=c_uncond)

        z_next_euler = z + (t_next - t) * v_pred_t
        v_pred_t_next = self._forward_sample(z_next_euler, t_next, c, cfg_scale=cfg_scale, c_uncond=c_uncond)

        v_pred = 0.5 * (v_pred_t + v_pred_t_next)
        z_next = z + (t_next - t) * v_pred
        return z_next
    
    @torch.no_grad()
    def sample(self, c, steps = 10, cfg_scale=1.0, method="euler"):
        device = c.device
        if cfg_scale != 1.0:
            c, c_uncond = c.chunk(2, dim=0)
        else:
            c_uncond = None
        bsz = c.size(0)

        if cfg_scale == 1.0:
            z = torch.randn(bsz, self.in_channels, device=device) * self.noise_scale
        else:
            z = torch.randn(bsz // 2, self.in_channels, device=device) * self.noise_scale
            z = torch.cat([z, z], dim=0)

        timesteps = torch.linspace(0.0, 1.0, steps+1, device=device).view(-1, *([1] * z.ndim)).expand(-1, bsz, -1) # time batch channel


        if method == "euler":
            stepper = self._euler_step
        elif method == "heun":
            stepper = self._heun_step
        else:
            raise NotImplementedError

        # ode
        for i in range(steps - 1):
            t = timesteps[i]
            t_next = timesteps[i + 1]
            z = stepper(z, t, t_next, c, cfg_scale=cfg_scale, c_uncond=c_uncond)
        # last step euler
        z = self._euler_step(z, timesteps[-2], timesteps[-1], c, cfg_scale=cfg_scale, c_uncond=c_uncond)
        return z
    
    # def sample(self, z, temperature=1.0, cfg=1.0):
    #     # diffusion loss sampling
    #     if not cfg == 1.0:
    #         noise = torch.randn(z.shape[0] // 2, self.in_channels).cuda()
    #         noise = torch.cat([noise, noise], dim=0)
    #         model_kwargs = dict(c=z, cfg_scale=cfg)
    #         sample_fn = self.net.forward_with_cfg
    #     else:
    #         noise = torch.randn(z.shape[0], self.in_channels).cuda()
    #         model_kwargs = dict(c=z)
    #         sample_fn = self.net.forward

    #     sampled_token_latent = self.gen_diffusion.p_sample_loop(
    #         sample_fn, noise.shape, noise, clip_denoised=False, model_kwargs=model_kwargs, progress=False,
    #         temperature=temperature
    #     )

    #     return sampled_token_latent


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class ResBlock(nn.Module):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    """

    def __init__(
        self,
        channels
    ):
        super().__init__()
        self.channels = channels

        self.in_ln = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels, bias=True),
            nn.SiLU(),
            nn.Linear(channels, channels, bias=True),
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(channels, 3 * channels, bias=True)
        )

    def forward(self, x, y):
        shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(y).chunk(3, dim=-1)
        h = modulate(self.in_ln(x), shift_mlp, scale_mlp)
        h = self.mlp(h)
        return x + gate_mlp * h


class FinalLayer(nn.Module):
    """
    The final layer adopted from DiT.
    """
    def __init__(self, model_channels, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(model_channels, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_channels, 2 * model_channels, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class SimpleMLPAdaLN(nn.Module):
    """
    The MLP for Diffusion Loss.
    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param c_channels: channels in the condition.
    :param num_res_blocks: number of residual blocks per downsample.
    """

    def __init__(
        self,
        in_channels,
        model_channels,
        out_channels,
        c_channels,
        num_res_blocks,
        grad_checkpointing=False
    ):
        super().__init__()

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.grad_checkpointing = grad_checkpointing

        self.time_embed = TimestepEmbedder(model_channels)
        self.cond_embed = nn.Linear(c_channels, model_channels)

        self.input_proj = nn.Linear(in_channels, model_channels)

        res_blocks = []
        for i in range(num_res_blocks):
            res_blocks.append(ResBlock(
                model_channels,
            ))

        self.res_blocks = nn.ModuleList(res_blocks)
        self.final_layer = FinalLayer(model_channels, out_channels)

        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize timestep embedding MLP
        nn.init.normal_(self.time_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embed.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers
        for block in self.res_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x, t, c):
        """
        Apply the model to an input batch.
        :param x: an [N x C] Tensor of inputs.
        :param t: a 1-D batch of timesteps.
        :param c: conditioning from AR transformer.
        :return: an [N x C] Tensor of outputs.
        """
        x = self.input_proj(x)
        t = self.time_embed(t)
        c = self.cond_embed(c)

        y = t + c

        if self.grad_checkpointing and not torch.jit.is_scripting():
            for block in self.res_blocks:
                x = checkpoint(block, x, y)
        else:
            for block in self.res_blocks:
                x = block(x, y)

        return self.final_layer(x, y)

    def forward_with_cfg(self, x, t, c, cfg_scale):
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, c)
        eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)
