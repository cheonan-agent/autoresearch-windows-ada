"""
Autoresearch pretraining on a single NVIDIA GPU under native Windows.
Cherry-picked and simplified from nanochat.
Usage: uv run --locked train.py [--depth 4] [--width 384] [--batch-size 4] [--time-budget 300] [--smoke-test]
"""

import argparse
import gc
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from prepare import EVAL_TOKENS, MAX_SEQ_LEN, TIME_BUDGET, VOCAB_SIZE, Tokenizer, make_dataloader, evaluate_bpb

# ---------------------------------------------------------------------------
# GPT Model
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"
    block_size: int = 512


def norm(x):
    # CUDA autocast in torch 2.16 promotes rms_norm to FP32, which also
    # widens the residual stream. Preserve BF16 I/O with the FP32 epsilon.
    if x.is_cuda and x.dtype == torch.bfloat16:
        with torch.autocast("cuda", enabled=False):
            return F.rms_norm(x, (x.size(-1),), eps=torch.finfo(torch.float32).eps)
    return F.rms_norm(x, (x.size(-1),))


def has_ve(layer_idx, n_layer):
    """Returns True if layer should have Value Embedding (alternating, last always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4
    x1, x2 = x.chunk(2, dim=-1)
    y1 = torch.addcmul(x1 * cos, x2, sin)
    y2 = torch.addcmul(x2 * cos, x1, sin, value=-1)
    return torch.cat((y1, y2), dim=-1)


@lru_cache(maxsize=8)
def _window_bias(rows, left, device, dtype):
    """A tile starts with `left` preceding keys. Row i can see keys i through i+left."""
    i = torch.arange(rows, device=device)[:, None]
    j = torch.arange(left + rows, device=device)[None, :]
    bias = torch.zeros((rows, left + rows), device=device, dtype=dtype)
    return bias.masked_fill_((j < i) | (j > i + left), -torch.inf)


def causal_attention(q, k, v, left):
    """Causal SDPA on (batch, time, heads, dim), including the key at t - left."""
    if k.size(2) != q.size(2):
        # Keep grouped-query models usable with backends that require equal head counts.
        repeats = q.size(2) // k.size(2)
        k = k.repeat_interleave(repeats, dim=2)
        v = v.repeat_interleave(repeats, dim=2)
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    length = q.size(2)
    if left >= length - 1:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2)

    # Avoid a dense T x T mask. With T=2048 and left=1024, the causal
    # prefix has 1024 queries, followed by two tiles of 512 queries each.
    prefix = max(1, left)
    parts = [F.scaled_dot_product_attention(
        q[:, :, :prefix], k[:, :, :prefix], v[:, :, :prefix], is_causal=True
    ).transpose(1, 2)]
    tile = (length - prefix + 1) // 2
    for start in range(prefix, length, tile):
        end = min(start + tile, length)
        keys = slice(start - left, end)
        bias = _window_bias(end - start, left, q.device, q.dtype)
        part = F.scaled_dot_product_attention(
            q[:, :, start:end], k[:, :, keys], v[:, :, keys], attn_mask=bias
        )
        parts.append(part.transpose(1, 2))
    return torch.cat(parts, dim=1)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        pattern = config.window_pattern.upper()
        self.blocked = pattern[layer_idx % len(pattern)] == "B" and layer_idx < config.n_layer - 1
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 32
        self.ve_gate = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None

    def forward(self, x, ve, cos_sin, window_size):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): mix in value embedding with input-dependent gate per head
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve

        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)

        if self.blocked and T > window_size:
            # Treat disjoint temporal blocks as independent causal sequences.
            # Right padding cannot affect the real queries in the final block.
            pad = (-T) % window_size
            if pad:
                q, k, v = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v))
            q, k, v = (t.reshape(-1, window_size, *t.shape[2:]) for t in (q, k, v))
            y = causal_attention(q, k, v, window_size).reshape(B, T + pad, -1)[:, :T]
        else:
            y = causal_attention(q, k, v, window_size).reshape(B, T, -1)
        y = self.c_proj(y)
        return y


class SwiGLU(torch.autograd.Function):
    """Write both input gradients into their final locations without concatenating."""
    @staticmethod
    def forward(ctx, x):
        gate, value = x.chunk(2, dim=-1)
        activation = F.silu(gate)
        ctx.save_for_backward(x, activation)
        return activation * value

    @staticmethod
    def backward(ctx, grad):
        x, activation = ctx.saved_tensors
        gate, value = x.chunk(2, dim=-1)
        if torch.is_grad_enabled():
            # Out variants are only valid for first-order gradients.
            s = gate.sigmoid()
            dg = grad * value * s * (1 + gate * (1 - s))
            return torch.cat((dg, grad * gate * s), dim=-1)
        result = torch.empty_like(x)
        dg, dv = result.chunk(2, dim=-1)
        torch.mul(grad, activation, out=dv)
        torch.ops.aten.silu_backward.grad_input(grad * value, gate, grad_input=dg)
        return result


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Round 8/3 * width to the nearest 64 for tensor-core friendly GEMMs.
        # At width 384 this is exactly the original 1,024 channels.
        hidden = 64 * ((8 * config.n_embd + 96) // 192)
        self.c_fc = nn.Linear(config.n_embd, 2 * hidden, bias=False)
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(SwiGLU.apply(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, ve, cos_sin, window_size):
        x = x + self.attn(norm(x), ve, cos_sin, window_size)
        x = x + self.mlp(norm(x))
        return x


class TrainingLoss(torch.autograd.Function):
    """Softmax cross-entropy for the BF16 training mean only."""

    @staticmethod
    def forward(ctx, scores, labels):
        probs = scores.softmax(dim=-1)
        mask = labels.ne(-1)
        index = labels.masked_fill(~mask, 0).unsqueeze(-1)
        count = mask.sum()
        # The most likely class has probability at least 1 / vocabulary size.
        maximum, pos = scores.max(dim=-1, keepdim=True)
        log_z = maximum.float() - probs.gather(1, pos).float().log()
        nll = log_z - scores.gather(1, index).float()
        loss = nll.flatten().masked_fill_(~mask, 0).sum() / count
        ctx.save_for_backward(probs, index, mask, count)
        return loss

    @staticmethod
    def backward(ctx, grad):
        probs, index, mask, count = ctx.saved_tensors
        scale = (mask * (grad / count)).to(probs.dtype).unsqueeze(-1)
        gradient = probs * scale
        gradient.scatter_add_(1, index, -scale)
        return gradient, None


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
            "pair_gate": nn.Embedding(config.vocab_size, 1),
            "pairs": nn.Embedding(64 * config.vocab_size, config.n_embd // 4),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        # Value embeddings
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict({
            str(i): nn.Embedding(config.vocab_size, kv_dim)
            for i in range(config.n_layer) if has_ve(i, config.n_layer)
        })
        # Rotary embeddings
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.zeros_(self.transformer.pairs.weight)
        torch.nn.init.zeros_(self.transformer.pair_gate.weight)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        # Transformer blocks
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
        # Per-layer scalars
        self.resid_lambdas.fill_(1.0)
        self.x0_lambdas.fill_(0.1)
        # Value embeddings
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -s, s)
        # Gate weights init to zero (sigmoid(0)=0.5, scaled by 2 -> 1.0 = neutral)
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.zeros_(block.attn.ve_gate.weight)
        # Rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin
        # Cast embeddings to bf16
        self.transformer.wte.to(dtype=torch.bfloat16)
        self.transformer.pairs.to(dtype=torch.bfloat16)
        self.transformer.pair_gate.to(dtype=torch.bfloat16)
        for ve in self.value_embeds.values():
            ve.to(dtype=torch.bfloat16)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        if device is None:
            device = self.transformer.wte.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.bfloat16(), sin.bfloat16()
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
        return cos, sin

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        assert pattern and all(c in "SLB" for c in pattern) and config.block_size > 0
        long_window = config.sequence_len
        short_window = long_window // 2
        char_to_window = {"L": long_window, "S": short_window, "B": config.block_size}
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        window_sizes[-1] = long_window
        return window_sizes

    def estimate_flops(self):
        """Estimated FLOPs per token (forward + backward)."""
        nparams = sum(p.numel() for p in self.parameters())
        value_embeds_numel = sum(ve.weight.numel() for ve in self.value_embeds.values())
        nparams_exclude = (self.transformer.wte.weight.numel() + self.transformer.pairs.weight.numel() +
                           self.transformer.pair_gate.weight.numel() + value_embeds_numel +
                          self.resid_lambdas.numel() + self.x0_lambdas.numel())
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        t = self.config.sequence_len
        attn_flops = 0
        for window_size in self.window_sizes:
            effective_seq = min(window_size, t)
            attn_flops += 12 * h * q * effective_seq
        return 6 * (nparams - nparams_exclude) + attn_flops

    def num_scaling_params(self):
        wte = self.transformer.wte.weight.numel() + self.transformer.pairs.weight.numel()
        wte += self.transformer.pair_gate.weight.numel()
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel()
        total = wte + value_embeds + lm_head + transformer_matrices + scalars
        return {
            'wte': wte, 'value_embeds': value_embeds, 'lm_head': lm_head,
            'transformer_matrices': transformer_matrices, 'scalars': scalars, 'total': total,
        }

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02,
                        weight_decay=0.0, adam_betas=(0.8, 0.95), scalar_lr=0.5, value_embedding_lr=0.2):
        model_dim = self.config.n_embd
        matrix_params = list(self.transformer.h.parameters())
        value_embeds_params = [*self.value_embeds.parameters(), self.transformer.pair_gate.weight]
        embedding_params = [self.transformer.wte.weight, self.transformer.pairs.weight]
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        assert len(list(self.parameters())) == (len(matrix_params) + len(embedding_params) +
            len(lm_head_params) + len(value_embeds_params) + len(resid_params) + len(x0_params))
        # Scale LR ∝ 1/√dmodel (tuned at 768 dim)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print(f"Scaling AdamW LRs by 1/sqrt({model_dim}/768) = {dmodel_lr_scale:.6f}")
        adam_groups = [
            dict(params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(params=value_embeds_params, lr=value_embedding_lr * dmodel_lr_scale, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(params=resid_params, lr=scalar_lr * 0.01, betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        muon_groups = []
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            muon_groups.append(dict(
                params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=weight_decay,
            ))
        optimizers = (torch.optim.AdamW(adam_groups, fused=True), Muon(muon_groups))
        for opt in optimizers:
            for group in opt.param_groups:
                group["initial_lr"] = group["lr"]
        return optimizers

    def forward(self, idx, targets=None, reduction='mean'):
        B, T = idx.size()
        assert T <= self.cos.size(1)
        cos_sin = self.cos[:, :T], self.sin[:, :T]

        # Four quarter-width tables encode complementary features of the same pair.
        prev = F.pad(idx[:, :-1], (1, 0))
        rows = self.transformer.pairs.num_embeddings // 4
        pair_ids = torch.stack((
            (prev * 10007 + idx) % rows,
            (prev + idx * 10009) % rows + rows,
            (prev * 10037 + idx * 307) % rows + 2 * rows,
            (prev * 503 + idx * 5003) % rows + 3 * rows,
        ), dim=-1)
        pair_features = self.transformer.pairs(pair_ids).flatten(-2)
        # Initialize each token at the same 0.25 mixture, then learn its reliance on context.
        gate = 0.5 * self.transformer.pair_gate(idx).sigmoid()
        x = self.transformer.wte(idx) + gate * pair_features
        x = norm(x)
        x0 = x
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i])
        x = norm(x)

        logits = self.lm_head(x)
        if targets is None:
            return logits.float()

        scores = logits.view(-1, logits.size(-1))
        labels = targets.view(-1)
        if self.training and reduction == "mean" and scores.dtype == torch.bfloat16:
            with torch.autocast(scores.device.type, enabled=False):
                return TrainingLoss.apply(scores, labels)

        # The validation harness always receives FP32 per-token cross entropy.
        return F.cross_entropy(scores.float(), labels, ignore_index=-1, reduction=reduction)

# ---------------------------------------------------------------------------
# Muon optimizer for the transformer matrices
# ---------------------------------------------------------------------------

polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

def muon_step(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
              momentum_t, lr_t, wd_t, beta2_t, ns_steps, red_dim):
    # Nesterov momentum
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)
    # Polar express orthogonalization
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X
    # NorMuon variance reduction
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    # Cautious weight decay + parameter update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


class Muon(torch.optim.Optimizer):
    """Muon for groups of same-shaped matrices on a single GPU."""

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def _step_muon(self, group):
        params = group['params']
        if not params:
            return
        p = params[0]
        state = self.state[p]
        num_params = len(params)
        shape, device, dtype = p.shape, p.device, p.dtype
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(num_params, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            state_shape = (num_params, shape[-2], 1) if shape[-2] >= shape[-1] else (num_params, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        stacked_grads = torch.stack([p.grad for p in params])
        stacked_params = torch.stack(params)
        self._muon_momentum_t.fill_(group["momentum"])
        self._muon_beta2_t.fill_(group["beta2"] if group["beta2"] is not None else 0.0)
        self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
        self._muon_wd_t.fill_(group["weight_decay"])
        muon_step(stacked_grads, stacked_params,
                  state["momentum_buffer"], state["second_momentum_buffer"],
                  self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t,
                  self._muon_beta2_t, group["ns_steps"], red_dim)
        torch._foreach_copy_(params, list(stacked_params.unbind(0)))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            self._step_muon(group)


# ---------------------------------------------------------------------------
# Defaults for the fixed-time experiments
# ---------------------------------------------------------------------------

# Model architecture
WIDTH = 384             # independent of the number of transformer layers
HEAD_DIM = 128          # target head dimension for attention
WINDOW_PATTERN = "BL"   # L=full, S=sliding, B=disjoint causal blocks
BLOCK_SIZE = 512        # length of each disjoint block

# Optimization
TOTAL_BATCH_SIZE = 20 * MAX_SEQ_LEN  # 40,960 tokens per optimizer step
EMBEDDING_LR = 0.6      # learning rate for token embeddings (Adam)
VALUE_EMBEDDING_LR = 0.05 # learning rate for attention value embeddings (Adam)
UNEMBEDDING_LR = 0.004  # learning rate for lm_head (Adam)
MATRIX_LR = 0.03        # learning rate for matrix parameters (Muon)
SCALAR_LR = 0.5         # learning rate for per-layer scalars (Adam)
WEIGHT_DECAY = 0.2      # cautious weight decay for Muon
ADAM_BETAS = (0.2, 0.95) # Adam beta1, beta2
WARMUP_RATIO = 0.0      # fraction of time budget for LR warmup
WARMDOWN_RATIO = 1.0    # fraction of time budget for LR warmdown
FINAL_LR_FRAC = 0.0     # final LR as fraction of initial

# Model size
DEPTH = 4               # number of transformer layers
DEVICE_BATCH_SIZE = 4    # sequences per GPU microbatch

# ---------------------------------------------------------------------------
# Model setup and schedules
# ---------------------------------------------------------------------------

def build_model_config(depth, vocab_size, width=WIDTH):
    if depth < 1:
        raise ValueError("--depth must be positive")
    if width < HEAD_DIM or width % HEAD_DIM:
        raise ValueError(f"--width must be a positive multiple of {HEAD_DIM}")
    num_heads = width // HEAD_DIM
    # Align alternating full attention with the value embeddings from the last layer.
    pattern = "LB" if WINDOW_PATTERN == "BL" and depth % 2 else WINDOW_PATTERN
    return GPTConfig(
        sequence_len=MAX_SEQ_LEN, vocab_size=vocab_size,
        n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=width,
        window_pattern=pattern, block_size=BLOCK_SIZE,
    )


def get_lr_multiplier(progress):
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    elif progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    else:
        cooldown = (1.0 - progress) / WARMDOWN_RATIO
        return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC


def get_muon_momentum(step):
    frac = min(step / 300, 1)
    return (1 - frac) * 0.85 + frac * 0.95


def get_weight_decay(progress):
    return WEIGHT_DECAY * (1 - progress)


def make_model(vocab_size, depth=DEPTH, width=WIDTH):
    config = build_model_config(depth, vocab_size, width)
    print(f"Model config: {asdict(config)}")
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cuda")
    model.init_weights()
    optimizers = model.setup_optimizer(
        unembedding_lr=UNEMBEDDING_LR, embedding_lr=EMBEDDING_LR,
        value_embedding_lr=VALUE_EMBEDDING_LR,
        scalar_lr=SCALAR_LR, adam_betas=ADAM_BETAS,
        matrix_lr=MATRIX_LR, weight_decay=WEIGHT_DECAY,
    )
    return model, optimizers


def update(model, optimizers, step, progress):
    multiplier = get_lr_multiplier(progress)
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * multiplier
            if isinstance(opt, Muon):
                group["momentum"] = get_muon_momentum(step)
                group["weight_decay"] = get_weight_decay(progress)
        opt.step()
    # Graph replay writes into the original gradient buffers.
    model.zero_grad(set_to_none=False)
    return multiplier


def smoke_test(batch_size, depth=DEPTH, width=WIDTH):
    """Exercise the real model and both optimizers without data or a training run."""
    model, optimizers = make_model(VOCAB_SIZE, depth, width)
    x = torch.randint(VOCAB_SIZE, (batch_size, MAX_SEQ_LEN), device="cuda")
    y = torch.randint_like(x, VOCAB_SIZE)
    adam_weight = model.lm_head.weight
    muon_weight = model.transformer.h[0].attn.c_proj.weight
    before = [p.detach().clone() for p in (adam_weight, muon_weight)]
    for step in range(2):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, y)
        loss.backward()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite smoke-test loss")
        update(model, optimizers, step, 0.0)
        print(f"smoke step {step + 1} | loss {loss.item():.6f}")
    for name, param, initial in zip(("AdamW", "Muon"), (adam_weight, muon_weight), before):
        if not torch.isfinite(param).all() or torch.equal(param, initial):
            raise RuntimeError(f"{name} failed the parameter update check")
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        losses = model(x, y, reduction="none")
    if losses.numel() != x.numel() or not torch.isfinite(losses).all():
        raise RuntimeError("Invalid per-token evaluation loss")
    print(f"GPU smoke test passed | BF16 | AdamW + Muon | "
          f"peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


def save_weights(path, model, val_bpb, training_seconds, num_steps):
    """Save evaluated weights and configuration locally, outside the benchmark."""
    with path.open("xb") as f:
        torch.save({
            "config": asdict(model.config),
            "state_dict": model.state_dict(),
            "val_bpb": val_bpb,
            "training_seconds": training_seconds,
            "num_steps": num_steps,
        }, f)


def train(batch_size, start_time, depth=DEPTH, width=WIDTH, *, time_budget=TIME_BUDGET,
          save_model=None):
    try:
        tokenizer = Tokenizer.from_directory()
    except FileNotFoundError:
        raise SystemExit("Tokenizer missing. Run 'uv run prepare.py' first.") from None
    model, optimizers = make_model(tokenizer.get_vocab_size(), depth, width)
    num_params = model.num_scaling_params()["total"]
    print(f"Parameters: {num_params:,} | Estimated FLOPs/token: {model.estimate_flops():.3e}")
    grad_accum_steps = TOTAL_BATCH_SIZE // (batch_size * MAX_SEQ_LEN)
    train_loader = make_dataloader(tokenizer, batch_size, MAX_SEQ_LEN, "train")
    x, y, epoch = next(train_loader)
    print(f"Time budget: {time_budget}s | Gradient accumulation steps: {grad_accum_steps}")

    # The loader refills the same two CUDA tensors for every microbatch.
    def backward():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, y)
        (loss / grad_accum_steps).backward()
        return loss.detach()

    graph = None
    copy_done = torch.cuda.Event()
    copy_done.record()

    # Warm-up and final evaluation are outside the requested training budget.
    warmup_steps = 11
    smooth_train_loss = 0.0
    total_training_time = 0.0
    step = 0
    while total_training_time < time_budget:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if step == 3:
            # Capture within the original warm-up, with existing gradient buffers.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_loss = backward()
        loss_sum = torch.zeros((), device="cuda")
        for _ in range(grad_accum_steps):
            if graph is None:
                loss = backward()
            else:
                graph.replay()
                loss = static_loss
            loss_sum.add_(loss)
            # Wait only for the input copy before reusing the pinned CPU buffer.
            copy_done.synchronize()
            x, y, epoch = next(train_loader)
            copy_done.record()

        train_loss = loss_sum.item() / grad_accum_steps
        if not math.isfinite(train_loss) or train_loss > 100:
            raise RuntimeError(f"Training diverged at step {step}: {train_loss}")
        progress = total_training_time / time_budget
        multiplier = update(model, optimizers, step, progress)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if step >= warmup_steps:
            total_training_time += dt

        smooth_train_loss = 0.9 * smooth_train_loss + 0.1 * train_loss
        debiased_loss = smooth_train_loss / (1 - 0.9 ** (step + 1))
        remaining = max(0, time_budget - total_training_time)
        phase = f"warmup {step+1}/{warmup_steps}" if step < warmup_steps else f"{100*progress:.1f}%"
        print(f"step {step:05d} ({phase}) | loss: {debiased_loss:.6f} | "
              f"lrm: {multiplier:.2f} | dt: {dt*1000:.0f}ms | "
              f"tok/sec: {int(TOTAL_BATCH_SIZE / dt):,} | epoch: {epoch} | "
              f"remaining: {remaining:.0f}s", flush=True)
        if step == 0:
            gc.collect()
            gc.freeze()
            gc.disable()
        elif (step + 1) % 5000 == 0:
            gc.collect()
        step += 1

    gc.enable()
    print("Evaluating validation bits per byte...", flush=True)
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        val_bpb = evaluate_bpb(model, tokenizer, batch_size)
    if not math.isfinite(val_bpb):
        raise RuntimeError("Non-finite validation loss")
    measured_tokens = (step - warmup_steps) * TOTAL_BATCH_SIZE
    print("---")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"total_seconds:    {time.perf_counter() - start_time:.1f}")
    print(f"peak_vram_mb:     {torch.cuda.max_memory_allocated() / 2**20:.1f}")
    print(f"tokens_per_sec:   {measured_tokens / total_training_time:.0f}")
    print(f"total_tokens_M:   {step * TOTAL_BATCH_SIZE / 1e6:.1f}")
    print(f"num_steps:        {step}")
    print(f"num_params_M:     {num_params / 1e6:.1f}")
    print(f"depth:            {model.config.n_layer}")
    print(f"width:            {model.config.n_embd}")
    print(f"peak_reserved_mb: {torch.cuda.max_memory_reserved() / 2**20:.1f}")
    if save_model is not None:
        save_weights(save_model, model, val_bpb, total_training_time, step)
        print(f"Saved model: {save_model}")


def attention_context(preference):
    if preference == "auto":
        return nullcontext()
    if preference == "flash":
        # Strict selection: unsupported kernels must fail instead of silently falling back.
        return sdpa_kernel(SDPBackend.FLASH_ATTENTION)
    backends = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    if preference == "cudnn":
        backends.insert(0, SDPBackend.CUDNN_ATTENTION)
    return sdpa_kernel(backends, set_priority=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=DEPTH, help="Number of transformer blocks.")
    parser.add_argument("--width", type=int, default=WIDTH,
                        help=f"Model width, a positive multiple of {HEAD_DIM}.")
    parser.add_argument("--seed", type=int, default=42, help="PyTorch initialization seed.")
    parser.add_argument("--time-budget", type=int, default=TIME_BUDGET, metavar="SECONDS",
                        help="Timed training seconds, excluding warm-up and evaluation (default: %(default)s).")
    parser.add_argument("--save-model", type=Path, metavar="FILE",
                        help="Save final model weights after evaluation, without overwriting a file.")
    parser.add_argument("--max-vram-mib", type=int,
                        help="Cap the PyTorch CUDA caching allocator for larger trials (MiB).")
    parser.add_argument("--batch-size", type=int, default=DEVICE_BATCH_SIZE,
                        help="Sequences per GPU microbatch. Reduce this if memory runs out.")
    parser.add_argument("--sdpa", choices=["flash", "auto", "cudnn", "efficient"], default="flash",
                        help="Use FlashAttention (default), auto-select, prefer cuDNN or skip cuDNN.")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Test BF16 training and evaluation using synthetic tokens.")
    args = parser.parse_args(argv)
    try:
        build_model_config(args.depth, VOCAB_SIZE, args.width)
    except ValueError as exc:
        parser.error(str(exc))
    if args.save_model is not None:
        if args.smoke_test:
            parser.error("--save-model requires a training run")
        if args.save_model.exists() or not args.save_model.parent.is_dir():
            parser.error("--save-model requires a new file in an existing directory")
    if args.time_budget <= 0:
        parser.error("--time-budget must be positive")
    if args.max_vram_mib is not None and args.max_vram_mib <= 0:
        parser.error("--max-vram-mib must be positive")
    # Each microbatch must divide both budgets without dropping evaluation tokens.
    common = math.gcd(TOTAL_BATCH_SIZE, EVAL_TOKENS) // MAX_SEQ_LEN
    if args.batch_size <= 0 or common % args.batch_size:
        parser.error(f"--batch-size must be a positive divisor of {common}")
    return args


def main():
    args = parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("A CUDA-enabled PyTorch build and a GPU with native BF16 support are required.")
    if args.max_vram_mib is not None:
        total = torch.cuda.get_device_properties(0).total_memory
        cap = args.max_vram_mib * 2**20
        if cap > total:
            raise SystemExit("--max-vram-mib exceeds device capacity")
        torch.cuda.set_per_process_memory_fraction(cap / total)

    start_time = time.perf_counter()
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    print(f"GPU: {torch.cuda.get_device_name()} | torch: {torch.__version__} | "
          f"SDPA preference: {args.sdpa} | batch: {args.batch_size}")
    print(f"CUDA: {torch.version.cuda} | cuDNN: {torch.backends.cudnn.version()} | "
          f"seed: {args.seed} | allocator cap (MiB): {args.max_vram_mib}")
    with attention_context(args.sdpa):
        if args.smoke_test:
            smoke_test(args.batch_size, args.depth, args.width)
        else:
            with torch.cuda.stream(torch.cuda.Stream()):
                train(args.batch_size, start_time, args.depth, args.width, time_budget=args.time_budget,
                      save_model=args.save_model)


if __name__ == "__main__":
    main()
