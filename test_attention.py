"""Check native SDPA against an explicit, inclusive sliding-window mask."""
import unittest

import torch
import torch.nn.functional as F

from train import GPT, GPTConfig, attention_context, causal_attention


def dense_attention(q, k, v, left):
    length = q.shape[1]
    pos = torch.arange(length, device=q.device)
    delta = pos[:, None] - pos[None, :]
    keep = (delta >= 0) & (delta <= left)
    repeats = q.size(2) // k.size(2)
    return F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.repeat_interleave(repeats, dim=2).transpose(1, 2),
        v.repeat_interleave(repeats, dim=2).transpose(1, 2),
        attn_mask=keep,
    ).transpose(1, 2)


class AttentionTests(unittest.TestCase):
    def compare(self, length, left, kv_heads=4, device="cpu", dtype=torch.float64):
        torch.manual_seed(123)
        dim = 128 if device == "cuda" else 8
        args = [
            torch.randn(1, length, heads, dim, dtype=dtype, device=device, requires_grad=True)
            for heads in (4, kv_heads, kv_heads)
        ]
        grad = torch.randn_like(args[0])
        out = causal_attention(*args, left)
        ref = dense_attention(*args, left)
        grads = torch.autograd.grad(out, args, grad)
        expected = torch.autograd.grad(ref, args, grad)
        for actual, target in zip((out, *grads), (ref, *expected)):
            if device == "cuda":
                # Tiling changes the order of the BF16 reductions for K and V.
                error = (actual.float() - target.float()).norm()
                self.assertLess((error / target.float().norm()).item(), 0.01)
            else:
                torch.testing.assert_close(actual, target, rtol=1e-9, atol=1e-10)

    def test_dense_reference_and_gradients(self):
        for length, left, heads in [(1, 1, 4), (8, 8, 4), (9, 4, 4), (16, 8, 2),
                                    (17, 1, 1), (8, 0, 4)]:
            with self.subTest(length=length, left=left, kv_heads=heads):
                self.compare(length, left, heads)

    def test_inclusive_boundary(self):
        q = torch.zeros(1, 8, 1, 1)
        v = torch.arange(8.0).view_as(q)
        out = causal_attention(q, q, v, left=4)
        # Position 4 averages 0..4, then position 5 averages 1..5.
        torch.testing.assert_close(out.flatten(), torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 5.]))

    def test_pattern_and_last_layer(self):
        config = GPTConfig(n_layer=8, sequence_len=2048)
        with torch.device("meta"):
            self.assertEqual(GPT(config).window_sizes, [1024, 1024, 1024, 2048] * 2)
            config.window_pattern = "S"
            self.assertEqual(GPT(config).window_sizes, [1024] * 7 + [2048])

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "needs a BF16-capable NVIDIA GPU")
    def test_cuda_training_shape(self):
        with attention_context("cudnn"):
            for left in (1024, 2048):
                with self.subTest(left=left):
                    self.compare(2048, left, device="cuda", dtype=torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
