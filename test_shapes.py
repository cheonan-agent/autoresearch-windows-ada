"""Regression tests for independent depth and width in the Ada experiments."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import torch

from train import (GPT, HEAD_DIM, MAX_SEQ_LEN, TOTAL_BATCH_SIZE, VOCAB_SIZE,
                   build_model_config, norm, parse_args, save_weights)


class ShapeTests(unittest.TestCase):
    def test_reference_layout(self):
        args = parse_args([])
        self.assertEqual((args.depth, args.width, args.seed, args.batch_size), (4, 384, 42, 4))
        self.assertEqual(args.sdpa, "flash")
        self.assertEqual(args.time_budget, 300)
        self.assertEqual(TOTAL_BATCH_SIZE, 40960)
        with torch.device("meta"):
            model = GPT(build_model_config(args.depth, VOCAB_SIZE, args.width))
        self.assertEqual(model.num_scaling_params()["total"], 70000840)
        self.assertEqual(model.transformer.h[0].mlp.c_proj.in_features, 1024)
        self.assertEqual(model.window_sizes, [512, 2048, 512, 2048])

    def test_independent_depth_width(self):
        for depth in (3, 4, 5, 6, 8, 10):
            for width in (256, 384, 512, 640, 768, 1024):
                with self.subTest(depth=depth, width=width):
                    cfg = build_model_config(depth, VOCAB_SIZE, width)
                    with torch.device("meta"):
                        model = GPT(cfg)
                        batch = torch.empty((2, 32), dtype=torch.long)
                        self.assertEqual(model(batch).shape, (2, 32, VOCAB_SIZE))
                    self.assertEqual(cfg.n_head * HEAD_DIM, width)
                    self.assertEqual(cfg.n_head, cfg.n_kv_head)
                    self.assertEqual(len(model.transformer.h), depth)
                    for i, block in enumerate(model.transformer.h):
                        self.assertEqual(block.mlp.c_proj.out_features, width)
                        hidden = block.mlp.c_proj.in_features
                        self.assertEqual(hidden % 64, 0)
                        self.assertLessEqual(abs(hidden - 8 * width / 3), 32)
                        self.assertEqual(model.window_sizes[i] == MAX_SEQ_LEN,
                                         str(i) in model.value_embeds)
                    self.assertEqual(model.window_sizes[-1], MAX_SEQ_LEN)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                         "requires CUDA BF16")
    def test_rmsnorm_autocast(self):
        torch.manual_seed(42)
        for width in (128, 384, 512, 768, 1024):
            with self.subTest(width=width):
                x = torch.randn(128, width, dtype=torch.bfloat16, device="cuda", requires_grad=True)
                dy = torch.randn_like(x)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = norm(x)
                self.assertEqual(y.dtype, torch.bfloat16)
                fp = x.detach().float().requires_grad_()
                ref = torch.nn.functional.rms_norm(fp, (width,), eps=torch.finfo(torch.float32).eps)
                dx, = torch.autograd.grad(y, x, dy)
                expected, = torch.autograd.grad(ref, fp, dy.float())
                for actual, target in ((y, ref), (dx, expected)):
                    error = (actual.float() - target).norm() / target.norm()
                    self.assertLess(error.item(), 0.01)

    def test_weight_export(self):
        self.assertIsNone(parse_args([]).save_model)
        model = GPT(build_model_config(1, 128, 128))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.pt"
            args = parse_args(["--save-model", str(path)])
            save_weights(args.save_model, model, 1.1, 3600.2, 5000)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(saved["config"]["n_embd"], 128)
            self.assertEqual(saved["num_steps"], 5000)
            self.assertEqual(saved["val_bpb"], 1.1)
            self.assertTrue(torch.equal(saved["state_dict"]["lm_head.weight"], model.lm_head.weight))
            with self.assertRaises(FileExistsError):
                save_weights(path, model, 1.2, 3600.0, 4999)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["--save-model", str(path)])

    def test_cli(self):
        args = parse_args("--depth 5 --width 640 --batch-size 10 --seed 7 --max-vram-mib 12288".split())
        self.assertEqual((args.depth, args.width, args.batch_size, args.seed, args.max_vram_mib),
                         (5, 640, 10, 7, 12288))
        self.assertEqual(parse_args(["--sdpa", "cudnn"]).sdpa, "cudnn")
        self.assertEqual(parse_args(["--time-budget", "1800"]).time_budget, 1800)
        for invalid in ("--time-budget 0", "--time-budget -1", "--depth 0", "--depth -2", "--width 0", "--width 500",
                        "--batch-size 8", "--max-vram-mib -1"):
            with self.subTest(invalid=invalid), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(invalid.split())


if __name__ == "__main__":
    unittest.main()
