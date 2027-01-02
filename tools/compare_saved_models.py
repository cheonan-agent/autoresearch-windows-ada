"""Check saved models on the original validation prefix and the next segment.

Supply one or more ordered pairs. Each pair shares the same input batches.
This read-only check does not train models or change the official evaluator.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import EVAL_TOKENS, MAX_SEQ_LEN, Tokenizer, get_token_bytes, make_dataloader
from train import GPT, GPTConfig, attention_context

BATCH = 4
BATCHES = EVAL_TOKENS // (BATCH * MAX_SEQ_LEN)
BLOCK_BATCHES = 16
RESAMPLES = 10_000
RESAMPLE_SEED = 20270102


def compare(blocks):
    """Return BPB and a paired bootstrap interval from [bytes, nats A, nats B]."""
    if blocks.ndim != 2 or blocks.shape[1] != 3 or len(blocks) < 2:
        raise ValueError("Expected at least two rows of byte counts and paired losses")
    if not np.isfinite(blocks).all() or np.any(blocks[:, 0] <= 0):
        raise ValueError("Invalid byte counts or losses")
    total = blocks.sum(axis=0)
    a, b = total[1:] / (math.log(2) * total[0])
    rng = np.random.default_rng(RESAMPLE_SEED)
    indices = rng.integers(len(blocks), size=(RESAMPLES, len(blocks)))
    differences = blocks[:, 2] - blocks[:, 1]
    samples = differences[indices].sum(axis=1) / (math.log(2) * blocks[indices, 0].sum(axis=1))
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {
        "bpb_a": float(a), "bpb_b": float(b), "b_minus_a": float(b - a),
        "q025": float(lo), "q975": float(hi), "blocks": len(blocks),
    }


def restore(path):
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    config = GPTConfig(**saved["config"])
    # Build non-persistent rotary buffers on the same device as training.
    with torch.device("cuda"):
        model = GPT(config)
    model.load_state_dict(saved["state_dict"], strict=True, assign=True)
    return model.cuda().eval(), float(saved["val_bpb"])


@torch.no_grad()
def measure(models, stream, token_bytes, label):
    rows = np.empty((BATCHES, 1 + len(models)), dtype=np.float64)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(BATCHES):
            x, y, epoch = next(stream)
            if epoch != 1:
                raise RuntimeError("Validation stream wrapped. Refusing to reuse data.")
            sizes = token_bytes[y.view(-1)]
            mask = sizes > 0
            losses = []
            for model in models:
                loss = model(x, y, reduction="none").view(-1)
                losses.append((loss * mask).sum())
            rows[i, 0] = sizes.sum().item()
            rows[i, 1:] = torch.stack(losses).cpu().numpy()
            if (i + 1) % 256 == 0:
                print(f"{label} {i + 1}/{BATCHES}", flush=True)
    if not np.isfinite(rows).all() or np.any(rows[:, 0] <= 0):
        raise RuntimeError("Invalid evaluation output")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, metavar=("A", "B"), type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file in an existing folder.")
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output requires a new file in an existing folder")
    if BATCHES * BATCH * MAX_SEQ_LEN != EVAL_TOKENS or BATCHES % BLOCK_BATCHES:
        parser.error("The token budget must fit a whole number of blocks")
    paths = [path for pair in args.pair for path in pair]
    torch.set_float32_matmul_precision("high")
    with torch.no_grad(), attention_context("flash"), torch.cuda.stream(torch.cuda.Stream()):
        models, expected = zip(*(restore(path) for path in paths))
        tokenizer = Tokenizer.from_directory()
        stream = make_dataloader(tokenizer, BATCH, MAX_SEQ_LEN, "val")
        token_bytes = get_token_bytes(device="cuda")
        original = measure(models, stream, token_bytes, "original")
        totals = original.sum(axis=0)
        replay = totals[1:] / (math.log(2) * totals[0])
        print("Original BPB", replay.tolist(), flush=True)
        if not np.allclose(replay, expected, atol=2e-6, rtol=0):
            raise RuntimeError(f"Replay differs from checkpoint BPB {expected}")
        # Continue the same iterator, with the next row after the entire official prefix.
        extra = measure(models, stream, token_bytes, "next")
    blocks = extra.reshape(-1, BLOCK_BATCHES, extra.shape[1]).sum(axis=1)
    pairs = []
    for i in range(0, len(models), 2):
        result = compare(blocks[:, [0, i + 1, i + 2]])
        result.update(a=paths[i].name, b=paths[i + 1].name)
        print(result, flush=True)
        pairs.append(result)
    report = {
        "tokens_per_segment": EVAL_TOKENS, "tokens_per_block": BATCH * MAX_SEQ_LEN * BLOCK_BATCHES,
        "resamples": RESAMPLES, "resample_seed": RESAMPLE_SEED,
        "replay_bpb": replay.tolist(), "next_segment": pairs,
        "block_columns": ["bytes"] + ["nats_" + p.name for p in paths],
        "next_blocks": blocks.tolist(),
    }
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
