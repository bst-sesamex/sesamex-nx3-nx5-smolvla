"""Extract SmolVLA CPU weights from a local upstream safetensors checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np


def extract(checkpoint, out, prompt_ids=None):
    out.mkdir(exist_ok=True, parents=True)
    with checkpoint.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= 100_000_000:
            raise ValueError("Invalid safetensors header")
        header = json.loads(stream.read(length))

        def tensor(name, dtype, shape):
            spec = header["model." + name]
            start, end = spec["data_offsets"]
            np_type = {"BF16": "<u2", "F32": "<f4"}[dtype]
            if (spec["dtype"] != dtype or spec["shape"] != list(shape) or start < 0
                    or end - start != np.prod(shape) * np.dtype(np_type).itemsize):
                raise ValueError(f"Unexpected specification for {name}: {spec}")
            return np.memmap(checkpoint, np_type, "r", 8 + length + start, shape)

        rows = tensor("vlm_with_expert.vlm.model.text_model.embed_tokens.weight", "BF16", (49280, 960))
        weights = tensor("state_proj.weight", "F32", (960, 32))
        bias = tensor("state_proj.bias", "F32", (960,))
        if prompt_ids is None:
            rows.tofile(out / "embed_tokens_bf16.bin")
            weights.tofile(out / "state_proj_w.bin")
            bias.tofile(out / "state_proj_b.bin")
        else:
            ids, mask = np.loadtxt(prompt_ids, dtype=np.int64)
            if ids.shape != (48,) or ids.min() < 0 or ids.max() >= len(rows):
                raise ValueError("Expected 48 valid prompt token IDs")
            ids = np.unique(ids)
            np.savez(out / "prompt_policy.npz", ids=ids, rows=rows[ids], state_w=weights, state_b=bias)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt-ids", type=Path, help="Only export lookup rows for this token sequence")
    args = parser.parse_args()
    extract(args.checkpoint, args.output, args.prompt_ids)
