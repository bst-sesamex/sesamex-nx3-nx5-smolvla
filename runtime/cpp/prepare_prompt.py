"""Export the bundled instruction and state projection for the C++ example."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
data = ROOT / "test_data"
out = ROOT / ".cache" / "cpp-prompt"
out.mkdir(parents=True, exist_ok=True)
ids, mask = np.loadtxt(data / "prompt_ids.txt", dtype=np.int64)
with np.load(data / "prompt_policy.npz", allow_pickle=False) as tables:
    indices = np.searchsorted(tables["ids"], ids)
    if np.any(indices >= len(tables["ids"])) or not np.array_equal(tables["ids"][indices], ids):
        raise ValueError("Prompt IDs do not match the bundled embeddings")
    tables["rows"].astype("<u2").tofile(out / "embed_tokens_bf16.bin")
    tables["state_w"].astype("<f4").tofile(out / "state_proj_w.bin")
    tables["state_b"].astype("<f4").tofile(out / "state_proj_b.bin")
np.savetxt(out / "prompt_ids.txt", [indices, mask], fmt="%d")
