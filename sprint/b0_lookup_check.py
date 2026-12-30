"""Gate diagnosis 2 for part (b): does same-form lookup form, with and without statistics rows?

    python sprint/b0_lookup_check.py lookup 0.001 8000
    python sprint/b0_lookup_check.py both 0.001 10000

Isolate the gate failure: lookup rows, trained with the loop that learned induction.

    python lookup_check.py <mix>     mix = lookup | both  (both = half statistics rows)
"""
import sys
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import b1_twins as b  # noqa: E402

from kamui.model.config import ModelConfig  # noqa: E402
from kamui.model.transformer import KAMUITransformer  # noqa: E402

mix, lr, steps = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
torch.manual_seed(0)
torch.set_num_threads(3)
world = b.make_world("unrelated", 0)
rng = np.random.default_rng(0)
model = KAMUITransformer(ModelConfig(n_layers=2, d_model=64, n_heads=4, d_ff=256, vocab_size=b.VOCAB, context_length=64))
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
start = time.perf_counter()
for step in range(1, steps + 1):
    if mix == "lookup":
        rows = torch.from_numpy(b.lookup_rows(world, rng, 32))
    else:
        rows = torch.from_numpy(np.concatenate([b.statistics_rows(world, rng, 16), b.lookup_rows(world, rng, 16)]))
    x, y = rows[:, :-1], rows[:, 1:]
    loss = F.cross_entropy(model(x).reshape(-1, b.VOCAB), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 1000 == 0:
        with torch.no_grad():
            check = torch.from_numpy(b.lookup_rows(world, np.random.default_rng(7), 200))
            pred = model(check[:, :-1]).argmax(-1)
            # Value positions inside the queries: every third token after the 16 definition tokens.
            value_positions = torch.arange(18, 40, 3)
            acc = (pred[:, value_positions - 1] == check[:, value_positions]).float().mean().item()
        print(f"{mix} lr={lr} step {step}: loss {loss.item():.3f}  query accuracy {acc:.3f}  ({time.perf_counter() - start:.0f}s)",
              flush=True)
