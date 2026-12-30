"""Gate diagnosis 1 for part (b): can KAMUI learn plain induction at all?

Run with the system Python for KAMUI, and with sprint/.venv for TransformerLens.

Can a 2-layer model learn plain induction? KAMUI vs a same-size TransformerLens model.

Task: sequences [r1..r16][r1..r16] of random tokens.  The second half is predictable
only by induction.  Prints second-half loss (chance = ln(64) = 4.16) as training goes.

    python induction_check.py kamui
    python induction_check.py tl
"""
import sys
from pathlib import Path
import time

import torch
import torch.nn.functional as F

which = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
VOCAB, HALF, BATCH = 64, 16, 32
torch.manual_seed(0)
torch.set_num_threads(3)


def batch(gen):
    first = torch.randint(0, VOCAB, (BATCH, HALF), generator=gen)
    seq = torch.cat([first, first], dim=1)
    return seq[:, :-1], seq[:, 1:]


if which == "kamui":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kamui.model.config import ModelConfig
    from kamui.model.transformer import KAMUITransformer

    model = KAMUITransformer(ModelConfig(n_layers=2, d_model=64, n_heads=4, d_ff=256, vocab_size=VOCAB,
                                         context_length=64, positional_encoding=sys.argv[3] if len(sys.argv) > 3 else "learned"))

    def logits_of(x):
        return model(x)
else:
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    model = HookedTransformer(HookedTransformerConfig(n_layers=2, d_model=64, n_heads=4, d_head=16, d_mlp=256,
                                                      d_vocab=VOCAB, n_ctx=64, act_fn="gelu", normalization_type="LN"))

    def logits_of(x):
        return model(x)

opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
gen = torch.Generator().manual_seed(0)
start = time.perf_counter()
for step in range(1, steps + 1):
    x, y = batch(gen)
    logits = logits_of(x)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 500 == 0:
        with torch.no_grad():
            x, y = batch(torch.Generator().manual_seed(999))
            lg = logits_of(x)
            second = F.cross_entropy(lg[:, HALF:].reshape(-1, VOCAB), y[:, HALF:].reshape(-1)).item()
        print(f"{which} step {step}: second-half loss {second:.3f} ({time.perf_counter() - start:.0f}s)", flush=True)
