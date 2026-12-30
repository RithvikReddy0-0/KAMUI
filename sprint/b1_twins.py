"""Part (b): does sharing statistics between a word's two forms create variant tolerance?

Tests predictions P3 and P4 of PREREG.md with KAMUI's own transformer.

Each word identity k has two forms, two separate token IDs.  Half of each batch is
statistics rows, the other half lookup rows:
    - statistics: word tokens, each followed by a token from its form's successor
      distribution;
    - lookup: eight key-value pairs, then all eight queried "QUERY key -> value" in a
      random order.  A key is always queried in the form it was defined in, so
      cross-form lookup is never trained.

The two kinds are in separate rows because, mixed into one row, only 4 of 48 tokens
rewarded lookup, and a key's successors in the statistics competed with its value.
That version stayed at chance on same-form lookup (the pre-registered gate), so it
was changed before any cross-form result was looked at.

The twins differ only in the statistics:
    unrelated   each form has its own successor distribution
    mixed       half the words share one distribution between forms, half don't
    shared      both forms share one distribution
    normalized  both forms are one token ID (the ceiling, T = 1 by construction)

At test, the last query asks for a key in its SAME form, its other form (VARIANT),
or as a word not in the episode (CONTROL), and T = (V - C) / (S - C) on the log-
probability of the right value.

STATUS: fails the pre-registered gate on a laptop CPU (see LOG.md), so no
cross-form T has been computed.

    python sprint/b1_twins.py --gate-only      # same-form accuracy only, for tuning
    python sprint/b1_twins.py                  # every twin, 5 seeds, with T

Writes sprint/results/b1.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kamui.model.config import ModelConfig  # noqa: E402
from kamui.model.transformer import KAMUITransformer  # noqa: E402
from kamui.training import Trainer, TrainingConfig  # noqa: E402

RESULTS = Path(__file__).parent / "results"

K = 40  # word identities, each with two forms
N_SUCCESSORS = 40
N_VALUES = 40
STATS_PAIRS = 20
PAIRS = 8
BATCH = 32
SUCCESSOR_PROBS = np.array([0.6, 0.3, 0.1])

FIRST_SUCCESSOR = 2 * K
FIRST_VALUE = FIRST_SUCCESSOR + N_SUCCESSORS
QUERY = FIRST_VALUE + N_VALUES
VOCAB = QUERY + 1
TWINS = ("unrelated", "mixed", "shared", "normalized")


@dataclass
class World:
    """The statistics one twin is trained on."""

    twin: str
    successors: dict[tuple[int, int], np.ndarray] = field(default_factory=dict)
    shared_words: set[int] = field(default_factory=set)

    def token(self, word: int, form: int) -> int:
        return 2 * word + (0 if self.twin == "normalized" else form)


def make_world(twin: str, seed: int) -> World:
    """Successor distributions depend only on the seed, so twins differ only in sharing."""
    rng = np.random.default_rng(1000 + seed)
    shared = {"unrelated": set(), "mixed": set(range(K // 2))}.get(twin, set(range(K)))
    world = World(twin, shared_words=shared)
    for word in range(K):
        first = rng.choice(N_SUCCESSORS, 3, replace=False) + FIRST_SUCCESSOR
        second = rng.choice(N_SUCCESSORS, 3, replace=False) + FIRST_SUCCESSOR
        world.successors[(word, 0)] = first
        world.successors[(word, 1)] = first if word in shared else second
    return world


def successor_table(world: World) -> np.ndarray:
    table = np.zeros((K, 2, 3), dtype=np.int64)
    for (word, form), successors in world.successors.items():
        table[word, form] = successors
    return table


def statistics_rows(world: World, rng: np.random.Generator, n: int) -> np.ndarray:
    words = rng.integers(K, size=(n, STATS_PAIRS))
    forms = rng.integers(2, size=(n, STATS_PAIRS))
    pick = rng.choice(3, size=(n, STATS_PAIRS), p=SUCCESSOR_PROBS)
    tokens = 2 * words + (0 if world.twin == "normalized" else forms)
    successors = successor_table(world)[words, forms, pick]
    return np.stack([tokens, successors], axis=2).reshape(n, -1)


def definitions(world: World, rng: np.random.Generator, n: int):
    """n rows of PAIRS key-value pairs; returns (tokens, key tokens, values)."""
    keys = np.argsort(rng.random((n, K)), axis=1)[:, :PAIRS]
    forms = rng.integers(2, size=(n, PAIRS))
    key_tokens = 2 * keys + (0 if world.twin == "normalized" else forms)
    values = np.argsort(rng.random((n, N_VALUES)), axis=1)[:, :PAIRS] + FIRST_VALUE
    return np.stack([key_tokens, values], axis=2).reshape(n, -1), keys, forms, values


def lookup_rows(world: World, rng: np.random.Generator, n: int) -> np.ndarray:
    tokens, keys, forms, values = definitions(world, rng, n)
    order = np.argsort(rng.random((n, PAIRS)), axis=1)
    rows = np.arange(n)[:, None]
    key_tokens = (2 * keys + (0 if world.twin == "normalized" else forms))[rows, order]
    queries = np.stack([np.full((n, PAIRS), QUERY), key_tokens, values[rows, order]], axis=2).reshape(n, -1)
    return np.concatenate([tokens, queries], axis=1)


class Batches:
    """An endless stream of fresh batches: half statistics rows, half lookup rows."""

    def __init__(self, world: World, seed: int) -> None:
        self.world, self.rng = world, np.random.default_rng(seed)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        while True:
            half = BATCH // 2
            rows = torch.from_numpy(np.concatenate([statistics_rows(self.world, self.rng, half),
                                                    lookup_rows(self.world, self.rng, half)]))
            yield rows[:, :-1], rows[:, 1:]


def test_episodes(world: World, n: int, seed: int):
    """Lookup episodes whose last query is in each condition."""
    rng = np.random.default_rng(50_000 + seed)
    tokens, keys, forms, values = definitions(world, rng, n)
    rows_index = np.arange(n)
    target = rng.integers(PAIRS, size=n)
    # The other seven pairs are queried first, in a random order.
    order = np.argsort(rng.random((n, PAIRS)) + (np.arange(PAIRS) == target[:, None]), axis=1)[:, : PAIRS - 1]
    key_tokens = 2 * keys + (0 if world.twin == "normalized" else forms)
    earlier = np.stack([np.full((n, PAIRS - 1), QUERY), key_tokens[rows_index[:, None], order],
                        values[rows_index[:, None], order]], axis=2).reshape(n, -1)
    key, form = keys[rows_index, target], forms[rows_index, target]
    absent = np.array([rng.choice(np.setdiff1d(np.arange(K), keys[i])) for i in range(n)])
    base = np.concatenate([tokens, earlier, np.full((n, 1), QUERY)], axis=1)
    rows = {
        "same": np.concatenate([base, world_token(world, key, form)[:, None]], axis=1),
        "variant": np.concatenate([base, world_token(world, key, 1 - form)[:, None]], axis=1),
        "control": np.concatenate([base, world_token(world, absent, 1 - form)[:, None]], axis=1),
    }
    shared = np.isin(key, list(world.shared_words))
    return ({c: torch.from_numpy(r) for c, r in rows.items()},
            torch.from_numpy(values[rows_index, target]), shared)


def world_token(world: World, words: np.ndarray, forms: np.ndarray) -> np.ndarray:
    return 2 * words + (0 if world.twin == "normalized" else forms)


@torch.no_grad()
def evaluate(model: KAMUITransformer, world: World, seed: int, n: int = 1000) -> dict:
    model.eval()
    rows, targets, shared = test_episodes(world, n, seed)
    logprob, correct = {}, {}
    for condition, tokens in rows.items():
        last = model(tokens)[:, -1].log_softmax(-1)
        logprob[condition] = last[torch.arange(n), targets].numpy()
        correct[condition] = (last.argmax(-1) == targets).float().numpy()
    return {"logprob": logprob, "accuracy": {c: float(v.mean()) for c, v in correct.items()}, "shared": shared}


def tolerance(logprob: dict[str, np.ndarray], mask: np.ndarray | None = None) -> float:
    pick = (lambda v: v) if mask is None else (lambda v: v[mask])
    s, v, c = (float(pick(logprob[k]).mean()) for k in ("same", "variant", "control"))
    return (v - c) / (s - c)


def train(twin: str, seed: int, steps: int) -> tuple[KAMUITransformer, World, float]:
    world = make_world(twin, seed)
    torch.manual_seed(seed)  # same initial weights for every twin with this seed
    config = ModelConfig(n_layers=2, d_model=64, n_heads=4, d_ff=256, vocab_size=VOCAB, context_length=64)
    model = KAMUITransformer(config)
    start = time.perf_counter()
    Trainer(
        model,
        Batches(world, seed),
        config=TrainingConfig(max_lr=3e-3, warmup_steps=100, max_steps=steps + 1),
    ).train(steps)
    return model, world, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-only", action="store_true", help="report same-form accuracy only")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=3000)
    args = parser.parse_args()

    out: dict = {"steps": args.steps, "seeds": args.seeds, "runs": []}
    for seed in range(args.seeds):
        for twin in TWINS:
            model, world, seconds = train(twin, seed, args.steps)
            result = evaluate(model, world, seed)
            run = {"twin": twin, "seed": seed, "seconds": round(seconds, 1),
                   "same_accuracy": result["accuracy"]["same"]}
            if not args.gate_only:
                run["accuracy"] = result["accuracy"]
                run["T"] = tolerance(result["logprob"])
                run["means"] = {c: float(v.mean()) for c, v in result["logprob"].items()}
                if twin == "mixed":
                    run["T_shared_words"] = tolerance(result["logprob"], result["shared"])
                    run["T_unrelated_words"] = tolerance(result["logprob"], ~result["shared"])
            out["runs"].append(run)
            print(json.dumps(run), flush=True)

    RESULTS.mkdir(exist_ok=True)
    name = "b1_gate.json" if args.gate_only else "b1.json"
    (RESULTS / name).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", RESULTS / name)


if __name__ == "__main__":
    main()
