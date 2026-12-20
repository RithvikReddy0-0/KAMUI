"""Part (a), step 3: where does variant tolerance come from? (prediction P2)

Runs the three pre-registered tests that separate "induction tracks raw embedding
similarity" from "MLP0 (or another early component) builds the invariance":

1. Similarity gain.  Mean-centred cosine between a word's two variants, minus the
   same for the variant against other words in that form, measured context-free
   ([BOS, token]) on the raw embedding and after layers 0-5.
2. Correlation.  Per variant pair, Spearman correlation of tolerance T (from
   a1's trials) with raw-embedding similarity and with layer-0 similarity.
3. Path patching.  In a VARIANT run, at the query position, replace one term of
   the residual stream after layer 0 with the SAME run's value: the direct
   embedding term, attention 0's output, or MLP 0's output.  Layer 0 itself still
   sees the variant.  Recovery R = (patched - variant) / (same - variant).

Test 3 clarifies PREREG.md: patching the embedding *input* would turn the
VARIANT run into the SAME run, so it would recover 1.0 by construction.  The
test as intended is a path patch, decided before running.

    python sprint/a3_mechanism.py --model gpt2

Needs sprint/results/a1_<model>_trials.npz.  Writes sprint/results/a3_<model>.json.
"""

from __future__ import annotations

import argparse
import json
import random

import numpy as np
import torch
from scipy.stats import spearmanr
from transformer_lens import HookedTransformer

from a1_tolerance import FORMS, HALF, RESULTS, build_trials, find_words, ordinary_tokens

LAYERS = range(6)
COMPONENTS = {"embed": "hook_embed", "attn0": "blocks.0.hook_attn_out", "mlp0": "blocks.0.hook_mlp_out"}


def bootstrap(fn, n: int, seed: int = 0, n_boot: int = 2000) -> dict:
    rng = np.random.default_rng(seed)
    point = fn(np.arange(n))
    boots = [fn(rng.integers(0, n, n)) for _ in range(n_boot)]
    low, high = np.nanpercentile(boots, [2.5, 97.5])
    return dict(value=float(point), low=float(low), high=float(high))


def context_free(model, words, chosen):
    """Mean-centred, normalised vectors per layer for every variant token, alone after BOS."""
    tokens = [words[w][f] for w in chosen for f in FORMS]
    batch = torch.tensor([[model.tokenizer.bos_token_id, t] for t in tokens])
    names = {f"blocks.{l}.hook_resid_post" for l in LAYERS}
    _, cache = model.run_with_cache(batch, names_filter=lambda n: n in names)
    vectors = {"embed": model.W_E[torch.tensor(tokens)].float()}
    for layer in LAYERS:
        vectors[f"L{layer}"] = cache["resid_post", layer][:, 1].float()
    out = {}
    for name, v in vectors.items():
        v = v - v.mean(0)
        v = v / v.norm(dim=1, keepdim=True)
        out[name] = {tok: v[i] for i, tok in enumerate(tokens)}
    return out


def similarity_test(vectors, words, chosen):
    """Per word: mean over variant pairs of (cos(a1, a2) - mean cos(a1, other words' a2-form))."""
    per_word = {name: np.zeros(len(chosen)) for name in vectors}
    for name, vecs in vectors.items():
        for w_index, word in enumerate(chosen):
            gaps = []
            for f1 in FORMS:
                a1 = vecs[words[word][f1]]
                for f2 in FORMS:
                    if f2 == f1:
                        continue
                    others = torch.stack([vecs[words[o][f2]] for o in chosen if o != word])
                    gaps.append(float(a1 @ vecs[words[word][f2]]) - float((others @ a1).mean()))
            per_word[name][w_index] = np.mean(gaps)
    n = len(chosen)
    result = {name: bootstrap(lambda i, v=v: v[i].mean(), n) for name, v in per_word.items()}
    result["gain_L0_minus_embed"] = bootstrap(lambda i: (per_word["L0"][i] - per_word["embed"][i]).mean(), n)
    return result


def correlation_test(model_name, vectors, words, chosen):
    """Spearman rho of per-pair T with raw-embedding and with layer-0 similarity."""
    data = np.load(RESULTS / f"a1_{model_name}_trials.npz")
    meta, logprob = json.loads(str(data["meta"])), data["logprob"]
    sums: dict[tuple, dict[str, list[float]]] = {}
    for value, m in zip(logprob, meta, strict=True):
        key_same = (m["word"], m["form1"])
        if m["condition"] == "same":
            sums.setdefault(("same",) + key_same, {"v": []})["v"].append(value)
        elif m["condition"] in ("variant", "control"):
            sums.setdefault((m["condition"], m["word"], m["form1"], m["form2"]), {"v": []})["v"].append(value)
    rows = []  # (word, T_pair, sim_embed, sim_L0)
    for w_index, word in enumerate(chosen):
        for f1 in FORMS:
            s = np.mean(sums[("same", w_index, f1)]["v"])
            for f2 in FORMS:
                if f2 == f1:
                    continue
                v = np.mean(sums[("variant", w_index, f1, f2)]["v"])
                c = np.mean(sums[("control", w_index, f1, f2)]["v"])
                if abs(s - c) < 1e-6:
                    continue
                a1, a2 = words[word][f1], words[word][f2]
                rows.append((w_index, (v - c) / (s - c),
                             float(vectors["embed"][a1] @ vectors["embed"][a2]),
                             float(vectors["L0"][a1] @ vectors["L0"][a2])))
    rows_arr = np.array(rows)
    by_word = [np.where(rows_arr[:, 0] == w)[0] for w in range(len(chosen))]

    def rho(indices, column):
        picked = np.concatenate([by_word[i] for i in indices])
        return spearmanr(rows_arr[picked, 1], rows_arr[picked, column]).statistic

    n = len(chosen)
    return {
        "n_pairs": len(rows),
        "rho_embed": bootstrap(lambda i: rho(i, 2), n, n_boot=500),
        "rho_L0": bootstrap(lambda i: rho(i, 3), n, n_boot=500),
        "rho_L0_minus_embed": bootstrap(lambda i: rho(i, 3) - rho(i, 2), n, n_boot=500),
    }


def patching_test(model, words, chosen, pool, batch_size):
    """Path-patch one term of resid_post0 at the query position, from SAME into VARIANT."""
    bos = model.tokenizer.bos_token_id
    tokens, meta = build_trials(words, chosen, pool, bos, n_contexts=1)
    keep = [i for i, m in enumerate(meta) if m["condition"] in ("same", "variant")]
    tokens, meta = tokens[keep], [meta[i] for i in keep]
    query = [HALF + 1 + m["slot"] for m in meta]

    names = set(COMPONENTS.values())
    terms = {name: [] for name in COMPONENTS}
    logprob = np.zeros(len(meta))
    for start in range(0, len(meta), batch_size):
        logits, cache = model.run_with_cache(tokens[start : start + batch_size],
                                             names_filter=lambda n: n in names)
        for offset in range(logits.shape[0]):
            i = start + offset
            logprob[i] = logits[offset, query[i]].log_softmax(-1)[meta[i]["target"]].item()
            for name, hook in COMPONENTS.items():
                terms[name].append(cache[hook][offset, query[i]].clone())

    same_index = {(m["word"], m["form1"]): i for i, m in enumerate(meta) if m["condition"] == "same"}
    variants = [i for i, m in enumerate(meta) if m["condition"] == "variant"]
    # "all" patches every term at once.  That makes the query position's residual
    # identical to the SAME run, so it must recover exactly 1: a check on this code.
    patched = {name: np.zeros(len(variants)) for name in (*COMPONENTS, "all")}
    for name in patched:
        for start in range(0, len(variants), batch_size):
            chunk = variants[start : start + batch_size]
            parts = list(COMPONENTS) if name == "all" else [name]
            deltas = torch.stack([
                sum(terms[p][same_index[(meta[i]["word"], meta[i]["form1"])]] - terms[p][i] for p in parts)
                for i in chunk
            ])
            positions = torch.tensor([query[i] for i in chunk])

            def hook(resid, hook, deltas=deltas, positions=positions):
                resid[torch.arange(len(positions)), positions] += deltas
                return resid

            logits = model.run_with_hooks(tokens[chunk], fwd_hooks=[("blocks.0.hook_resid_post", hook)])
            for k, i in enumerate(chunk):
                patched[name][start + k] = logits[k, query[i]].log_softmax(-1)[meta[i]["target"]].item()

    word_of = np.array([meta[i]["word"] for i in variants])
    var_lp = logprob[variants]
    same_lp = np.array([logprob[same_index[(meta[i]["word"], meta[i]["form1"])]] for i in variants])
    by_word = [np.where(word_of == w)[0] for w in range(len(chosen))]

    def recovery(indices, name):
        picked = np.concatenate([by_word[i] for i in indices])
        return (patched[name][picked] - var_lp[picked]).mean() / (same_lp[picked] - var_lp[picked]).mean()

    n = len(chosen)
    out = {"n_variant_trials": len(variants),
           "gap_same_minus_variant": float((same_lp - var_lp).mean())}
    for name in patched:
        out[f"R_{name}"] = bootstrap(lambda i, name=name: recovery(i, name), n)
    out["R_embed_minus_mlp0"] = bootstrap(lambda i: recovery(i, "embed") - recovery(i, "mlp0"), n)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--n-words", type=int, default=200)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    model = HookedTransformer.from_pretrained(args.model, device="cpu")
    model.eval()

    words = find_words(model)
    chosen = sorted(words)
    random.Random(0).shuffle(chosen)
    chosen = chosen[: args.n_words]
    variant_ids = {i for w in words.values() for i in w.values()}
    pool = ordinary_tokens(model, variant_ids | set(model.tokenizer.all_special_ids))

    vectors = context_free(model, words, chosen)
    out = {"model": args.model, "n_words": len(chosen)}
    out["similarity"] = similarity_test(vectors, words, chosen)
    print("similarity gap by layer:", {k: round(v["value"], 3) for k, v in out["similarity"].items()}, flush=True)
    out["correlation"] = correlation_test(args.model, vectors, words, chosen)
    print("correlation:", json.dumps(out["correlation"]), flush=True)
    out["patching"] = patching_test(model, words, chosen, pool, args.batch)
    print("patching:", json.dumps(out["patching"]), flush=True)

    path = RESULTS / f"a3_{args.model}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
