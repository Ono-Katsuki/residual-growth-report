# ================================================================
# Residual Growth Follow-up Experiments for Colab
# ================================================================
# Compare drop sensitivity across drop modes (last-k, middle-k,
# evenly-spaced, random-k) and analytical branch rescaling
# (MLP only, Attention only, Both).
# Evaluate on WikiText-2, AG News, and optionally LAMBADA.
# ================================================================

# !pip install -q transformers accelerate datasets scipy pandas

from __future__ import annotations

import gc
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer

# -----------------------------
# Colab / environment setup
# -----------------------------
try:
    from google.colab import userdata  # type: ignore
    hf_token = userdata.get("HF_TOKEN")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
except Exception:
    pass

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTDIR = "/content/residual_followup"
os.makedirs(OUTDIR, exist_ok=True)

# -----------------------------
# User config
# -----------------------------
# Start small on Colab. Add/remove models as needed.
MODELS: List[str] = [
    "Qwen/Qwen3-0.6B-Base",
    "Qwen/Qwen3-1.7B-Base",
    "google/gemma-3-1b-pt",
    "HuggingFaceTB/SmolLM2-1.7B",
    "openai-community/gpt2-xl",
    "EleutherAI/pythia-2.8b",
    "tiiuae/Falcon-H1-1.5B-Base",
    "allenai/OLMo-2-0425-1B",
]

# Extra family-controlled bundle (optional)
FAMILY_MODELS: Dict[str, List[str]] = {
    "Qwen3": [
        "Qwen/Qwen3-0.6B-Base",
        "Qwen/Qwen3-1.7B-Base",
    ],
    "Pythia": [
        "EleutherAI/pythia-1b",
        "EleutherAI/pythia-2.8b",
    ],
    "GPT2": [
        "openai-community/gpt2-large",
        "openai-community/gpt2-xl",
    ],
}

RUN_FAMILY_MODELS = False   # set True to use flattened FAMILY_MODELS instead of MODELS
MAX_LEN = 256
CAL_CHUNKS = 96
EVAL_CHUNKS = 64
RESIDUAL_MEASURE_CHUNKS = 10
DROP_FRACS = [0.1, 0.2, 0.3]
DROP_RANDOM_REPEATS = 3
ALPHA_CLAMP = (0.1, 3.0)
DTYPE = torch.bfloat16

# Datasets chosen to keep Colab practical.
# - wikitext-2: standard LM PPL
# - ag_news: stable small text corpus available on modern datasets
# - lambada: optional; skipped automatically if unavailable
DATASETS_TO_RUN = ["wikitext2", "ag_news", "lambada"]

# -----------------------------
# Dataset prep
# -----------------------------
_DATA_CACHE: Dict[str, dict] = {}

def safe_load_dataset(name: str, *args, **kwargs):
    try:
        return load_dataset(name, *args, **kwargs)
    except Exception as e:
        print(f"WARNING: failed to load dataset {name} {args if args else ''}: {e}")
        return None


def load_all_datasets() -> Dict[str, dict]:
    datasets_map = {}
    if "wikitext2" in DATASETS_TO_RUN:
        ds = safe_load_dataset("wikitext", "wikitext-2-raw-v1")
        if ds is not None:
            datasets_map["wikitext2"] = ds
    if "ag_news" in DATASETS_TO_RUN:
        ds = safe_load_dataset("ag_news")
        if ds is not None:
            datasets_map["ag_news"] = ds
    if "lambada" in DATASETS_TO_RUN:
        ds = safe_load_dataset("lambada", "plain_text")
        if ds is not None:
            datasets_map["lambada"] = ds
    return datasets_map


def prepare_chunks(split_text: Sequence[str], tokenizer, max_len: int, max_chunks: int) -> List[torch.Tensor]:
    chunks: List[torch.Tensor] = []
    for t in split_text:
        if not t or len(t.strip()) < 20:
            continue
        ids = tokenizer.encode(t, add_special_tokens=False)
        if len(ids) < max_len + 1:
            continue
        for i in range(0, len(ids) - max_len, max_len):
            piece = ids[i:i + max_len]
            if len(piece) == max_len:
                chunks.append(torch.tensor(piece, dtype=torch.long).unsqueeze(0).to(DEV))
                if len(chunks) >= max_chunks:
                    return chunks
    return chunks


def prepare_lambada_chunks(split_text: Sequence[str], tokenizer, max_len: int, max_chunks: int) -> List[torch.Tensor]:
    # Keep implementation simple: treat as LM PPL over the whole sequence.
    chunks: List[torch.Tensor] = []
    for t in split_text:
        if not t or len(t.strip()) < 20:
            continue
        ids = tokenizer.encode(t, add_special_tokens=False)
        if len(ids) < 32:
            continue
        ids = ids[:max_len]
        if len(ids) >= 32:
            chunks.append(torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(DEV))
            if len(chunks) >= max_chunks:
                return chunks
    return chunks


def build_eval_sets(tokenizer) -> Dict[str, Dict[str, List[torch.Tensor]]]:
    global _DATA_CACHE
    if not _DATA_CACHE:
        print("Loading datasets...")
        _DATA_CACHE = load_all_datasets()

    out: Dict[str, Dict[str, List[torch.Tensor]]] = {}
    for name in DATASETS_TO_RUN:
        if name not in _DATA_CACHE:
            print(f"Skipping dataset {name}: unavailable in this environment")
            continue
        ds = _DATA_CACHE[name]
        if name == "wikitext2":
            out[name] = {
                "cal": prepare_chunks(ds["train"]["text"], tokenizer, MAX_LEN, CAL_CHUNKS),
                "eval": prepare_chunks(ds["test"]["text"], tokenizer, MAX_LEN, EVAL_CHUNKS),
            }
        elif name == "ag_news":
            out[name] = {
                "cal": prepare_chunks(ds["train"]["text"], tokenizer, MAX_LEN, CAL_CHUNKS),
                "eval": prepare_chunks(ds["test"]["text"], tokenizer, MAX_LEN, EVAL_CHUNKS),
            }
        elif name == "lambada":
            out[name] = {
                "cal": prepare_lambada_chunks(ds["validation"]["text"], tokenizer, MAX_LEN, min(CAL_CHUNKS, 64)),
                "eval": prepare_lambada_chunks(ds["test"]["text"], tokenizer, MAX_LEN, EVAL_CHUNKS),
            }
    return out

# -----------------------------
# Model structure helpers
# -----------------------------
def find_layers(model):
    for path in [
        "model.layers",
        "model.model.layers",
        "transformer.h",
        "gpt_neox.layers",
        "model.decoder.layers",
        "backbone.layers",
        "transformer.blocks",
    ]:
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            return list(obj), path
        except AttributeError:
            continue
    return None, None


def find_mlp(layer):
    for attr in ["mlp", "feed_forward", "ffn", "ff", "mixer"]:
        if hasattr(layer, attr):
            return getattr(layer, attr)
    return None


def find_attn(layer):
    for attr in ["self_attn", "attn", "attention", "mha"]:
        if hasattr(layer, attr):
            return getattr(layer, attr)
    return None

# -----------------------------
# Metrics and interventions
# -----------------------------
@torch.no_grad()
def measure_ppl(model, data_ids: Sequence[torch.Tensor]) -> float:
    total_nll = 0.0
    total_tok = 0
    for ids in data_ids:
        logits = model(ids).logits[:, :-1, :]
        labels = ids[:, 1:]
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            reduction="sum",
        )
        total_nll += float(nll.item())
        total_tok += int(labels.numel())
    return float(np.exp(total_nll / max(total_tok, 1)))


def measure_residual_profile(model, layers: List[torch.nn.Module], probe_ids: Sequence[torch.Tensor]) -> Dict[int, float]:
    res_norms: Dict[int, List[float]] = {}
    hooks = []

    def make_res_hook(li: int):
        def fn(module, inp, out):
            x = inp[0] if isinstance(inp, tuple) else inp
            res_norms.setdefault(li, []).append(float(x.float().norm(dim=-1).mean().item()))
        return fn

    for li in range(len(layers)):
        hooks.append(layers[li].register_forward_hook(make_res_hook(li)))

    with torch.no_grad():
        for ids in probe_ids[:RESIDUAL_MEASURE_CHUNKS]:
            model(ids)

    for h in hooks:
        h.remove()

    return {li: float(np.mean(vals)) for li, vals in res_norms.items()}


class LayerDropper:
    def __init__(self):
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []
        self.skip_layers: set[int] = set()

    def _make_hook(self, li: int):
        def hook_fn(module, inputs, output):
            if li not in self.skip_layers:
                return output
            x = inputs[0] if isinstance(inputs, tuple) else inputs
            if isinstance(output, tuple):
                return (x,) + output[1:]
            return x
        return hook_fn

    def attach(self, layers: List[torch.nn.Module]):
        self.remove()
        for li in range(len(layers)):
            self.hooks.append(layers[li].register_forward_hook(self._make_hook(li)))

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def set_skip_layers(self, indices: Sequence[int]):
        self.skip_layers = set(int(i) for i in indices)


def pick_drop_indices(mode: str, n_layers: int, n_drop: int, seed: int = 0) -> List[int]:
    if n_drop <= 0:
        return []
    if n_drop >= n_layers:
        return list(range(n_layers))

    if mode == "last":
        return list(range(n_layers - n_drop, n_layers))
    if mode == "middle":
        start = max(0, (n_layers - n_drop) // 2)
        return list(range(start, start + n_drop))
    if mode == "even":
        pts = np.linspace(0, n_layers - 1, num=n_drop)
        uniq = sorted({int(round(x)) for x in pts})
        # Fill if rounding created collisions.
        if len(uniq) < n_drop:
            for i in range(n_layers):
                if i not in uniq:
                    uniq.append(i)
                    if len(uniq) == n_drop:
                        break
            uniq = sorted(uniq)
        return uniq[:n_drop]
    if mode == "random":
        rng = random.Random(seed)
        idx = list(range(n_layers))
        rng.shuffle(idx)
        return sorted(idx[:n_drop])
    raise ValueError(f"Unknown drop mode: {mode}")


class BranchRescaler:
    def __init__(self, n_layers: int, branch: str):
        self.n_layers = n_layers
        self.branch = branch  # mlp | attn | both
        self.alphas = [1.0] * n_layers
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(self, li: int):
        def hook_fn(module, inputs, output):
            a = self.alphas[li]
            if isinstance(output, tuple):
                return (output[0] * a,) + output[1:]
            return output * a
        return hook_fn

    def attach(self, layers: List[torch.nn.Module]):
        self.remove()
        for li, layer in enumerate(layers):
            if self.branch in ("mlp", "both"):
                mlp = find_mlp(layer)
                if mlp is not None:
                    self.hooks.append(mlp.register_forward_hook(self._make_hook(li)))
            if self.branch in ("attn", "both"):
                attn = find_attn(layer)
                if attn is not None:
                    self.hooks.append(attn.register_forward_hook(self._make_hook(li)))

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []


def compute_normeq_alphas(res_norms: Dict[int, float], n_layers: int, clamp: Tuple[float, float]) -> Tuple[List[float], float]:
    r0 = max(res_norms.get(0, 1.0), 1e-8)
    rN = max(res_norms.get(n_layers - 1, r0), 1e-8)
    actual_rg = rN / r0
    ideal_growth = actual_rg ** (1.0 / max(n_layers, 1))
    lo, hi = clamp
    alphas = [1.0] * n_layers
    for li in range(1, n_layers):
        prev = max(res_norms.get(li - 1, 1.0), 1e-8)
        cur = max(res_norms.get(li, prev), 1e-8)
        step = cur / prev
        alphas[li] = float(np.clip(ideal_growth / step, lo, hi))
    return alphas, actual_rg

# -----------------------------
# Experiment runner
# -----------------------------
@dataclass
class DropResult:
    dataset: str
    split: str
    mode: str
    frac: float
    n_drop: int
    repeat: int
    ppl: float
    delta_pct: float
    skip_layers: List[int]

@dataclass
class RescaleResult:
    dataset: str
    split: str
    branch: str
    ppl: float
    delta_pct: float


@dataclass
class ModelResult:
    model: str
    layer_path: str
    n_layers: int
    residual_growth: float
    residual_norms: Dict[int, float]
    baseline_ppl: Dict[str, Dict[str, float]]
    drop_results: List[dict]
    rescale_results: List[dict]
    time_sec: float


def flatten_model_list() -> List[str]:
    if not RUN_FAMILY_MODELS:
        return MODELS
    out = []
    for family in FAMILY_MODELS.values():
        out.extend(family)
    # deduplicate while preserving order
    seen = set()
    uniq = []
    for m in out:
        if m not in seen:
            uniq.append(m)
            seen.add(m)
    return uniq


def run_for_model(model_name: str) -> Optional[ModelResult]:
    print("\n" + "=" * 88)
    print(model_name)
    print("=" * 88)
    t0 = time.time()

    try:
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=DTYPE,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        if not torch.cuda.is_available():
            model = model.to(DEV)
        model.eval()
    except Exception as e:
        print(f"SKIP load error: {e}")
        return None

    try:
        layers, layer_path = find_layers(model)
        if layers is None:
            print("SKIP: layers not found")
            return None
        n_layers = len(layers)
        print(f"Layers: {n_layers}  path={layer_path}")

        eval_sets = build_eval_sets(tok)
        if not eval_sets:
            print("SKIP: no eval sets")
            return None

        # Baselines
        baseline_ppl: Dict[str, Dict[str, float]] = {}
        for dname, dsplit in eval_sets.items():
            baseline_ppl[dname] = {}
            for split_name, ids in dsplit.items():
                if len(ids) == 0:
                    continue
                ppl = measure_ppl(model, ids)
                baseline_ppl[dname][split_name] = ppl
                print(f"Baseline {dname}/{split_name}: PPL={ppl:.2f} on {len(ids)} chunks")

        # Use wikitext2 cal if available, else first available cal split for residual profile.
        probe_ids = None
        for candidate in ["wikitext2", "ag_news", "lambada"]:
            if candidate in eval_sets and len(eval_sets[candidate].get("cal", [])) > 0:
                probe_ids = eval_sets[candidate]["cal"]
                break
        if probe_ids is None:
            print("SKIP: no calibration ids")
            return None

        residual_norms = measure_residual_profile(model, layers, probe_ids)
        alphas, rg = compute_normeq_alphas(residual_norms, n_layers, ALPHA_CLAMP)
        print(f"Residual growth: {rg:.2f}x")

        # ---- Drop experiments ----
        drop_results: List[DropResult] = []
        dropper = LayerDropper()
        dropper.attach(layers)
        try:
            for frac in DROP_FRACS:
                n_drop = int(round(n_layers * frac))
                for mode in ["last", "middle", "even", "random"]:
                    repeats = DROP_RANDOM_REPEATS if mode == "random" else 1
                    for rep in range(repeats):
                        idx = pick_drop_indices(mode, n_layers, n_drop, seed=SEED + rep)
                        dropper.set_skip_layers(idx)
                        for dname, dsplit in eval_sets.items():
                            if "eval" not in dsplit or len(dsplit["eval"]) == 0:
                                continue
                            ppl = measure_ppl(model, dsplit["eval"])
                            base = baseline_ppl[dname]["eval"]
                            delta = (ppl - base) / max(base, 1e-8) * 100.0
                            drop_results.append(DropResult(
                                dataset=dname,
                                split="eval",
                                mode=mode,
                                frac=frac,
                                n_drop=n_drop,
                                repeat=rep,
                                ppl=float(ppl),
                                delta_pct=float(delta),
                                skip_layers=idx,
                            ))
                            print(f"Drop {mode:>6} {frac*100:>4.0f}% {dname:<9} PPL={ppl:>8.2f} Δ={delta:>+7.2f}%")
        finally:
            dropper.remove()

        # ---- Branch rescaling ----
        rescale_results: List[RescaleResult] = []
        for branch in ["mlp", "attn", "both"]:
            rescaler = BranchRescaler(n_layers, branch)
            rescaler.alphas = alphas
            rescaler.attach(layers)
            try:
                for dname, dsplit in eval_sets.items():
                    for split_name in ["cal", "eval"]:
                        ids = dsplit.get(split_name, [])
                        if len(ids) == 0:
                            continue
                        ppl = measure_ppl(model, ids)
                        base = baseline_ppl[dname][split_name]
                        delta = (ppl - base) / max(base, 1e-8) * 100.0
                        rescale_results.append(RescaleResult(
                            dataset=dname,
                            split=split_name,
                            branch=branch,
                            ppl=float(ppl),
                            delta_pct=float(delta),
                        ))
                        print(f"Rescale {branch:>4} {dname}/{split_name}: PPL={ppl:>8.2f} Δ={delta:>+7.2f}%")
            finally:
                rescaler.remove()

        elapsed = time.time() - t0
        result = ModelResult(
            model=model_name,
            layer_path=layer_path,
            n_layers=n_layers,
            residual_growth=float(rg),
            residual_norms={int(k): float(v) for k, v in residual_norms.items()},
            baseline_ppl={k: {sk: float(sv) for sk, sv in v.items()} for k, v in baseline_ppl.items()},
            drop_results=[asdict(x) for x in drop_results],
            rescale_results=[asdict(x) for x in rescale_results],
            time_sec=float(elapsed),
        )
        print(f"Done in {elapsed:.1f}s")
        return result

    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None

    finally:
        try:
            del model
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Optional aggressive HF cache cleanup for small Colab disks.
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
        cache_name = "models--" + model_name.replace("/", "--")
        cache_path = os.path.join(cache_dir, cache_name)
        if os.path.exists(cache_path):
            try:
                shutil.rmtree(cache_path)
                print(f"Cache cleaned: {cache_name}")
            except Exception:
                pass

# -----------------------------
# Aggregate analysis helpers
# -----------------------------
def make_tables(results: List[ModelResult]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows_main = []
    rows_drop = []
    rows_rescale = []

    for r in results:
        rows_main.append({
            "model": r.model,
            "n_layers": r.n_layers,
            "residual_growth": r.residual_growth,
            "time_sec": r.time_sec,
        })
        for d in r.drop_results:
            rows_drop.append({"model": r.model, "residual_growth": r.residual_growth, **d})
        for rr in r.rescale_results:
            rows_rescale.append({"model": r.model, "residual_growth": r.residual_growth, **rr})

    return pd.DataFrame(rows_main), pd.DataFrame(rows_drop), pd.DataFrame(rows_rescale)


def summarize_correlations(df_drop: pd.DataFrame, df_rescale: pd.DataFrame) -> dict:
    summary = {}

    if len(df_drop) > 0:
        # Average random repeats first so each model contributes once per condition.
        drop_avg = (
            df_drop.groupby(["model", "residual_growth", "dataset", "mode", "frac"], as_index=False)["delta_pct"]
            .mean()
        )
        for dataset in sorted(drop_avg["dataset"].unique()):
            for mode in ["last", "middle", "even", "random"]:
                for frac in sorted(drop_avg["frac"].unique()):
                    sub = drop_avg[(drop_avg["dataset"] == dataset) & (drop_avg["mode"] == mode) & (drop_avg["frac"] == frac)]
                    if len(sub) >= 4:
                        rho, p = spearmanr(sub["residual_growth"], sub["delta_pct"])
                        summary[f"drop::{dataset}::{mode}::{frac}"] = {
                            "n": int(len(sub)),
                            "rho": None if math.isnan(rho) else float(rho),
                            "p": None if math.isnan(p) else float(p),
                        }

    if len(df_rescale) > 0:
        res_eval = df_rescale[df_rescale["split"] == "eval"]
        for dataset in sorted(res_eval["dataset"].unique()):
            for branch in ["mlp", "attn", "both"]:
                sub = res_eval[(res_eval["dataset"] == dataset) & (res_eval["branch"] == branch)]
                if len(sub) >= 4:
                    rho, p = spearmanr(sub["residual_growth"], sub["delta_pct"])
                    summary[f"rescale::{dataset}::{branch}"] = {
                        "n": int(len(sub)),
                        "rho": None if math.isnan(rho) else float(rho),
                        "p": None if math.isnan(p) else float(p),
                    }

    return summary

# -----------------------------
# Main
# -----------------------------
all_model_results: List[ModelResult] = []
for model_name in flatten_model_list():
    result = run_for_model(model_name)
    if result is None:
        continue
    all_model_results.append(result)

    per_model_path = os.path.join(OUTDIR, model_name.replace("/", "__") + ".json")
    with open(per_model_path, "w") as f:
        json.dump(asdict(result), f, indent=2)

main_df, drop_df, rescale_df = make_tables(all_model_results)
summary = summarize_correlations(drop_df, rescale_df)

main_csv = os.path.join(OUTDIR, "summary_main.csv")
drop_csv = os.path.join(OUTDIR, "summary_drop.csv")
rescale_csv = os.path.join(OUTDIR, "summary_rescale.csv")
summary_json = os.path.join(OUTDIR, "correlations.json")
all_json = os.path.join(OUTDIR, "all_results.json")

main_df.to_csv(main_csv, index=False)
drop_df.to_csv(drop_csv, index=False)
rescale_df.to_csv(rescale_csv, index=False)
with open(summary_json, "w") as f:
    json.dump(summary, f, indent=2)
with open(all_json, "w") as f:
    json.dump([asdict(x) for x in all_model_results], f, indent=2)

print("\n" + "=" * 88)
print("MAIN SUMMARY")
print("=" * 88)
if len(main_df) > 0:
    print(main_df.sort_values("residual_growth", ascending=False).to_string(index=False))

print("\n" + "=" * 88)
print("CORRELATIONS")
print("=" * 88)
for k, v in sorted(summary.items()):
    rho = v.get("rho")
    p = v.get("p")
    print(f"{k:40s}  n={v['n']:>2}  rho={rho if rho is not None else 'nan':>7}  p={p if p is not None else 'nan'}")

zip_path = shutil.make_archive("/content/residual_followup", "zip", OUTDIR)
print(f"\nSaved to: {OUTDIR}")
print(f"ZIP: {zip_path}")

try:
    from google.colab import files  # type: ignore
    files.download(zip_path)
except Exception:
    pass
