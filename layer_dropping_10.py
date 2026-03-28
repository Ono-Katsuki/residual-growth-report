# ================================================================
# Layer Dropping Experiment
# ================================================================
# Skip the last N layers via forward hooks (replace output with
# input) and measure PPL.
# Drop fractions: [0%, 10%, 20%, 30%, 40%, 50%] per model.
# ================================================================

# !pip install -q transformers accelerate datasets

from google.colab import userdata
import os
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")

import torch, torch.nn.functional as F
import numpy as np, time, json, gc, shutil
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

DEV = torch.device("cuda")
OUTDIR = "/content/layer_dropping"
os.makedirs(OUTDIR, exist_ok=True)

# === WikiText-2 ===
print("Loading WikiText-2...")
ds = load_dataset("wikitext", "wikitext-2-raw-v1")

def prepare_chunks(split_text, tokenizer, max_len=256, max_chunks=100):
    chunks = []
    for t in split_text:
        if len(t.strip()) < 50:
            continue
        ids = tokenizer.encode(t, add_special_tokens=False)
        for i in range(0, len(ids) - max_len, max_len):
            chunks.append(torch.tensor(ids[i:i+max_len]).unsqueeze(0).to(DEV))
            if len(chunks) >= max_chunks:
                return chunks
    return chunks

# === 10 models ===
MODELS = [
    ("Qwen/Qwen3-1.7B-Base",           2747),
    ("Qwen/Qwen3-0.6B-Base",           1232),
    ("google/gemma-3-1b-pt",             973),
    ("HuggingFaceTB/SmolLM2-1.7B",       929),
    ("Qwen/Qwen2.5-3B",                  452),
    ("openai-community/gpt2-xl",          321),
    ("EleutherAI/pythia-2.8b",            219),
    ("bigscience/bloom-1b1",                6),
    ("tiiuae/Falcon-H1-1.5B-Base",          9),
    ("allenai/OLMo-2-0425-1B",              5),
]

DROP_FRACS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

# === Layer structure detection ===
def find_layers(model):
    for attr in ["model.layers", "transformer.h", "gpt_neox.layers",
                 "model.decoder.layers", "backbone.layers"]:
        obj = model
        try:
            for part in attr.split("."):
                obj = getattr(obj, part)
            return list(obj), attr
        except AttributeError:
            continue
    return None, None

# === Layer Dropping ===
class LayerDropper:
    def __init__(self):
        self.hooks = []
        self.skip_layers = set()

    def _make_hook(self, li):
        def hook_fn(module, input, output):
            if li in self.skip_layers:
                x = input[0] if isinstance(input, tuple) else input
                if isinstance(output, tuple):
                    return (x,) + output[1:]
                return x
            return output
        return hook_fn

    def attach(self, layers):
        self.remove()
        for li in range(len(layers)):
            self.hooks.append(layers[li].register_forward_hook(self._make_hook(li)))

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def set_drop_last_n(self, n_layers_total, n_drop):
        self.skip_layers = set(range(n_layers_total - n_drop, n_layers_total))

# === PPL measurement ===
@torch.no_grad()
def measure_ppl(model, data_ids):
    total_nll = 0; total_tok = 0
    for ids in data_ids:
        logits = model(ids).logits[:, :-1, :]
        labels = ids[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                              labels.reshape(-1), reduction='sum')
        total_nll += nll.item()
        total_tok += labels.numel()
    return np.exp(total_nll / total_tok)

# === Main ===
all_results = []

for model_name, expected_rg in MODELS:
    print(f"\n{'='*60}")
    print(f"  {model_name}  (expected RG≈{expected_rg}x)")
    print(f"{'='*60}")
    t0 = time.time()

    try:
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16,
            device_map="auto", trust_remote_code=True
        )
        model.eval()

        LAYERS, layer_path = find_layers(model)
        if LAYERS is None:
            print("  SKIP: layers not found")
            continue
        N = len(LAYERS)

        eval_ids = prepare_chunks(ds["test"]["text"], tok, max_len=256, max_chunks=100)
        print(f"  Layers: {N}, Eval chunks: {len(eval_ids)}")

        # Residual growth ratio
        res_norms = {}
        hooks_tmp = []
        def make_res_hook(li):
            def fn(m, inp, out):
                x = inp[0] if isinstance(inp, tuple) else inp
                if li not in res_norms: res_norms[li] = []
                res_norms[li].append(x.float().norm(dim=-1).mean().item())
            return fn
        for li in range(N):
            hooks_tmp.append(LAYERS[li].register_forward_hook(make_res_hook(li)))
        with torch.no_grad():
            for ids in eval_ids[:10]:
                model(ids)
        for h in hooks_tmp: h.remove()
        res_norms_avg = {li: np.mean(v) for li, v in res_norms.items()}
        r0 = res_norms_avg.get(0, 1.0)
        rN = res_norms_avg.get(N-1, 1.0)
        actual_rg = rN / r0 if r0 > 0 else 1.0

        # Baseline
        base_ppl = measure_ppl(model, eval_ids)
        print(f"  Baseline PPL: {base_ppl:.2f}  RG: {actual_rg:.0f}x")

        # Layer Dropping
        dropper = LayerDropper()
        dropper.attach(LAYERS)

        drop_results = []
        for frac in DROP_FRACS:
            n_drop = int(N * frac)
            dropper.set_drop_last_n(N, n_drop)
            ppl = measure_ppl(model, eval_ids)
            delta_pct = (ppl - base_ppl) / base_ppl * 100
            drop_results.append({
                "frac": frac,
                "n_drop": n_drop,
                "ppl": round(ppl, 2),
                "delta_pct": round(delta_pct, 1),
            })
            print(f"    Drop {frac*100:>4.0f}% ({n_drop:>2}/{N}): PPL={ppl:>8.1f}  Δ={delta_pct:>+7.1f}%")

        dropper.remove()
        elapsed = time.time() - t0

        drop20 = [d for d in drop_results if d["frac"] == 0.2]
        resilience_20 = drop20[0]["delta_pct"] if drop20 else None

        result = {
            "model": model_name,
            "n_layers": N,
            "residual_growth": round(actual_rg, 1),
            "baseline_ppl": round(base_ppl, 2),
            "drop_curve": drop_results,
            "resilience_20pct": resilience_20,
            "time_sec": round(elapsed, 1),
        }
        all_results.append(result)

        with open(f"{OUTDIR}/layer_dropping_results.json", "w") as f:
            json.dump(all_results, f, indent=2)

        print(f"  Time: {elapsed:.0f}s")

    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback; traceback.print_exc()

    finally:
        try: del model
        except: pass
        gc.collect(); torch.cuda.empty_cache()
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
        cache_name = "models--" + model_name.replace("/", "--")
        cache_path = os.path.join(cache_dir, cache_name)
        if os.path.exists(cache_path):
            try:
                shutil.rmtree(cache_path)
                print(f"  Cache cleaned")
            except: pass

# === Final report ===
print("\n" + "=" * 80)
print("LAYER DROPPING RESULTS")
print("=" * 80)

print(f"\n{'Model':>40} {'RG':>7} {'Base':>7} {'D10%':>7} {'D20%':>7} {'D30%':>7} {'D40%':>7} {'D50%':>7}")
print("-" * 100)
for r in sorted(all_results, key=lambda x: -x["residual_growth"]):
    drops = {d["frac"]: d["delta_pct"] for d in r["drop_curve"]}
    print(f"  {r['model']:>38} {r['residual_growth']:>6.0f}x {r['baseline_ppl']:>6.1f} "
          f"{drops.get(0.1, '?'):>+6.1f}% {drops.get(0.2, '?'):>+6.1f}% "
          f"{drops.get(0.3, '?'):>+6.1f}% {drops.get(0.4, '?'):>+6.1f}% "
          f"{drops.get(0.5, '?'):>+6.1f}%")

# === Correlation ===
from scipy import stats
rgs_valid = [r["residual_growth"] for r in all_results if r["resilience_20pct"] is not None]
res20 = [r["resilience_20pct"] for r in all_results if r["resilience_20pct"] is not None]

if len(rgs_valid) >= 5:
    rho, p = stats.spearmanr(rgs_valid, res20)
    print(f"\nRG vs 20%-drop PPL increase: ρ={rho:.3f}, p={p:.4f}")
    print(f"  (negative ρ = high RG models MORE resilient to dropping)")

# Save
zip_path = shutil.make_archive("/content/layer_dropping", "zip", OUTDIR)
print(f"\n📦 {zip_path}")
try:
    from google.colab import files; files.download(zip_path)
except: pass
