# ================================================================
# Post-Hoc Residual Rescaling - 10 Models, NormEq Only
# ================================================================
# Compute per-layer alphas so that residual norms grow uniformly.
# Evaluate on WikiText-2 train (cal) / test (eval).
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
OUTDIR = "/content/rescaling_10"
os.makedirs(OUTDIR, exist_ok=True)

# === WikiText-2 data preparation ===
print("Loading WikiText-2...")
ds = load_dataset("wikitext", "wikitext-2-raw-v1")

def prepare_chunks(split_text, tokenizer, max_len=256, max_chunks=200):
    """Split text into chunks of max_len tokens."""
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

# === 10 models (high RG -> low RG) ===
MODELS = [
    ("Qwen/Qwen3-1.7B-Base",      2747),
    ("Qwen/Qwen3-0.6B-Base",      1232),
    ("google/gemma-3-1b-pt",        973),
    ("HuggingFaceTB/SmolLM2-1.7B",  929),
    ("Qwen/Qwen2.5-3B",             452),
    ("openai-community/gpt2-xl",     321),
    ("EleutherAI/pythia-2.8b",       219),
    ("Qwen/Qwen3.5-2B-Base",         48),
    ("tiiuae/Falcon-H1-1.5B-Base",     9),
    ("allenai/OLMo-2-0425-1B",         5),
]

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

def find_mlp(layer):
    for attr in ["mlp", "feed_forward", "ffn", "mixer"]:
        if hasattr(layer, attr):
            return getattr(layer, attr)
    return None

# === Rescaler ===
class ResidualRescaler:
    def __init__(self, n_layers):
        self.alphas = [1.0] * n_layers
        self.hooks = []

    def _make_hook(self, li):
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                return (output[0] * self.alphas[li],) + output[1:]
            return output * self.alphas[li]
        return hook_fn

    def attach(self, layers):
        self.remove()
        for li in range(len(layers)):
            mlp = find_mlp(layers[li])
            if mlp:
                self.hooks.append(mlp.register_forward_hook(self._make_hook(li)))

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

# === Main experiment ===
all_results = []

for model_name, expected_rg in MODELS:
    print(f"\n{'='*60}")
    print(f"  {model_name}  (expected RG≈{expected_rg}x)")
    print(f"{'='*60}")
    t0 = time.time()

    try:
        # Load model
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

        # Prepare data
        cal_ids = prepare_chunks(ds["train"]["text"], tok, max_len=256, max_chunks=150)
        eval_ids = prepare_chunks(ds["test"]["text"], tok, max_len=256, max_chunks=100)
        print(f"  Layers: {N}, Cal chunks: {len(cal_ids)}, Eval chunks: {len(eval_ids)}")

        # Baseline
        base_cal = measure_ppl(model, cal_ids)
        base_eval = measure_ppl(model, eval_ids)
        print(f"  Baseline PPL: cal={base_cal:.2f}  eval={base_eval:.2f}")

        # === Measure residual norms ===
        res_norms = {}
        hooks = []
        def make_res_hook(li):
            def fn(m, inp, out):
                x = inp[0] if isinstance(inp, tuple) else inp
                if li not in res_norms: res_norms[li] = []
                res_norms[li].append(x.float().norm(dim=-1).mean().item())
            return fn
        for li in range(N):
            hooks.append(LAYERS[li].register_forward_hook(make_res_hook(li)))
        with torch.no_grad():
            for ids in cal_ids[:10]:
                model(ids)
        for h in hooks: h.remove()
        res_norms = {li: np.mean(v) for li, v in res_norms.items()}

        r0 = res_norms.get(0, 1.0)
        rN = res_norms.get(N-1, 1.0)
        actual_rg = rN / r0 if r0 > 0 else 1.0
        print(f"  Residual: L0={r0:.1f} → L{N-1}={rN:.1f} (growth={actual_rg:.0f}x)")

        rescaler = ResidualRescaler(N)

        # === Strategy: Norm Equalization (analytical, no overfitting) ===
        ideal_growth = (rN / r0) ** (1.0 / N) if r0 > 0 else 1.0
        alphas_eq = [1.0] * N
        for li in range(1, N):
            actual_step = res_norms.get(li, 1.0) / res_norms.get(li-1, 1.0)
            if actual_step > 0:
                alphas_eq[li] = max(0.1, min(3.0, ideal_growth / actual_step))

        rescaler.alphas = alphas_eq
        rescaler.attach(LAYERS)
        eq_cal = measure_ppl(model, cal_ids)
        eq_eval = measure_ppl(model, eval_ids)
        rescaler.remove()

        eq_delta_cal = (eq_cal - base_cal) / base_cal * 100
        eq_delta_eval = (eq_eval - base_eval) / base_eval * 100
        print(f"  NormEq: cal={eq_cal:.2f}({eq_delta_cal:+.1f}%)  eval={eq_eval:.2f}({eq_delta_eval:+.1f}%)")

        elapsed = time.time() - t0

        result = {
            "model": model_name,
            "n_layers": N,
            "residual_growth": round(actual_rg, 1),
            "baseline_ppl": {"cal": round(base_cal, 2), "eval": round(base_eval, 2)},
            "norm_eq": {
                "cal_ppl": round(eq_cal, 2), "eval_ppl": round(eq_eval, 2),
                "cal_delta_pct": round(eq_delta_cal, 2),
                "eval_delta_pct": round(eq_delta_eval, 2),
            },
            "alphas_eq": [round(a, 3) for a in alphas_eq],
            "time_sec": round(elapsed, 1),
        }

        all_results.append(result)
        with open(f"{OUTDIR}/rescaling_results.json", "w") as f:
            json.dump(all_results, f, indent=2)

        print(f"  Time: {elapsed:.0f}s")

    except Exception as e:
        print(f"  ERROR: {e}")

    finally:
        # Free GPU memory + HF cache
        try:
            del model
        except:
            pass
        gc.collect()
        torch.cuda.empty_cache()
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
        cache_name = "models--" + model_name.replace("/", "--")
        cache_path = os.path.join(cache_dir, cache_name)
        if os.path.exists(cache_path):
            try:
                shutil.rmtree(cache_path)
                print(f"  Cache cleaned: {cache_name}")
            except:
                pass

# === Final report ===
print("\n" + "=" * 80)
print("FINAL RESULTS - NormEq (analytical, no overfitting possible)")
print("=" * 80)
print(f"\n{'Model':>40} {'RG':>7} {'BasePPL':>8} {'EqPPL':>8} {'Δeval%':>8}")
print("-" * 70)
for r in sorted(all_results, key=lambda x: -x["residual_growth"]):
    print(f"  {r['model']:>38} {r['residual_growth']:>6.0f}x "
          f"{r['baseline_ppl']['eval']:>7.1f} "
          f"{r['norm_eq']['eval_ppl']:>7.1f} "
          f"{r['norm_eq']['eval_delta_pct']:>+7.1f}%")

# === Correlation: RG vs improvement % ===
from scipy import stats
rgs = [r["residual_growth"] for r in all_results]
normeq_deltas = [r["norm_eq"]["eval_delta_pct"] for r in all_results]

rho_n, p_n = stats.spearmanr(rgs, normeq_deltas)
print(f"\nRG vs NormEq eval Δ%: ρ={rho_n:.3f}, p={p_n:.4f}")

# Save
zip_path = shutil.make_archive("/content/rescaling_10", "zip", OUTDIR)
print(f"\n📦 {zip_path}")
try:
    from google.colab import files; files.download(zip_path)
except: pass
