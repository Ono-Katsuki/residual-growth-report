# ================================================================
# Residual Growth Survey: 50-Model Scale
# ================================================================
# No perturbation. ~40s per model. Run all in a single session.
# Measures: residual growth / activation magnitude / gradient
#           sensitivity / layer pruning delta-PPL
# ================================================================

!pip install -q git+https://github.com/huggingface/transformers.git accelerate scipy

from google.colab import userdata
import os
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")

import torch, torch.nn.functional as F
import numpy as np, random, time, json, gc
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer

OUTDIR = "/content/residual_survey_50"
os.makedirs(OUTDIR, exist_ok=True)

# === Calibration ===
CAL_TEXTS = [
    "The capital of France is Paris, a city known for its culture.",
    "Water freezes at zero degrees Celsius under standard pressure.",
    "The human heart pumps blood through the circulatory system.",
    "Photosynthesis converts sunlight into chemical energy in plants.",
    "Isaac Newton discovered the laws of motion and gravity.",
    "The Amazon rainforest produces a significant portion of oxygen.",
    "DNA carries the genetic instructions for all living organisms.",
    "The Schrodinger equation describes quantum mechanical wave functions.",
    "A binary search tree maintains sorted order for efficient lookup.",
    "Hash tables provide average O(1) time complexity for lookups.",
    "The quicksort algorithm has average case O(n log n) complexity.",
    "General relativity predicts the bending of light by gravity.",
    "TCP ensures reliable data transmission through acknowledgment packets.",
    "Entropy in a closed system tends to increase over time.",
    "Machine learning is a subset of artificial intelligence.",
    "The speed of sound varies depending on the medium.",
    "Bayesian inference updates probability estimates given new evidence.",
    "Gradient descent minimizes loss functions in machine learning models.",
    "The Pacific Ocean is the largest ocean on Earth.",
    "Coffee is one of the most traded commodities in the world.",
]

# === 50-model list ===
# Selection criteria:
# - Up to 3 models per family
# - Cover diverse architectures / generations / sizes
# - <=3B parameters (fits Colab 24 GB in bf16)
# - No gated models, or accessible with an HF token

MODELS = [
    # --- Qwen3 (2025, Pre-LN, RoPE) ---
    "Qwen/Qwen3-0.6B-Base",
    "Qwen/Qwen3-1.7B-Base",
    "Qwen/Qwen3-4B-Base",

    # --- Qwen2.5 (2024, Pre-LN) ---
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen2.5-3B",

    # --- Qwen3.5 (2025, Gated DeltaNet + Attention hybrid) ---
    "Qwen/Qwen3.5-0.8B-Base",
    "Qwen/Qwen3.5-2B-Base",

    # --- Llama 3.2 (2024, Pre-LN, GQA) ---
    "meta-llama/Llama-3.2-1B",
    "meta-llama/Llama-3.2-3B",

    # --- SmolLM (HuggingFace) ---
    "HuggingFaceTB/SmolLM2-135M",
    "HuggingFaceTB/SmolLM2-360M",
    "HuggingFaceTB/SmolLM2-1.7B",
    "HuggingFaceTB/SmolLM3-3B-Base",

    # --- Falcon-H1 (2025, Hybrid SSM+Attention) ---
    "tiiuae/Falcon-H1-0.5B-Base",
    "tiiuae/Falcon-H1-1.5B-Base",
    "tiiuae/Falcon-H1-1.5B-Deep-Base",
    "tiiuae/Falcon-H1-3B-Base",

    # --- Falcon3 (2024, pruned+distilled from 7B) ---
    "tiiuae/Falcon3-1B-Base",
    "tiiuae/Falcon3-3B-Base",

    # --- Gemma (Google, gated) ---
    "google/gemma-3-1b-pt",
    "google/gemma-2-2b",

    # --- Phi (Microsoft, all base) ---
    "microsoft/phi-1",
    "microsoft/phi-1_5",
    "microsoft/phi-2",

    # --- OLMo (AllenAI, Post-Norm) ---
    "allenai/OLMo-2-0425-1B",
    "allenai/OLMo-1B-hf",

    # --- Pythia (EleutherAI, scaling study, all base) ---
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
    "EleutherAI/pythia-1b",
    "EleutherAI/pythia-1.4b",
    "EleutherAI/pythia-2.8b",

    # --- GPT-2 (Pre-LN, classic reference) ---
    "openai-community/gpt2",
    "openai-community/gpt2-medium",
    "openai-community/gpt2-large",
    "openai-community/gpt2-xl",

    # --- StableLM (base) ---
    "stabilityai/stablelm-2-1_6b",

    # --- TinyLlama (base, intermediate checkpoint) ---
    "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",

    # --- OpenLLaMA (base) ---
    "openlm-research/open_llama_3b_v2",

    # --- Cerebras (GPT-2 arch, base) ---
    "cerebras/Cerebras-GPT-1.3B",

    # --- Bloom (ALiBi, base) ---
    "bigscience/bloom-560m",
    "bigscience/bloom-1b1",
    "bigscience/bloom-3b",

    # --- OPT (Meta, Pre-LN for >= 350M) ---
    "facebook/opt-125m",
    "facebook/opt-350m",
    "facebook/opt-1.3b",
    "facebook/opt-2.7b",

    # --- RedPajama (base) ---
    "togethercomputer/RedPajama-INCITE-Base-3B-v1",

    # --- DeepSeek Coder (base, code-focused training) ---
    "deepseek-ai/deepseek-coder-1.3b-base",
]

DEV = torch.device("cuda")

# === Model structure detection ===
def find_layers(model):
    for path in ['model.layers', 'model.model.layers', 'transformer.h',
                  'backbone.layers', 'gpt_neox.layers', 'transformer.blocks']:
        obj = model
        try:
            for attr in path.split('.'):
                obj = getattr(obj, attr)
            return obj, path
        except AttributeError:
            continue
    return None, None

def get_mlp(layer):
    for name in ['mlp', 'feed_forward', 'ffn', 'ff']:
        if hasattr(layer, name):
            return getattr(layer, name)
    return None

def get_mlp_projs(layer):
    mlp = get_mlp(layer)
    if mlp is None:
        return {}
    projs = {}
    for name in ['gate_proj','up_proj','down_proj','gate_up_proj',
                  'fc1','fc2','c_fc','c_proj','w1','w2','w3',
                  'dense_h_to_4h','dense_4h_to_h',
                  'dense_4h_to_h', 'c_fc', 'c_proj',
                  'fc_in', 'fc_out']:
        if hasattr(mlp, name):
            projs[name] = getattr(mlp, name)
    if not projs:
        for name, module in mlp.named_children():
            if isinstance(module, torch.nn.Linear):
                projs[name] = module
    return projs

# === Fast measurement function ===
def measure_model(model_name):
    print(f"\n{'='*60}")
    print(f"  {model_name}")
    print(f"{'='*60}")

    t0 = time.time()
    try:
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
    except Exception as e:
        print(f"  SKIP: {e}")
        return None

    model.eval()
    LAYERS, layer_path = find_layers(model)
    if LAYERS is None:
        print(f"  SKIP: cannot find layers")
        del model; gc.collect(); torch.cuda.empty_cache()
        return None

    N_LAYERS = len(LAYERS)
    n_params = sum(p.numel() for p in model.parameters())

    norm_attrs = [a for a in dir(LAYERS[0]) if 'norm' in a.lower() and not a.startswith('_')]
    mlp_layers = sum(1 for li in range(N_LAYERS) if get_mlp_projs(LAYERS[li]))
    projs = get_mlp_projs(LAYERS[0])

    print(f"  Layers: {N_LAYERS}, Params: {n_params/1e9:.2f}B, MLP: {mlp_layers}/{N_LAYERS}")
    print(f"  Path: {layer_path}, Projs: {list(projs.keys())}")

    if not projs:
        print(f"  SKIP: no MLP projections found")
        del model; gc.collect(); torch.cuda.empty_cache()
        return None

    # Tokenize
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cal_ids = []
    for t in CAL_TEXTS:
        ids = tok.encode(t, return_tensors="pt")
        if ids is not None and ids.numel() > 0:
            cal_ids.append(ids.to(DEV)[:,:128])
    if len(cal_ids) < 5:
        print(f"  SKIP: tokenization failed")
        del model; gc.collect(); torch.cuda.empty_cache()
        return None

    # --- 1. Residual norm + MLP output norm + activation magnitude ---
    res_data = {}; mlp_out_data = {}; act_data = {}
    hooks = []

    def res_hook(li):
        def fn(module, inp, out):
            x = inp[0] if isinstance(inp, tuple) else inp
            if li not in res_data: res_data[li] = []
            res_data[li].append(x.float().norm(dim=-1).mean().item())
        return fn

    def mlp_hook(li):
        def fn(module, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            if li not in mlp_out_data: mlp_out_data[li] = []
            mlp_out_data[li].append(o.float().norm(dim=-1).mean().item())
        return fn

    def act_hook(li, pn):
        def fn(module, inp, out):
            mag = out.float().abs().mean(dim=(0,1))
            key = (li, pn)
            if key not in act_data: act_data[key] = []
            act_data[key].append(mag.detach().cpu())
        return fn

    for li in range(N_LAYERS):
        hooks.append(LAYERS[li].register_forward_hook(res_hook(li)))
        mlp_mod = get_mlp(LAYERS[li])
        if mlp_mod:
            hooks.append(mlp_mod.register_forward_hook(mlp_hook(li)))
        for pn, proj in get_mlp_projs(LAYERS[li]).items():
            hooks.append(proj.register_forward_hook(act_hook(li, pn)))

    with torch.no_grad():
        for ids in cal_ids[:10]:
            try:
                model(ids)
            except Exception as e:
                print(f"  Forward error: {e}")
                break
    for h in hooks: h.remove()

    if not res_data:
        print(f"  SKIP: no residual data")
        del model; gc.collect(); torch.cuda.empty_cache()
        return None

    residual_norms = {li: np.mean(v) for li, v in res_data.items()}
    mlp_output_norms = {li: np.mean(v) for li, v in mlp_out_data.items()}

    act_layer = {}
    for (li, pn), mags in act_data.items():
        if li not in act_layer: act_layer[li] = []
        act_layer[li].append(float(torch.stack(mags).mean(dim=0).median()))
    act_layer = {li: np.mean(v) for li, v in act_layer.items()}

    # --- 2. Gradient sensitivity ---
    grad_accum = {}
    model.train()
    for ids in cal_ids[:10]:
        model.zero_grad()
        try:
            loss = model(input_ids=ids, labels=ids).loss
            loss.backward()
        except Exception as e:
            print(f"  Backward error: {e}")
            break
        for li in range(N_LAYERS):
            for pn, proj in get_mlp_projs(LAYERS[li]).items():
                if proj.weight.grad is None: continue
                g = proj.weight.grad.float()
                output_projs = {'down','c_proj','fc2','w2','dense_4h_to_h','fc_out'}
                if any(kw in pn for kw in output_projs):
                    ng = g.norm(dim=0)
                else:
                    ng = g.norm(dim=1)
                key = (li, pn)
                if key not in grad_accum: grad_accum[key] = ng.detach().cpu()
                else: grad_accum[key] += ng.detach().cpu()

    for key in grad_accum: grad_accum[key] /= len(cal_ids[:10])
    model.eval(); model.zero_grad()

    grad_by_layer = {}
    for (li, pn), vals in grad_accum.items():
        if li not in grad_by_layer: grad_by_layer[li] = []
        grad_by_layer[li].append(float(vals.median()))
    grad_by_layer = {li: np.mean(v) for li, v in grad_by_layer.items()}

    # --- 3. Layer pruning delta-PPL ---
    with torch.no_grad():
        total_nll = 0; total_tok = 0
        for ids in cal_ids[:10]:
            logits = model(ids).logits[:, :-1, :]
            labels = ids[:, 1:]
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction='sum')
            total_nll += nll.item(); total_tok += labels.numel()
        base_ppl = np.exp(total_nll / total_tok)

    layer_impact = {}
    for li in range(N_LAYERS):
        projs_li = get_mlp_projs(LAYERS[li])
        if not projs_li: continue
        zhooks = []
        for pn, proj in projs_li.items():
            zhooks.append(proj.register_forward_hook(lambda m, i, o: torch.zeros_like(o)))
        with torch.no_grad():
            total_nll = 0; total_tok = 0
            for ids in cal_ids[:10]:
                logits = model(ids).logits[:, :-1, :]
                labels = ids[:, 1:]
                nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction='sum')
                total_nll += nll.item(); total_tok += labels.numel()
            pruned_ppl = np.exp(min(total_nll / total_tok, 20))
        for h in zhooks: h.remove()
        layer_impact[li] = pruned_ppl - base_ppl

    # --- Aggregation ---
    layers_valid = sorted(set(residual_norms.keys()) & set(grad_by_layer.keys()) & set(act_layer.keys()))
    if len(layers_valid) < 4:
        print(f"  SKIP: too few valid layers ({len(layers_valid)})")
        del model; gc.collect(); torch.cuda.empty_cache()
        return None

    r0 = residual_norms[layers_valid[0]]
    rN = residual_norms[layers_valid[-1]]
    res_growth = rN / r0 if r0 > 0 else 0

    gvals = [grad_by_layer[l] for l in layers_valid]
    grad_cv = np.std(gvals) / np.mean(gvals) if np.mean(gvals) > 0 else 0
    grad_ratio = max(gvals) / min(gvals) if min(gvals) > 0 else 0

    avals = [act_layer[l] for l in layers_valid]
    sr_ag, sp_ag = spearmanr(avals, gvals)

    impact_layers = sorted(set(layer_impact.keys()) & set(layers_valid))
    sr_pg = sr_pa = None
    if len(impact_layers) >= 4:
        ivals = [layer_impact[l] for l in impact_layers]
        gvals_i = [grad_by_layer[l] for l in impact_layers]
        avals_i = [act_layer[l] for l in impact_layers]
        sr_pg, _ = spearmanr(ivals, gvals_i)
        sr_pa, _ = spearmanr(ivals, avals_i)

    elapsed = time.time() - t0
    print(f"  ResGrowth: {res_growth:.0f}x  GradCV: {grad_cv:.3f}  Time: {elapsed:.0f}s")

    result = {
        "model": model_name,
        "n_layers": N_LAYERS,
        "n_params_B": round(n_params/1e9, 2),
        "layer_path": layer_path,
        "residual_growth": round(res_growth, 1),
        "residual_norm_first": round(r0, 2),
        "residual_norm_last": round(rN, 2),
        "grad_cv": round(grad_cv, 4),
        "grad_ratio": round(grad_ratio, 2),
        "grad_min": round(min(gvals), 6),
        "grad_max": round(max(gvals), 6),
        "act_vs_grad_r": round(sr_ag, 3),
        "dppl_vs_grad_r": round(sr_pg, 3) if sr_pg is not None else None,
        "dppl_vs_act_r": round(sr_pa, 3) if sr_pa is not None else None,
        "baseline_ppl": round(base_ppl, 2),
        "time_sec": round(elapsed, 1),
    }

    del model; gc.collect(); torch.cuda.empty_cache()

    # Remove model files from HF cache to save storage
    import shutil as _shutil
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    # HF cache uses models--org--name format
    cache_name = "models--" + model_name.replace("/", "--")
    if os.path.exists(cache_dir):
        cache_path = os.path.join(cache_dir, cache_name)
        if os.path.exists(cache_path):
            try:
                _shutil.rmtree(cache_path)
                print(f"  Cleaned cache: {cache_name}")
            except Exception:
                pass

    return result

# === Run all models ===
all_results = []
for i, model_name in enumerate(MODELS):
    print(f"\n[{i+1}/{len(MODELS)}]", end="")
    result = measure_model(model_name)
    if result:
        all_results.append(result)
        with open(f"{OUTDIR}/survey_results.json", "w") as f:
            json.dump(all_results, f, indent=2)
    print(f"  Total: {len(all_results)} models done")

# === Final table ===
print("\n" + "=" * 140)
print(f"FINAL SURVEY TABLE (n={len(all_results)})")
print("=" * 140)
print(f"{'Model':>45} {'Params':>7} {'L':>3} {'ResGrow':>8} {'GradCV':>7} {'GR':>5} {'AvG':>6} {'PvG':>6} {'PvA':>6} {'PPL':>7}")
print("-" * 140)
for r in sorted(all_results, key=lambda x: -x["residual_growth"]):
    pvg = f"{r['dppl_vs_grad_r']:>+5.2f}" if r['dppl_vs_grad_r'] is not None else "  N/A"
    pva = f"{r['dppl_vs_act_r']:>+5.2f}" if r['dppl_vs_act_r'] is not None else "  N/A"
    print(f"  {r['model']:>43} {r['n_params_B']:>6.2f}B {r['n_layers']:>3} {r['residual_growth']:>7.0f}x "
          f"{r['grad_cv']:>7.4f} {r['grad_ratio']:>4.1f}x "
          f"{r['act_vs_grad_r']:>+5.2f} {pvg} {pva} "
          f"{r['baseline_ppl']:>6.1f}")

# === Correlations ===
print("\n" + "=" * 70)
print(f"KEY CORRELATIONS (n={len(all_results)})")
print("=" * 70)

rg = [r["residual_growth"] for r in all_results]
gcv = [r["grad_cv"] for r in all_results]
avg_r = [r["act_vs_grad_r"] for r in all_results]

sr1, sp1 = spearmanr(rg, gcv)
sr3, sp3 = spearmanr(rg, avg_r)
print(f"  ResGrowth vs GradCV:       r={sr1:.3f}  p={sp1:.2e}")
print(f"  ResGrowth vs Act-Grad r:   r={sr3:.3f}  p={sp3:.2e}")

gt = [r for r in all_results if r["dppl_vs_act_r"] is not None]
if len(gt) >= 5:
    rg_gt = [r["residual_growth"] for r in gt]
    pva_gt = [r["dppl_vs_act_r"] for r in gt]
    pvg_gt = [r["dppl_vs_grad_r"] for r in gt]
    sr_rpa, sp_rpa = spearmanr(rg_gt, pva_gt)
    sr_rpg, sp_rpg = spearmanr(rg_gt, pvg_gt)
    print(f"  ResGrowth vs dPPL_Act:     r={sr_rpa:.3f}  p={sp_rpa:.2e}")
    print(f"  ResGrowth vs dPPL_Grad:    r={sr_rpg:.3f}  p={sp_rpg:.2e}")

# Family stats
print("\n" + "=" * 70)
print("BY ARCHITECTURE TYPE")
print("=" * 70)

for tag, keywords in [
    ("GPT-2 (Post-LN)", ["gpt2"]),
    ("Pythia", ["pythia"]),
    ("OPT", ["opt-"]),
    ("Bloom", ["bloom"]),
    ("Llama-family", ["llama", "Llama", "TinyLlama", "open_llama"]),
    ("Qwen", ["Qwen"]),
    ("Falcon-H1 (Hybrid)", ["Falcon-H1"]),
    ("Falcon3", ["Falcon3"]),
    ("Gemma", ["gemma"]),
    ("SmolLM", ["SmolLM"]),
    ("Phi", ["phi-"]),
    ("OLMo", ["OLMo"]),
    ("StableLM", ["stablelm"]),
]:
    matches = [r for r in all_results if any(kw in r["model"] for kw in keywords)]
    if not matches: continue
    rgs = [r["residual_growth"] for r in matches]
    cvs = [r["grad_cv"] for r in matches]
    print(f"\n  {tag} ({len(matches)} models):")
    print(f"    ResGrowth range: {min(rgs):.0f}x - {max(rgs):.0f}x")
    print(f"    GradCV range:    {min(cvs):.4f} - {max(cvs):.4f}")

# ZIP
import shutil
zip_path = shutil.make_archive("/content/residual_survey_50", "zip", OUTDIR)
print(f"\n📦 {zip_path}")
try:
    from google.colab import files; files.download(zip_path)
except: pass
