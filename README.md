# The Muon Quantization Flip

**Muon models crush Adam on datacenter activation quantization (`W4A4` / `W8A8`) — and lose `1.5×–4.6×` (up to `6.9×` with default `SSNorm` tables) on local `llama.cpp` `+imatrix` GGUFs, from `45M` up to real `16B / 5.7T`-token production MoEs.**

![The Muon Quantization Flip: 180-degree sign flip and llama.cpp imatrix blinding on real 1.4B models](results/part_e_muon_quant_sign_flip.png)

---

## The 30-Second Version

A lot of people right now assume a simple equation:

> *Train with Muon (to eliminate activation spikes) = easier to quantize everywhere.*

We tested that assumption across **350× model scale** — controlled **45M dense** and **185M MoE** runs, all five public **1.4B `dmis-lab/OSP-1.4B`** checkpoints (isolated `100B` + `1T` tokens, plus head/embedding table & `output_norm` unfolding controls), and a real-world **16B / 5.7T-token production MoE pair** (`moonshotai/Moonlight-16B-A3B` vs. `deepseek-ai/DeepSeek-V2-Lite`) — and found the exact same **180° split** everywhere:

1. **On datacenter / server hardware** (compressing *both* weights and live activations to 4-bit or 8-bit — `W4A4`, `W8A8`, FP8, NVFP4): **Muon wins by a landslide.** At 4-bit weights + 4-bit activations (`W4A4`), `1T-Adam` (`1.4B`) explodes into gibberish (`PPL 90,647`) while `1T-Muon` holds together (`PPL 74.6`, **`1,214×` better PPL**), and production `5.7T` `DeepSeek-V2-Lite` (`16B`) collapses (`PPL 2,531` Wiki / `11,555` Code) while `Moonlight-16B-A3B` stays completely coherent (`PPL 14.1` Wiki / `6.0` Code — **`179×–1,926×` better PPL** and `2.0×–3.6×` better `W8A8`).
2. **On home GPUs running `llama.cpp` GGUFs** (compressing *only the weights* to 2–4 bits with `--imatrix`): **the winner flips completely.** On `1T-OSP` (even after pinning `output` and `token_embd` to lossless `BF16`!), `1T-Adam` beats `1T-Muon` by **`3.4×–4.6×`** across `Q4_K_M`, `IQ3_S`, and `Q2_K` (`2.7×–6.9×` with default tables). On real `5.7T` `16B` production MoEs — **with zero `SSNorm` and zero `EmbProj`** — `DeepSeek-V2-Lite` beats `Moonlight-16B-A3B` by **`1.7×–3.7×`** across all four `+imatrix` GGUFs (`Q2_K` PPL `8.01` vs. `15.22`), even though `Moonlight` *started ahead* before turning `--imatrix` on!

**"Quantization-friendly" is not one thing.** The exact same smooth-activation, flat-spectrum geometry that saves you in `W4A4`/`W8A8` hurts you in `llama.cpp` GGUF.

---

## Why Does This Happen? (Plain English)

Three mechanisms show up directly in the weights, PyTorch activations, and actual `.imatrix.gguf` files:

1. **Muon spreads information thinner across weights.** Adam concentrates important features into a lower-rank subspace. Muon's orthogonalized updates raise effective rank (`erank`) across attention and MLP matrices (`+12%–13%` on `100B 1.4B`, `+8%–13%` across `Moonlight-16B-A3B`'s routed/shared MoE experts, up to `+55%` on `45M`). Rounding a flat spectrum to 2–4 bits creates noise everywhere at once.
2. **Muon blinds `llama.cpp`'s `--imatrix` — even in standard hybrid production recipes.** Importance-matrix (`--imatrix`) quantization measures which activation channels fire hardest and spends extra precision protecting those exact weights. On Adam models, input channels are massively spiky (`qkv_in` `max/med = 2,180–5,623`), so `--imatrix` slashes `Q4_K_M` error by **`-52%` to `-62%`** and `Q2_K` error by **`-43%` to `-86%`**. On Muon models, channel variance flattens **`107×–808×`** (`attn_q max/med: 5,623 → 7.0` on `Moonlight-16B-A3B`!), leaving `--imatrix` **`2×–14×` blinder** (`Q4_K_M` gain collapses from `-51.5%` on `DeepSeek-V2-Lite` down to **`-3.7%`** on `Moonlight-16B-A3B`!).
3. **High-peak `output.weight` in `SSNorm` compounds it further at `1T`.** In `1T-Muon-SSNorm-EmbProj`, default `q6_K` quantization of `output.weight` (`max/rms = 19.1×` vs. Adam's `10.4×`) doubles the `Q4_K_M` KLD (`0.044 → 0.090`) — and because `q6_K` is scale-invariant, unfolding `output_norm` does **not** fix it; only pinning `--output-tensor-type q8_0` or `bf16` fixes the table half, leaving a rock-solid `3.4×–4.6×` pure transformer-body gap.

---

## 1. Controlled `1.4B` Audit (`dmis-lab/OSP-1.4B`, Unmodified `llama.cpp`)

Evaluated on **16,320 scored tokens** each on WikiText-2 and Python Code (`llama-perplexity --kl-divergence` against each model's own lossless `BF16` logits, `ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1`). Lower error (`KLD`) and lower perplexity (`PPL`) are better.

### 1.1 Full `1T`-Token Pair (`1T-Adam` vs. `1T-Muon-SSNorm-EmbProj`)

| Setting (WikiText-2) | `1T-Adam` Error (`PPL`) | `1T-Muon` Error (`PPL`) | Winner |
| :--- | :---: | :---: | :--- |
| Full Precision (`BF16`) | `0.000` (`10.13`) | `0.000` (`10.45`) | Roughly tied |
| **`llama.cpp` `Q4_K_M` + imatrix** *(default tables)* | **`0.0132`** (`10.27`) | `0.0903` (`11.46`) | **Adam wins `6.9×`** |
| **`llama.cpp` `Q4_K_M` + imatrix** *(lossless `BF16` head/embd)* | **`0.0118`** (`10.26`) | `0.0439` (`10.94`) | **Adam wins `3.7×`** *(pure body!)* |
| **`llama.cpp` `IQ3_S` + imatrix** *(lossless `BF16` head/embd)* | **`0.0623`** (`10.84`) | `0.2148` (`12.72`) | **Adam wins `3.4×`** *(4.0× default)* |
| **`llama.cpp` `Q2_K` + imatrix** *(lossless `BF16` head/embd)* | **`0.2290`** (`12.92`) | `0.9091` (`26.10`) | **Adam wins `4.0×`** *(4.4× default)* |
| **8-bit Weights + 8-bit Activations (`W8A8_tok`)** | `0.0245` (`10.37`) | **`0.0166`** (`10.59`) | **Muon wins `1.5×`** |
| **4-bit Weights + 4-bit Activations (`W4A4_tok`)** | `9.067` (`90,647` — dead) | **`1.975`** (`74.64`) | **Muon wins `4.6×` (`1,214×` PPL)** |
| **16-bit Weights + 4-bit Activations (`W16A4_tok`)** | `8.585` (`56,795` — dead) | **`1.627`** (`52.80`) | **Muon wins `5.3×` (`1,076×` PPL)** |

### 1.2 Head/Embedding Isolation & `output_norm` Unfolding Controls (`1T-OSP`)

To test whether the default `+586%` `1T` `Q4_K_M+imatrix` gap was merely a `SSNorm`/`EmbProj` head-scaling artifact, we ran three explicit controls plus single-table splits:

![1T-Muon-OSP table-precision and output_norm unfolding controls](results/part_e_1t_head_unfold_controls.png)

| `1T` `Q4_K_M + imatrix` Control (Wiki / Code) | `1T-Adam` KLD | `1T-Muon` KLD | `Muon` vs. `Adam` (`z`) | `--imatrix` Gain (`Adam` vs. `Muon`) |
| :--- | :---: | :---: | :---: | :---: |
| **Default tables** (`output=q6_K`, `embd=q4_K`) | `0.0132` / `0.0118` | `0.0903` / `0.0694` | `+586%` / `+491%` (`z=+22/+17`) | `-60%` vs. `-9%` / `-2%` (`7×–38×`↓) |
| **Control C: Unfold `output_norm` `16×`** (`0.000000` BF16 KLD equiv) | `0.0132` / `0.0118` | **`0.0903` / `0.0694`** | **`0.000%` change** *(q6_K scale-invariant!)* | Identical |
| Diag: `token_embd=bf16` only | — | `0.0896` / `0.0688` | `-0.8%` vs. default *(negligible)* | `-8.4%` / `-0.9%` |
| Diag: `output=bf16` only | — | **`0.0446` / `0.0411`** | **`-50.7%` / `-40.8%` vs. default** | `-20.3%` / `-8.3%` |
| **Control A: `q8_0` tables** (`output` & `embd = q8_0`) | `0.0120` / `0.0106` | `0.0458` / `0.0420` | **`+282%` / `+296%`** (`z=+43/+26`) | `-62%` vs. `-20%` / `-9%` (`3.1×–6.7×`↓) |
| **Control B: `bf16` tables** (exact match to PyTorch) | `0.0118` / `0.0106` | **`0.0439` / `0.0404`** | **`+271%` / `+283%`** (`z=+41/+25`) | `-62%` vs. `-20%` / `-8%` (`3.1×–7.7×`↓) |

**Clean verdict:** Roughly **half** of the raw `1T` `Q4_K_M` gap comes from `q6_K` quantization of `1T-Muon`'s high-peak-to-RMS `output.weight` (`19.1×` vs. Adam's `10.4×`) — **not** fixable by unfolding `output_norm` (because `q6_K` is scale-invariant), and **100% fixed** by `--output-tensor-type q8_0` or `bf16`. The remaining **`+245%` to `+363%` (`3.4×–4.6×`)** gap across `Q2_K`, `IQ3_S`, and `Q4_K_M` with lossless `BF16` tables is **100% pure transformer-body Muon geometry + `2.0×–11.6×` `--imatrix` blinding**.

### 1.3 Strictly Isolated `100B` Trio (`100B-Adam` vs. `100B-Muon` vs. `100B-Muon-Only`)

Identical architecture, standard RMSNorm, identical weight scale (`0.35`) — only the optimizer changes:

| Setting (WikiText-2, `100B` Isolated Trio) | `100B-Adam` | `100B-Muon` (std) | `100B-Muon-Only` | Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| Full Precision (`BF16` PPL) | `11.89` | `11.93` | `12.26` | Matched baseline |
| `llama.cpp` `Q2_K` **(no imatrix)** | `0.3536` | **`0.2689`** | `0.4641` | Without imatrix, std Muon starts ahead |
| `llama.cpp` `Q2_K` **`+ imatrix`** | **`0.2008`** (`-43%`) | `0.2426` (`-10%`) | `0.3630` (`-22%`) | **Turning on imatrix flips the winner to Adam!** |
| `llama.cpp` `IQ3_S` **`+ imatrix`** | **`0.0422`** (`-99%`) | `0.0520` (`-46%`) | `0.1076` (`-53%`) | Adam wins `1.2×` (vs std) / **`2.5×`** (vs Muon-Only) |
| `llama.cpp` `Q4_K_M` **`+ imatrix`** | **`0.0093`** (`-44%`) | `0.0138` (`-23%`) | `0.0222` (`-35%`) | Adam wins `1.5×` (vs std) / **`2.4×`** (vs Muon-Only) |
| **`W8A8_tok`** (8-bit W + 8-bit A) | `0.0174` | **`0.0049`** | `0.0177` | **Std Muon crushes Adam `3.5×`!** |

---

## 2. Real-World `5.7T`-Token Production Confirmation (`Moonlight-16B-A3B` vs. `DeepSeek-V2-Lite`)

Does this hold on **real frontier-style `16B` production MoEs trained for `5.7 trillion` tokens** using Kimi's standard **hybrid Muon** recipe (Muon on hidden 2D matrices, standard AdamW on embeddings & `lm_head`, standard RMSNorm — **no `SSNorm`, no `EmbProj`**)?

We audited **`moonshotai/Moonlight-16B-A3B`** (`5.7T` Hybrid Muon) against its exact architectural twin **`deepseek-ai/DeepSeek-V2-Lite`** (`5.7T` AdamW) — identical 27-layer `16B-A3B` MLA-MoE architecture (`d_model=2048`, `kv_lora_rank=512`, 1 dense + 26 MoE layers, 64 routed top-6 + 2 shared experts, `d_moe=1408`, untied head). *(Framing note: both models share architecture and 5.7T token budget, but differ in pretraining corpora, tokenizer vocab, and router nonlinearity — so this serves as a real-world production confirmation complementing the strictly controlled `OSP-1.4B-100B` ablation.)*

![5.7T-token production confirmation on Moonlight-16B-A3B vs DeepSeek-V2-Lite](results/part_f_moonlight_vs_deepseek_v2_lite.png)

| Quantization Setting (WikiText-2 / Python Code) | `DeepSeek-V2-Lite` (`5.7T` AdamW) | `Moonlight-16B-A3B` (`5.7T` Hybrid Muon) | Winner (`Moonlight` vs. `DeepSeek`) |
| :--- | :---: | :---: | :--- |
| Actual `.imatrix.gguf` `attn_q` `E[x²]` `max/med` | `5,623.0` (`CV=22.7`) | **`6.96`** (`CV=0.40`) | **Muon `808×` flatter** (`post_ln2` kurt `22.9 → 0.02`) |
| `llama.cpp` `Q2_K` *(plain → `+imatrix`, Wiki)* | `1.428 →` **`0.1989`** (`-86%`, `PPL 8.01`) | **`0.991`** `→ 0.7299` (`-26%`, `PPL 15.22`) | **Plain: Moonlight → `+imat`: FLIP to DeepSeek `3.7×`!** |
| `llama.cpp` `IQ3_S` *(plain → `+imatrix`, Wiki)* | `0.422 →` **`0.0644`** (`-85%`, `PPL 6.98`) | **`0.261`** `→ 0.1608` (`-38%`, `PPL 8.62`) | **Plain: Moonlight → `+imat`: FLIP to DeepSeek `2.5×`!** |
| `llama.cpp` `Q3_K_S` **`+ imatrix`** (Wiki / Code) | **`0.0844`** / **`0.0752`** (`-29%/-24%`) | `0.2019` / `0.1279` (`-15%/-11%`) | **DeepSeek wins `2.4×` Wiki / `1.7×` Code** |
| `llama.cpp` `Q4_K_M` **`+ imatrix`** (Wiki / Code) | **`0.0167`** / **`0.0122`** (`-51%/-54%`) | `0.0479` / `0.0262` (**`-3.7%/-5.0%`**) | **DeepSeek wins `2.9×` / `2.2×` (`11×–14×` blinder!)** |
| PyTorch **`W4A16_g32`** (Wiki / Code, 8,160 tok) | **`0.0401`** / **`0.0270`** | `0.0770` / `0.0306` | **DeepSeek wins `1.9×` Wiki / `1.1×` Code** |
| PyTorch **`W8A8_tok`** (Wiki / Code) | `0.0136` / `0.0106` | **`0.0068`** / **`0.0029`** | **180° FLIP → Moonlight wins `2.0×` / `3.6×`!** |
| PyTorch **`W16A4_tok`** (Wiki / Code) | `5.360` (`PPL 1,287`) / `7.701` (`6,260`) | **`0.669`** (**`12.7`**) / **`0.444`** (**`5.35`**) | **180° FLIP → Moonlight wins `8.0×` / `17.3×`!** |
| PyTorch **`W4A4_tok`** (Wiki / Code) | `6.029` (`PPL 2,531`) / `8.339` (`11,555`) | **`0.768`** (**`14.1`**) / **`0.547`** (**`6.00`**) | **180° FLIP → Moonlight wins `7.9×` / `15.3×`!** |
| PyTorch `W4A4_g32` *(group-32 activation control)* | **`0.1154`** (`PPL 6.45`) / `0.0805` | `0.1726` (`8.07`) / `0.0787` | **Control flips Wiki right back to DeepSeek (`1.5×`)** |

**The verdict is unmistakable:** Even **without** `SSNorm` or `EmbProj`, Kimi's production `5.7T` hybrid Muon recipe flattens `attn_q` channel anisotropy **`808×`** and `routed_gate/up` **`24.5×`**, blinding `llama.cpp` `Q4_K_M` `--imatrix` **`11×–14×`** (`-52%/-54%` → `-3.7%/-5.0%`), flipping `Q2_K` and `IQ3_S` back to AdamW once `--imatrix` is turned on, and giving `Moonlight` an overwhelming **`8×–17×` (`101×–1,926×` PPL)** win on per-token `W4A4`/`W16A4` and **`2.0×–3.6×`** on `W8A8`!

---

## 3. Not a Fluke: Same Flip Across `350×` Model Scale (`45M` → `185M` MoE → `1.4B` → `16B`)

![Same sign flip across 45M dense, 185M MoE, and 1.4B models plus 1T WikiText-2 perplexity](results/part_e_muon_quant_scales_and_ppl.png)

- **45M Dense (`ExactSymmetryGPT`, matched loss `5.18` vs `5.16`):** Muon loses **`2.4×–3.0×`** on `W2/W3/W4A16`, flips to win **`-32%` to `-37%`** on `W4A4` / `W8A8`.
- **185M MoE (16 experts):** Muon loses **`3.2×–3.5×`** on `W2/W3/W4A16`, flips to win on `W16A4_tok` (`-17%`) and `W4A4_tok` (`-5%`).
- **1.4B Dense (`100B` isolated & `1T` + table controls):** Reproduces in unmodified `llama.cpp` (`3.4×–4.6×` pure body gap at `1T`, `1.2×–1.5×` on isolated `100B`) and flips to `1.5×–5.3×` Muon win on `W8A8`/`W4A4`/`W16A4`.
- **16B MoE (`5.7T` `Moonlight-16B-A3B` vs `DeepSeek-V2-Lite`):** Reproduces at real production scale — `1.7×–3.7×` DeepSeek win on `llama.cpp +imatrix` (`11×–14×` `Q4_K_M` `--imatrix` blinding), flipping to `2.0×–17.3×` Moonlight win on `W8A8`/`W4A4`/`W16A4`.

---

## Practical Takeaway

Match the training & quantization recipe to the deployment target:

- **Targeting local / consumer GPUs (`llama.cpp` GGUF + `--imatrix`):** AdamW quantizes significantly cleaner than both outlier-free `SSNorm` Muon (`3.4×–6.9×`) and production hybrid Muon (`1.7×–3.7×` on `Moonlight-16B-A3B`), because `--imatrix` gets `2×–14×` more leverage on Adam's spiky channel geometry. If you quantize an `SSNorm` Muon checkpoint to GGUF, explicitly pin `--output-tensor-type q8_0` or `bf16` (cuts `Q4_K_M` KLD in half; unfolding `output_norm` does nothing because `q6_K` is scale-invariant).
- **Targeting datacenter `FP8` / `INT8` / `NVFP4` (`W8A8_tok` / `W4A4_tok`):** Production hybrid Muon (like `Moonlight-16B-A3B`) and outlier-free Muon are massive architectural wins, keeping `W4A4` coherent (`PPL 14.1` vs. `2,531` at `16B`; `74.6` vs. `90,647` at `1.4B`) and cutting `W8A8` error `2.0×–3.6×` with zero runtime Hadamard rotations or SmoothQuant.

---

## Reproduce It Yourself

All raw measurements (every checkpoint, chunk-level `llama.cpp` stats, 10,000-resample bootstrap CIs, table controls, and PyTorch W/A matrices) are committed under [`results/`](results/):

```bash
# Regenerate all figures directly from the committed JSON files (CPU, ~3 seconds)
python plot_part_e.py
python plot_part_f.py

# Re-run the 5-model OSP-1.4B audit, 1T head/unfolding controls, or 16B Moonlight audit (1x 24 GB GPU + Docker)
CUDA_VISIBLE_DEVICES=0 python audit_osp14b.py --work-dir ./work_osp14b
CUDA_VISIBLE_DEVICES=0 python audit_1t_head_unfold_controls.py --work-dir ./work_osp14b --gpu-index 0
CUDA_VISIBLE_DEVICES=0 python audit_moonlight_16b.py --work-dir ./work_part_f --gpu-index 0 --bf16-ngl 10
```

## Full Data & Technical Reports

- **1.4B OSP-1.4B + 1T Head/Unfolding Controls Report:** [`results/PART_E_OSP14B_MUON_QUANT.md`](results/PART_E_OSP14B_MUON_QUANT.md)
- **16B / 5.7T Moonlight vs. DeepSeek-V2-Lite Report:** [`results/PART_F_MOONLIGHT_5P7T_AUDIT.md`](results/PART_F_MOONLIGHT_5P7T_AUDIT.md)
- **Raw JSONs:** [`part_e_osp14b_results.json`](results/part_e_osp14b_results.json), [`part_e_1t_head_unfold_controls.json`](results/part_e_1t_head_unfold_controls.json), [`part_f_moonlight_vs_deepseek_v2_lite.json`](results/part_f_moonlight_vs_deepseek_v2_lite.json), [`part_e_dense45m_flip.json`](results/part_e_dense45m_flip.json), [`part_e_moe185m_flip.json`](results/part_e_moe185m_flip.json)
- **Full 6-part compilation (Parts A–F, including `48/48` Hadamard failure, `IQ3_S` Pareto win, and Two-Key $O(d)$ outlier law):** [thisis-Blake/weight-quant-audit](https://github.com/thisis-Blake/weight-quant-audit)
- **Evaluated public models:** Park et al. (2025, `dmis-lab/OSP-1.4B-*`), Liu et al. (2025, `moonshotai/Moonlight-16B-A3B`), DeepSeek-AI (2024, `deepseek-ai/DeepSeek-V2-Lite`).
