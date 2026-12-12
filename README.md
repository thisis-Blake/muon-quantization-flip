# The Muon Quantization Flip

**Outlier-free Muon models crush Adam on datacenter quantization (`W4A4` / `W8A8`) — and lose `1.5×–6.9×` on local `llama.cpp` GGUFs.**

![The Muon Quantization Flip: 180-degree sign flip and llama.cpp imatrix blinding on real 1.4B models](results/part_e_muon_quant_sign_flip.png)

---

## The 30-Second Version

A lot of people right now assume a simple equation:

> *Train with Muon (to eliminate activation spikes) = easier to quantize everywhere.*

We tested that assumption on real public **1.4-billion-parameter models trained up to 1 trillion tokens** (`dmis-lab/OSP-1.4B`) — backed up by controlled **45M dense** and **185M MoE** runs — and found a clean **180° split**:

1. **On datacenter / server hardware** (where you compress *both* weights and live activations to 4-bit or 8-bit — `W4A4`, `W8A8`, FP8, NVFP4): **Muon wins by a landslide.** At 4-bit weights + 4-bit activations (`W4A4`), the 1T-token Adam model collapses into gibberish (`PPL 90,647`), while the outlier-free Muon model holds together **`1,214×` better** (`PPL 74.6`, `4.6×` lower error).
2. **On home GPUs running `llama.cpp` GGUFs** (where you compress *only the weights* to 2–4 bits and use `--imatrix`): **the winner flips completely.** Across `Q4_K_M`, `IQ3_S`, `Q3_K_S`, and `Q2_K` with `--imatrix`, the Adam model beats the outlier-free 1T Muon model by **`2.7×` to `6.9×`** (`Q2_K` perplexity: `13.3` on Adam vs. `32.7` on Muon).

**"Quantization-friendly" is not one thing.** The exact same geometry that saves you in `W4A4`/`W8A8` hurts you in `llama.cpp` GGUF.

---

## Why Does This Happen? (Plain English)

Three things show up directly in the weights and `llama.cpp` logs:

1. **Muon makes weights harder to round.** Adam concentrates important information into a smaller set of weight directions. Muon's orthogonalized updates spread information evenly across many more directions (higher effective rank in every attention and MLP matrix). When every weight carries a piece of the signal, rounding weights down to 2–4 bits hurts everywhere at once.
2. **Muon blinds `llama.cpp`'s `--imatrix`.** Importance-matrix (`--imatrix`) quantization works by measuring which activation channels fire hardest and spending extra precision protecting those exact weights. On `1T-Adam`, activations are spiky — so `--imatrix` slashes `Q4_K_M` error by **`-60%`** and `IQ3_S` error by **`-97%`**. On outlier-free `1T-Muon`, every channel looks equally flat (`kurtosis 1,745 → 0.01`), so `--imatrix` can't tell what to protect and barely moves the needle (**`-9%`** on `Q4_K_M`, and **`0%` / `+3%` worse** on `Q2_K` Code).
3. **Norm/embedding folding compounds the damage at 1T.** The 1T outlier-free recipe (`SSNorm + EmbProj`) folds tiny norm scales into the output and embedding tables (`lm_head` max jumps to `93.5` vs. Adam's `3.22`). That makes `llama.cpp` block quantization even rougher on those tables unless you keep `token_embd` / `output` at higher precision (`Q8_0` / `BF16`).

---

## The Numbers (Real 1.4B Models, Unmodified `llama.cpp`)

Evaluated on **16,320 scored tokens** each on WikiText-2 and Python Code (`llama-perplexity --kl-divergence` against each model's own lossless `BF16` logits, `ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1`). Lower error (`KLD`) and lower perplexity (`PPL`) are better.

### 1. Full 1-Trillion-Token Pair (`1T-Adam` vs. `1T-Muon-SSNorm-EmbProj`)

| Setting | `1T-Adam` Error (PPL) | `1T-Muon` Error (PPL) | Winner |
| :--- | :---: | :---: | :--- |
| Full Precision (`BF16`) | `0.000` (`10.13`) | `0.000` (`10.45`) | Roughly tied |
| **`llama.cpp` `Q4_K_M` + imatrix** | **`0.0132`** (`10.27`) | `0.0903` (`11.46`) | **Adam wins `6.9×`** |
| **`llama.cpp` `IQ3_S` + imatrix** | **`0.0660`** (`10.88`) | `0.2672` (`13.43`) | **Adam wins `4.0×`** |
| **`llama.cpp` `Q3_K_S` + imatrix** | **`0.1286`** (`11.46`) | `0.3497` (`15.01`) | **Adam wins `2.7×`** |
| **`llama.cpp` `Q2_K` + imatrix** | **`0.2548`** (`13.25`) | `1.1292` (`32.68`) | **Adam wins `4.4×`** |
| **8-bit Weights + 8-bit Activations (`W8A8`)** | `0.0245` (`10.37`) | **`0.0166`** (`10.59`) | **Muon wins `1.5×`** |
| **4-bit Weights + 4-bit Activations (`W4A4`)** | `9.067` (`90,647` — dead) | **`1.975`** (`74.64`) | **Muon wins `4.6×` (`1,214×` PPL)** |
| **16-bit Weights + 4-bit Activations (`W16A4`)** | `8.585` (`56,795` — dead) | **`1.627`** (`52.80`) | **Muon wins `5.3×` (`1,076×` PPL)** |

*(Exact same flip on Python Code: Adam wins `2.2×–5.9×` on all `llama.cpp` `+imatrix` quants; Muon wins `5.7×` on `W4A4` and `1.5×` on `W8A8`.)*

### 2. Is It Just `SSNorm` / `EmbProj`? No — Check the Isolated 100B Trio

The `100B` checkpoints (`100B-Adam`, `100B-Muon`, `100B-Muon-Only`) have the **exact same architecture, standard RMSNorm, and identical weight scale (`0.35`)** — only the optimizer changes:

| Setting (WikiText-2) | `100B-Adam` | `100B-Muon` (std) | `100B-Muon-Only` | Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| Full Precision (`BF16` PPL) | `11.89` | `11.93` | `12.26` | Matched baseline |
| `llama.cpp` `Q2_K` **(no imatrix)** | `0.3536` | **`0.2689`** | `0.4641` | Without imatrix, std Muon starts ahead |
| `llama.cpp` `Q2_K` **`+ imatrix`** | **`0.2008`** (`-43%`) | `0.2426` (`-10%`) | `0.3630` (`-22%`) | **Turning on imatrix flips the winner to Adam!** |
| `llama.cpp` `IQ3_S` **`+ imatrix`** | **`0.0422`** (`-99%`) | `0.0520` (`-46%`) | `0.1076` (`-53%`) | Adam wins `1.2×` (vs std) / **`2.5×`** (vs Muon-Only) |
| `llama.cpp` `Q4_K_M` **`+ imatrix`** | **`0.0093`** (`-44%`) | `0.0138` (`-23%`) | `0.0222` (`-35%`) | Adam wins `1.5×` (vs std) / **`2.4×`** (vs Muon-Only) |
| **`W8A8`** (8-bit W + 8-bit A) | `0.0174` | **`0.0049`** | `0.0177` | **Std Muon crushes Adam `3.5×`!** |

**Notice the sweet spot:** standard **`100B-Muon`** (Muon on hidden layers, Adam on embeddings/head) got the best of both worlds — `3.5×` better than Adam on `W8A8`, avoided Adam's raw `IQ3_S` crash, *beat* Adam on `Q3_K_S`, and only gave up `21%–49%` on `+imatrix` `Q2_K`/`Q4_K_M`. Going all-in on **`Muon-Only`** or full **`1T-Muon-SSNorm-EmbProj`** is what trashes local GGUF quality.

---

## Not a Fluke: Same Flip Across 30× Model Scale (`45M` → `185M` MoE → `1.4B`)

![Same sign flip across 45M dense, 185M MoE, and 1.4B models plus 1T WikiText-2 perplexity](results/part_e_muon_quant_scales_and_ppl.png)

We saw the exact same reversal before ever downloading `OSP-1.4B` — on our own controlled scratch runs (matched validation loss, same data, same architecture):

- **45M Dense (`ExactSymmetryGPT`, matched loss `5.18` vs `5.16`):** Muon loses **`2.4×–3.0×`** on 2/3/4-bit weights-only (`W2/W3/W4A16`) and flips to win **`-32%` to `-37%`** on `W4A4` / `W8A8`.
- **185M MoE (16 experts):** Muon loses **`3.2×–3.5×`** on weights-only (`W2/W3/W4A16`) and flips to win on per-token `W16A4` (`-17%`) and `W4A4` (`-5%`).
- **1.4B Dense (`100B` isolated & `1T` outlier-free):** Exact same flip reproduces at real LLM scale — and gets amplified by `--imatrix` blinding in real `llama.cpp`.

---

## Practical Takeaway

Match the training recipe to how people will actually run the model:

- **Targeting local / consumer GPUs (`llama.cpp` GGUF + `--imatrix`):** AdamW (or standard hybrid Muon with Adam on embeddings/head — *not* full outlier-free `SSNorm + EmbProj`) quantizes dramatically cleaner. If you *do* quantize an `SSNorm`/`EmbProj` model to GGUF, pin `token_embd` and `output` to `Q8_0` or `BF16`.
- **Targeting datacenter `FP8` / `INT8` / `NVFP4` (`W8A8` / `W4A4`):** Outlier-free Muon is a huge real-world win — saving you from catastrophic activation collapse without needing runtime Hadamard rotations or SmoothQuant.

---

## Reproduce It Yourself

All raw measurements (every checkpoint, chunk-level `llama.cpp` stats, 10,000-resample bootstrap confidence intervals, and all 8 PyTorch W/A quant schemes) are committed in [`results/`](results/).

```bash
# 1. Regenerate both charts directly from the committed JSON files (CPU, ~2 seconds)
python plot_part_e.py

# 2. Re-run the full 5-model OSP-1.4B audit (requires 1x 24 GB CUDA GPU + Docker)
# Place wikitext2_test.txt, real_python_code.txt, and imatrix_calib.txt in data/
# and llama.cpp's converter at tools/llama_cpp_convert/convert_hf_to_gguf.py
CUDA_VISIBLE_DEVICES=0 python audit_osp14b.py --work-dir ./work
```

## Full Data & Companion Compilation

- **Detailed technical report (every table, 95% CI, z-score, and per-layer geometry):** [`results/PART_E_OSP14B_MUON_QUANT.md`](results/PART_E_OSP14B_MUON_QUANT.md)
- **Raw JSON results:** [`results/part_e_osp14b_results.json`](results/part_e_osp14b_results.json), [`results/part_e_dense45m_flip.json`](results/part_e_dense45m_flip.json), [`results/part_e_moe185m_flip.json`](results/part_e_moe185m_flip.json)
- **Full multi-part research compilation (Parts A–E, including the `48/48` Hadamard `R1` failure and `llama.cpp` `IQ3_S` Pareto findings):** [thisis-Blake/weight-quant-audit](https://github.com/thisis-Blake/weight-quant-audit)
- **Evaluated public models:** Park et al. (2025), *Outlier-Safe Pre-Training for Robust 4-Bit Quantization of Large Language Models* (`dmis-lab/OSP-1.4B-*`).
