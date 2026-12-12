# Part F: Production 5.7T-Token Muon vs. AdamW Quantization Audit (`Moonlight-16B-A3B` vs. `DeepSeek-V2-Lite`)

**Executive Verdict — Universal 180° Quantization Flip & `--imatrix` Blinding Confirmed on Real 16B / 5.7T-Token Production MoEs (Without `SSNorm` or `EmbProj`):**
Auditing Kimi's flagship `5.7T`-token production hybrid Muon MoE (`moonshotai/Moonlight-16B-A3B`: Muon on hidden 2D matrices, standard AdamW on embeddings/head, standard learnable RMSNorm — **no `SSNorm`, no `EmbProj`**) against its exact architectural twin trained with `5.7T`-token AdamW (`deepseek-ai/DeepSeek-V2-Lite`) confirms **every single mechanistic prediction** at `16B` production scale:

> **Framing Hygiene:** `Moonlight-16B-A3B` and `DeepSeek-V2-Lite` share the exact 27-layer `16B-A3B` MLA-MoE architecture family (`d_model=2048`, `kv_lora_rank=512`, 1 dense L0 + 26 MoE layers, 64 routed top-6 + 2 shared experts, `moe_intermediate_size=1408`, untied embeddings/head) and identical `5.7T`-token training budget, **but differ in pretraining corpora, tokenizer vocab (`163,840` vs. `102,400`), and router nonlinearity (`sigmoid noaux_tc` vs. `softmax greedy`)**. Treat this audit as a **real-world production-behavior confirmation** complementing the strictly controlled `OSP-1.4B-100B` and `45M`/`185M` ablations.

1. **Geometry & Actual `.imatrix.gguf` Anisotropy (Hybrid Muon Still Crushes Channel Spikes `24×–808×`):**
   - **Weight `erank`:** Higher across every MLP & Q/O family on `Moonlight-16B-A3B` — Routed MoE (`208` sampled experts across all 26 layers): `911.0` vs. `845.2` (**`+7.8%`**); Shared MoE: `1,109.6` vs. `978.6` (**`+13.4%`**); Dense L0 `gate_proj`: `1,743.7` vs. `775.6` (**`+124.8%`**); `mla.q_proj`: `884.2` vs. `745.3` (**`+18.6%`**).
   - **Activation Kurtosis:** `Moonlight` slashes residual kurtosis **`15.1×`** (`282.0 → 18.7`) and crushes `post_ln2` kurtosis **`1,146×`** (`22.93 → 0.024`, literally Gaussian across all 27 blocks!). *Bonus Part D Exp 2 confirmation:* right before Moonlight's AdamW `lm_head`, `final_norm` kurtosis jumps from `0.024` inside the body up to `43.16` (vs. DeepSeek's `195.8`) — the exact Two-Key boundary exit spike!
   - **Actual `llama-imatrix` `.imatrix.gguf` `E[x_i^2]` Anisotropy (`max/med`):** `Moonlight` flattens `attn_q`/`attn_kv_a` **`808.3×`** (`5,623.0 → 6.96`, `CV 22.70 → 0.40`), `attn_v_b` **`44.1×`** (`704.0 → 15.96`), all `1,664` `routed_gate`/`routed_up` experts **`24.5×`** (`182.0 → 7.43`), and `shared_gate`/`shared_up`/`router` **`24.7×`** (`164.5 → 6.67`). Just as in Part E, post-SwiGLU `routed_down` (`1,432` vs. `1,076`) and `shared_down` (`9,741` vs. `10,477`) preserve sparse activation anisotropy.
2. **Real `llama.cpp` GGUF Quantization Ladder (`16,320` Scored Tokens / Corpus) — `11×–14×` `--imatrix` Blinding & Sign Reversal:**
   - **`Q4_K_M + imatrix`:** `--imatrix` cuts `DeepSeek-V2-Lite` KLD by **`-51.5%` Wiki (`z=-34.5`) / `-54.2%` Code (`z=-16.8`)**, versus only **`-3.7%` Wiki (`z=-3.1`) / `-5.0%` Code (`z=-1.8`)** on `Moonlight-16B-A3B` — **`14.0×` / `10.9×` blinder!** Result: `DeepSeek` wins **`2.86×` (`+186%`)** Wiki and **`2.15×` (`+115%`)** Code!
   - **`Q2_K` & `IQ3_S` Sign Reversal Reproduces at 16B Scale:** Without `--imatrix` (`plain`), `Moonlight` *starts ahead* on `Q2_K` (`-30.6%` Wiki / `-22.9%` Code) and `IQ3_S` (`-38.2%` Wiki / `-41.4%` Code). **Enabling `--imatrix` flips the winner 180° to `DeepSeek-V2-Lite`:** `--imatrix` cuts DeepSeek **`-86.1%`** (`Q2_K`) and **`-84.8%`** (`IQ3_S`) vs. only **`-26.4%`** and **`-38.4%`** on Moonlight (`2.2×–3.3×` blinder), leaving `Moonlight` **`3.67×` (`+267%`) worse on `Q2_K+imat` Wiki** (`PPL 15.22` vs. `8.01`) and **`2.50×` (`+150%`) worse on `IQ3_S+imat` Wiki**!
   - Across **all four `+imatrix` GGUFs (`Q2_K`, `Q3_K_S`, `IQ3_S`, `Q4_K_M`)** on both WikiText-2 and Python Code, `DeepSeek-V2-Lite` wins by **`1.70×–3.67×`** (`+70%` to `+267%` worse self-KLD on `Moonlight`).
3. **PyTorch Streaming W/A Flip (`8,160` Scored Tokens / Corpus, Peak `<2.5 GB` VRAM) — Clean 180° Reversal:**
   - **Weight-only (`W3A16_g32`, `W4A16_g32`):** `DeepSeek-V2-Lite` wins (`Moonlight` `+58%` / `+92%` worse on Wiki; `+49%` / `+13%` on Code).
   - **Per-token Activation / Joint (`W8A8_tok`, `W16A4_tok`, `W4A4_tok`):** **Massive 180° flip — `Moonlight-16B-A3B` crushes `DeepSeek-V2-Lite`!**
     - `W8A8_tok`: `Moonlight` cuts KLD **`2.0×` (`-49.8%` Wiki: `0.00682` vs. `0.01358`)** and **`3.6×` (`-72.4%` Code: `0.00293` vs. `0.01063`)**.
     - `W16A4_tok`: `DeepSeek` collapses (`PPL 1,287` Wiki / `6,260` Code), while `Moonlight` stays completely coherent (**`PPL 12.70` Wiki / `5.35` Code — `8.0×–17.3×` lower KLD, `101×–1,169×` better PPL!**).
     - `W4A4_tok`: `DeepSeek` collapses (`PPL 2,531` Wiki / `11,555` Code), while `Moonlight` stays completely coherent (**`PPL 14.12` Wiki / `6.00` Code — `7.9×–15.3×` lower KLD, `179×–1,926×` better PPL!**).
   - **Causal control (`W4A4_g32`):** Switching activations from per-token to per-group-32 rescues `DeepSeek` (`PPL 6.45`, `KLD 0.1154`) and immediately flips Wiki back to `DeepSeek` (`+49.5%` worse on `Moonlight`).

![5.7T-Token Production Confirmation: Moonlight-16B-A3B vs DeepSeek-V2-Lite](part_f_moonlight_vs_deepseek_v2_lite.png)

---

## 1. Architecture & BF16 Conversion Parity

| Property | `DeepSeek-V2-Lite` (`5.7T` AdamW) | `Moonlight-16B-A3B` (`5.7T` Hybrid Muon) |
| :--- | :---: | :---: |
| HF Architecture / Layers | `DeepseekV2ForCausalLM` (`27` layers: 1 dense + 26 MoE) | `DeepseekV3ForCausalLM` (`27` layers: 1 dense + 26 MoE) |
| Hidden / MLA `kv_lora_rank` / Heads | `2048` / `512` / `16` (`128` nope + `64` rope, `128` v) | `2048` / `512` / `16` (`128` nope + `64` rope, `128` v) |
| Experts (`routed` / `top-k` / `shared` / `d_moe`) | `64` / `6` / `2` / `1408` (`softmax` greedy) | `64` / `6` / `2` / `1408` (`sigmoid` `noaux_tc`) |
| Vocab / Tie Embeddings | `102,400` / `False` | `163,840` / `False` |
| BF16 GGUF Size (`convert_hf_to_gguf.py v1.1.1`) | `31.42 GB` | `31.93 GB` |
| `input_ln` / `post_ln` / `final_norm` Mean ± Std | `0.703 ± 0.115` / `0.919 ± 0.075` / `0.710 ± 0.087` | `0.265 ± 0.028` / `0.334 ± 0.014` / `1.973 ± 0.127` |
| `embed_tokens` / `lm_head` RMS | `0.1315` / `0.1508` | `0.0206` / `0.0318` |
| `llama.cpp` BF16 PPL (Wiki / Code, `-ngl 10`) | `6.6275` / `3.4255` | `7.5926` / `4.3319` |
| PyTorch BF16 PPL (Wiki / Code, 8,160 tok) | `5.8319` / `2.8143` | `6.9240` / `3.4474` |

*(Note: Both checkpoints have completely normal `lm_head` and `embed_tokens` RMS — zero `SSNorm` / `EmbProj` folding. PyTorch vs. `llama.cpp` BF16 PPL differs by the expected ~10–15% contiguous-slicing vs. per-chunk-BOS offset across both models.)*

---

## 2. Geometry & Actual `.imatrix.gguf` Channel Anisotropy

### 2.1 Weight Effective Rank (`erank`) & Normalized SV Entropy

| Tensor Family | `DeepSeek-V2-Lite` `erank` (`norm H`, RMS) | `Moonlight-16B-A3B` `erank` (`norm H`, RMS) | Shift (`Moonlight` vs. `DeepSeek`) |
| :--- | :---: | :---: | :---: |
| **Routed MoE (`208` experts × 3)** | `845.2` (`0.9289`, `0.0296`) | **`911.0`** (`0.9396`, `0.0264`) | **`+7.8%`** |
| **Shared MoE (`26` layers × 3)** | `978.6` (`0.9009`, `0.0149`) | **`1,109.6`** (`0.9189`, `0.0196`) | **`+13.4%`** |
| **Dense L0 `gate_proj` / `up_proj` / `down_proj`** | `775.6` / `1,303.6` / `1,520.6` | **`1,743.7` / `1,742.7` / `1,732.8`** | **`+124.8%` / `+33.7%` / `+14.0%`** |
| **MLA `q_proj` / `o_proj`** | `745.3` / `894.2` | **`884.2` / `934.5`** | **`+18.6%` / `+4.5%`** |
| **MLA `kv_a_proj` / `kv_b_proj`** | `459.9` / `437.7` | `214.5` / `424.3` | `-53.4%` / `-3.1%` |
| `embed_tokens` / `lm_head` (AdamW) | `1,305.0` / `1,420.3` | `1,453.4` / `1,141.8` | `+11.4%` / `-19.6%` |

### 2.2 Activation Kurtosis & Actual `.imatrix.gguf` `E[x_i^2]` Anisotropy

| Metric / `.imatrix.gguf` Tensor Family | `DeepSeek-V2-Lite` (5.7T AdamW) | `Moonlight-16B-A3B` (5.7T Hybrid Muon) | Flattening Factor (`DS / ML`) |
| :--- | :---: | :---: | :---: |
| Residual Token Kurtosis (Mean / Max) | `282.0` / `1,028.6` | **`18.7`** / **`56.6`** | **`15.1×`↓** / `18.2×`↓ |
| `post_ln2` Token Kurtosis (Mean / Max) | `22.93` / `134.80` | **`0.024`** / **`0.362`** | **`971×`–`1,146×`↓** |
| `final_norm` Token Kurtosis (before AdamW `lm_head`) | `195.8` | `43.2` *(Part D Exp 2 exit spike!)* | `4.5×`↓ |
| **GGUF `imatrix` `attn_q` / `attn_kv_a`** (`max/med`, `CV`) | `5,623.0` (`22.70`) | **`6.96`** (`0.40`) | **`808.3×`↓** |
| **GGUF `imatrix` `attn_v_b`** (`max/med`, `CV`) | `704.0` (`4.69`) | **`15.96`** (`0.80`) | **`44.1×`↓** |
| **GGUF `imatrix` `routed_gate` / `routed_up`** (`1,664` exp) | `182.0` (`3.35`) | **`7.43`** (`0.38`) | **`24.5×`↓** |
| **GGUF `imatrix` `shared_gate` / `shared_up` / `router`** | `164.5` (`3.10`) | **`6.67`** (`0.30`) | **`24.7×`↓** |
| **GGUF `imatrix` `routed_down` / `shared_down`** *(post-SwiGLU)* | `1,075.6` / `10,477.3` | `1,431.8` / `9,741.2` | `0.8×` / `1.1×` *(sparse SwiGLU)* |

---

## 3. Real `llama.cpp` GGUF Quantization Ladder (`16,320` Scored Tokens / Corpus)

| Corpus | Quant | Model | **PLAIN** KLD (`PPL` / `Top-1`) | **`+IMAT`** KLD `[95% CI]` (`PPL` / `p99` / `Top-1`) | **`--imatrix` KLD Reduction `[95% CI]`** (`z`) | `Moonlight` vs. `DeepSeek` (`+IMAT`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Wiki** | **`Q2_K`** | `DeepSeek-V2-Lite` | `1.4282` (`27.70` / `48.8%`) | **`0.1989`** `[0.190, 0.208]` (**`8.01`** / `1.44` / `80.1%`) | **`-86.08%`** `[-86.7, -85.5]` (`z=-59.6`) | — |
| | | `Moonlight-16B-A3B` | **`0.9912`** (`19.77` / `56.5%`) | `0.7299` `[0.696, 0.768]` (`15.22` / `4.07` / `62.6%`) | **`-26.37%`** `[-28.4, -24.3]` (`z=-20.9`) **[3.3×↓]** | **`+267.0%` (`3.67×` worse)** *(FLIP!)* |
| | **`Q3_K_S`** | `DeepSeek-V2-Lite` | **`0.1183`** (`7.45` / `84.4%`) | **`0.0844`** `[0.081, 0.088]` (**`7.26`** / `0.54` / `86.1%`) | **`-28.69%`** `[-30.6, -26.8]` (`z=-27.0`) | — |
| | | `Moonlight-16B-A3B` | `0.2388` (`9.36` / `77.8%`) | `0.2019` `[0.188, 0.219]` (`8.97` / `1.50` / `79.4%`) | **`-15.48%`** `[-17.4, -13.5]` (`z=-12.3`) **[1.9×↓]** | **`+139.2%` (`2.39×` worse)** |
| | **`IQ3_S`** | `DeepSeek-V2-Lite` | `0.4224` (`9.94` / `72.3%`) | **`0.0644`** `[0.062, 0.067]` (**`6.98`** / `0.45` / `88.0%`) | **`-84.76%`** `[-85.3, -84.2]` (`z=-53.2`) | — |
| | | `Moonlight-16B-A3B` | **`0.2611`** (`9.50` / `76.7%`) | `0.1608` `[0.150, 0.174]` (`8.62` / `1.24` / `81.8%`) | **`-38.42%`** `[-40.0, -36.7]` (`z=-28.8`) **[2.2×↓]** | **`+149.8%` (`2.50×` worse)** *(FLIP!)* |
| | **`Q4_K_M`** | `DeepSeek-V2-Lite` | **`0.0345`** (`6.83` / `91.3%`) | **`0.0167`** `[0.016, 0.018]` (**`6.73`** / `0.12` / `94.0%`) | **`-51.49%`** `[-53.2, -49.7]` (`z=-34.5`) | — |
| | | `Moonlight-16B-A3B` | `0.0497` (`7.77` / `89.7%`) | `0.0479` `[0.044, 0.054]` (`7.79` / `0.40` / `89.4%`) | **`-3.69%`** `[-5.9, -1.5]` (`z=-3.1`) **[14.0×↓]** | **`+186.3%` (`2.86×` worse)** |
| **Code** | **`Q2_K`** | `DeepSeek-V2-Lite` | `1.2654` (`12.16` / `60.0%`) | **`0.1772`** `[0.160, 0.194]` (**`4.13`** / `1.88` / `84.9%`) | **`-86.00%`** `[-86.7, -85.3]` (`z=-30.7`) | — |
| | | `Moonlight-16B-A3B` | **`0.9754`** (`11.78` / `63.0%`) | `0.6393` `[0.583, 0.696]` (`8.30` / `4.62` / `71.0%`) | **`-34.45%`** `[-36.6, -32.3]` (`z=-22.8`) **[2.5×↓]** | **`+260.8%` (`3.61×` worse)** *(FLIP!)* |
| | **`Q3_K_S`** | `DeepSeek-V2-Lite` | **`0.0988`** (`3.80` / `88.4%`) | **`0.0752`** `[0.068, 0.082]` (**`3.71`** / `0.67` / `89.5%`) | **`-23.88%`** `[-26.4, -21.2]` (`z=-12.6`) | — |
| | | `Moonlight-16B-A3B` | `0.1443` (`5.06` / `85.6%`) | `0.1279` `[0.117, 0.138]` (`4.94` / `0.99` / `86.5%`) | **`-11.38%`** `[-13.9, -8.7]` (`z=-8.0`) **[2.1×↓]** | **`+70.0%` (`1.70×` worse)** |
| | **`IQ3_S`** | `DeepSeek-V2-Lite` | `0.3125` (`4.70` / `80.0%`) | **`0.0499`** `[0.046, 0.054]` (**`3.61`** / `0.43` / `91.2%`) | **`-84.04%`** `[-84.8, -83.3]` (`z=-20.8`) | — |
| | | `Moonlight-16B-A3B` | **`0.1833`** (`5.21` / `83.8%`) | `0.1124` `[0.104, 0.121]` (`4.84` / `0.86` / `87.3%`) | **`-38.67%`** `[-41.0, -36.2]` (`z=-18.5`) **[2.2×↓]** | **`+125.4%` (`2.25×` worse)** *(FLIP!)* |
| | **`Q4_K_M`** | `DeepSeek-V2-Lite` | **`0.0266`** (`3.52` / `93.5%`) | **`0.0122`** `[0.011, 0.013]` (**`3.46`** / `0.10` / `95.4%`) | **`-54.22%`** `[-56.0, -52.4]` (`z=-16.8`) | — |
| | | `Moonlight-16B-A3B` | `0.0276` (`4.43` / `93.5%`) | `0.0262` `[0.024, 0.029]` (`4.44` / `0.21` / `93.3%`) | **`-4.96%`** `[-10.2, -0.0]` (`z=-1.8`) **[10.9×↓]** | **`+115.3%` (`2.15×` worse)** |

---

## 4. PyTorch Streaming W/A Quantization Flip Matrix (`8,160` Scored Tokens / Corpus)

Quantizing all MLA attention, dense L0, shared expert, and all `64` routed expert linear projections per layer (keeping `embed_tokens`, `lm_head`, and `mlp.gate` router in BF16; layer-by-layer GPU streaming at `<2.5 GB` peak VRAM on RTX 4090):

| Scheme | Corpus | `DeepSeek-V2-Lite` KLD (`PPL` / `Top-1`) | `Moonlight-16B-A3B` KLD (`PPL` / `Top-1`) | Winner (`Moonlight` vs. `DeepSeek`) |
| :--- | :---: | :---: | :---: | :--- |
| **`W3A16_asym_g32`** | Wiki | **`0.2128`** (`7.15` / `80.0%`) | `0.3362` (`9.23` / `75.0%`) | **DeepSeek-V2-Lite (`+58.0%` worse on Moonlight)** |
| | Code | **`0.1452`** (`3.27`) | `0.2165` (`4.30`) | **DeepSeek-V2-Lite (`+49.1%` worse on Moonlight)** |
| **`W4A16_asym_g32`** | Wiki | **`0.0401`** (`6.03` / `91.1%`) | `0.0770` (`7.37` / `87.5%`) | **DeepSeek-V2-Lite (`+92.2%` worse on Moonlight)** |
| | Code | **`0.0270`** (`2.89`) | `0.0306` (`3.54`) | **DeepSeek-V2-Lite (`+13.2%` worse on Moonlight)** |
| **`W8A8_tok`** | Wiki | `0.01358` (`5.88` / `94.2%`) | **`0.00682`** (`6.93` / **`96.4%`**) | **180° FLIP → Moonlight (`-49.8%`, `2.0×` better!)** |
| | Code | `0.01063` (`2.83`) | **`0.00293`** (`3.45`) | **180° FLIP → Moonlight (`-72.4%`, `3.6×` better!)** |
| **`W16A4_tok`** | Wiki | `5.3602` (`1,287.3` — dead / `10.7%`) | **`0.6689`** (**`12.70`** / **`64.0%`**) | **180° FLIP → Moonlight (`-87.5%`, `101×` PPL!)** |
| | Code | `7.7006` (`6,259.7` — dead) | **`0.4444`** (**`5.35`**) | **180° FLIP → Moonlight (`-94.2%`, `1,169×` PPL!)** |
| **`W4A4_tok`** | Wiki | `6.0288` (`2,531.0` — dead / `9.8%`) | **`0.7675`** (**`14.12`** / **`61.9%`**) | **180° FLIP → Moonlight (`-87.3%`, `179×` PPL!)** |
| | Code | `8.3391` (`11,554.6` — dead) | **`0.5468`** (**`6.00`**) | **180° FLIP → Moonlight (`-93.4%`, `1,926×` PPL!)** |
| **`W4A4_g32`** *(control)* | Wiki | **`0.1154`** (`6.45` / `85.2%`) | `0.1726` (`8.07` / `81.3%`) | **Control flips Wiki back to DeepSeek (`+49.5%`)** |
| | Code | `0.0805` (`3.05`) | `0.0787` (`3.71`) | Roughly tied (`-2.2%`) |

---

## 5. Artifacts

- Audit script: [`part_f_moonlight_audit.py`](../part_f_moonlight_audit.py)
- Plot script: [`plot_part_f.py`](../plot_part_f.py)
- Complete raw JSON results: [`part_f_moonlight_vs_deepseek_v2_lite.json`](part_f_moonlight_vs_deepseek_v2_lite.json)
- Hardware: Single RTX 4090 (24 GB VRAM), unmodified `ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1`.
