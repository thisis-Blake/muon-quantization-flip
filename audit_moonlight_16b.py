"""Part F (Task #2): Production 5.7T-Token Muon vs. AdamW Quantization Audit
(`moonshotai/Moonlight-16B-A3B` vs. `deepseek-ai/DeepSeek-V2-Lite`).

Real-world production-behavior confirmation complementing the strictly controlled
`OSP-1.4B-100B` ablation. Both models share the exact 27-layer 16B-A3B MLA-MoE
architecture family (`d_model=2048`, `kv_lora_rank=512`, 1 dense L0 + 26 MoE layers,
64 routed top-6 + 2 shared experts, `moe_intermediate_size=1408`, untied embeddings/head)
and 5.7T training token budget (note: different pretraining corpora & router nonlinearity,
so framed explicitly as real-world production confirmation).

Stages:
  1. Architecture & BF16 GGUF conversion parity (`convert_hf_to_gguf.py --outtype bf16`).
  2. Real `llama.cpp` (`full-cuda-v1.1.1`) BF16 `.kld` refs (`-ngl` partial offload <16GB VRAM),
     disjoint `llama-imatrix`, actual `.imatrix.gguf` `E[x_i^2]` anisotropy audit across MLA +
     dense + shared/routed MoE families, and `Q2_K`/`Q3_K_S`/`IQ3_S`/`Q4_K_M` (`plain` vs `+imatrix`)
     on WikiText-2 + Python Code (16,320 scored tokens each, paired chunk-bootstrap 95% CIs + z).
  3. Memory-safe layer-by-layer GPU streaming PyTorch audit (peak <2.5 GB VRAM!):
     - Weight spectrum (`erank`, `norm_entropy`, `rms`) across MLA, dense L0, shared MoE,
       routed MoE experts, embeddings, and `lm_head` + RMSNorm weight stats.
     - Activation kurtosis & channel `E[x_i^2]` anisotropy.
     - W/A flip check (`W3A16_asym_g32`, `W4A16_asym_g32`, `W8A8_tok`, `W16A4_tok`,
       `W4A4_tok`, `W4A4_g32`) on 8,160 scored tokens each on WikiText-2 + Python Code.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import subprocess
import sys
import time
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    DeepseekV2ForCausalLM,
    DeepseekV3ForCausalLM,
)
from transformers.masking_utils import create_causal_mask

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
DEFAULT_WORK_DIR = Path("/mnt/backup/models/routh-audit-part-f")
CONVERTER_DIR = DEFAULT_WORK_DIR / "converter_v111"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(CONVERTER_DIR / "gguf-py") not in sys.path:
    sys.path.insert(0, str(CONVERTER_DIR / "gguf-py"))

from gguf import GGUFReader  # type: ignore[import-not-found]
from audit_osp14b import (
    _channel_anisotropy,
    _compute_kurtosis_and_outlier,
    _compute_matrix_spectrum,
    build_eval_chunks_from_text,
    fake_quant_sym,
    fake_quant_weight_asym_g,
    paired_chunk_bootstrap,
    parse_chunks,
    parse_perplexity_output,
    single_chunk_bootstrap,
)

LLAMA_IMAGE = "ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1"
CORPORA = {"wiki": "wikitext2_test.txt", "code": "real_python_code.txt"}
IMATRIX_CORPUS = "imatrix_calib.txt"
CHUNKS = 64
CTX = 512
IMATRIX_CHUNKS = 40
THREADS = 16
BF16_NGL = 10  # 10/27 layers on GPU (~11.3 GB + buffers < 15 GB on RTX 4090)
PYTORCH_CHUNKS = 32  # 32 chunks x 255 scored tokens = 8,160 scored tokens/corpus

MODELS: dict[str, dict[str, Any]] = {
    "deepseek_v2_lite": {
        "repo": "deepseek-ai/DeepSeek-V2-Lite",
        "opt": "AdamW (5.7T)",
        "cls": DeepseekV2ForCausalLM,
        "local_subdir": "deepseek_v2_lite",
    },
    "moonlight_16b_a3b": {
        "repo": "moonshotai/Moonlight-16B-A3B",
        "opt": "Muon+AdamW Hybrid (5.7T)",
        "cls": DeepseekV3ForCausalLM,
        "local_subdir": "moonlight_16b_a3b",
    },
}

GGUF_QUANTS: list[tuple[str, str]] = [
    ("Q2_K", "q2k"),
    ("Q3_K_S", "q3ks"),
    ("IQ3_S", "iq3s"),
    ("Q4_K_M", "q4km"),
]

_CONTAINER_SEQ = itertools.count()


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def verify_gpu_is_4090(gpu_index: int) -> str:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(gpu_index),
            "--query-gpu=name,memory.free",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = proc.stdout.strip()
    if "4090" not in info:
        raise RuntimeError(f"Expected RTX 4090 at GPU index {gpu_index}, saw: {info!r}")
    _log(f"[gpu ] Verified GPU index {gpu_index}: {info}")
    return info


def run_docker_gpu(
    docker_args: list[str],
    what: str,
    *,
    gpu_index: int = 1,
    use_gpu: bool = True,
    log_path: Path | None = None,
) -> tuple[int, str, float]:
    cname = f"pf-moonlight-{os.getpid()}-{next(_CONTAINER_SEQ)}"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        cname,
        "--network",
        "none",
        "-u",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "CUDA_DEVICE_ORDER=PCI_BUS_ID",
    ]
    if use_gpu:
        cmd += ["--gpus", f"device={gpu_index}"]
    cmd += docker_args
    _log(f"[docker] {what} ({f'GPU {gpu_index}' if use_gpu else 'CPU'})")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = round(time.perf_counter() - t0, 2)
    combined = proc.stdout + "\n--- STDERR ---\n" + proc.stderr
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(combined, encoding="utf-8")
    if proc.returncode != 0:
        tail = "\n".join(combined.splitlines()[-35:])
        raise RuntimeError(f"Docker step {what!r} failed (rc={proc.returncode}):\n{tail}")
    return proc.returncode, combined, elapsed


# ---------------------------------------------------------------------------
# Stage 1: Convert HF -> BF16 GGUF (CPU only, unmodified v1.1.1 converter)
# ---------------------------------------------------------------------------


def convert_to_bf16_gguf(work_dir: Path, tag: str, hf_dir: Path) -> Path:
    gdir = work_dir / "gguf" / tag
    gdir.mkdir(parents=True, exist_ok=True)
    out = gdir / f"{tag}_bf16.gguf"
    if out.exists() and out.stat().st_size > 20_000_000_000:
        _log(f"[skip] BF16 GGUF exists: {out.name} ({out.stat().st_size/1e9:.2f} GB)")
        return out

    tmp = out.with_suffix(".tmp.gguf")
    if tmp.exists():
        tmp.unlink()
    t0 = time.perf_counter()
    log_file = work_dir / "logs" / f"convert_{tag}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    # Prefer unmodified Docker v1.1.1 converter (matches llama.cpp transformers BPE pre-tokenizer hashes);
    # for tiktoken-based Moonlight-16B-A3B (requires tiktoken), run the identical extracted v1.1.1 converter in host .venv.
    use_host_venv = (hf_dir / "tiktoken.model").exists()
    if not use_host_venv:
        _log(f"[run ] Converting {tag} -> {out.name} (CPU only, Docker v1.1.1 converter)...")
        args = [
            "-v", f"{hf_dir}:/hf:ro",
            "-v", f"{gdir}:/out",
            "--entrypoint", "python3", LLAMA_IMAGE,
            "/app/convert_hf_to_gguf.py", "/hf",
            "--outtype", "bf16",
            "--outfile", f"/out/{tmp.name}",
        ]
        run_docker_gpu(args, f"convert {tag}", use_gpu=False, log_path=log_file)
    else:
        _log(f"[run ] Converting {tag} -> {out.name} (CPU only, extracted v1.1.1 converter + host tiktoken)...")
        converter_py = CONVERTER_DIR / "convert_hf_to_gguf.py"
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS=str(THREADS),
            HF_HOME="/mnt/backup/models/routh-audit-hf",
            PYTHONPATH=f"{CONVERTER_DIR / 'gguf-py'}:{CONVERTER_DIR}",
        )
        cmd = [
            sys.executable,
            str(converter_py),
            str(hf_dir),
            "--outtype",
            "bf16",
            "--outfile",
            str(tmp),
        ]
        proc = subprocess.run(cmd, input="y\ny\ny\n", capture_output=True, text=True, env=env)
        log_file.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
        if proc.returncode != 0 or not tmp.exists():
            raise RuntimeError(f"convert_hf_to_gguf failed for {tag}:\n{proc.stderr[-1500:]}")

    tmp.replace(out)
    _log(f"[done] Converted {out.name} ({out.stat().st_size/1e9:.2f} GB in {time.perf_counter()-t0:.1f}s)")
    return out


# ---------------------------------------------------------------------------
# Stage 2: Real llama.cpp BF16 Ref + imatrix + Quant Ladder
# ---------------------------------------------------------------------------


def _audit_moe_imatrix_gguf_anisotropy(imat_gguf: Path) -> dict[str, Any]:
    """Audit actual llama-imatrix GGUF `in_sum2 / counts` anisotropy across MLA & MoE families."""
    r = GGUFReader(str(imat_gguf))
    raw = {t.name: np.asarray(t.data, dtype=np.float64).reshape(-1) for t in r.tensors}

    def _classify(base: str) -> str:
        if base == "output.weight":
            return "output"
        for suffix, fam in [
            (".attn_q.weight", "attn_q"),
            (".attn_kv_a_mqa.weight", "attn_kv_a"),
            (".attn_kv_b.weight", "attn_kv_b"),
            (".attn_k_b.weight", "attn_k_b"),
            (".attn_v_b.weight", "attn_v_b"),
            (".attn_output.weight", "attn_output"),
            (".ffn_gate_exps.weight", "routed_gate"),
            (".ffn_up_exps.weight", "routed_up"),
            (".ffn_down_exps.weight", "routed_down"),
            (".ffn_gate_shexp.weight", "shared_gate"),
            (".ffn_up_shexp.weight", "shared_up"),
            (".ffn_down_shexp.weight", "shared_down"),
            (".ffn_gate.weight", "dense_gate"),
            (".ffn_up.weight", "dense_up"),
            (".ffn_down.weight", "dense_down"),
            (".ffn_gate_inp.weight", "router"),
        ]:
            if base.endswith(suffix):
                return fam
        return "other"

    buckets: dict[str, list[dict[str, float]]] = {}
    sample_names: dict[str, str] = {}
    for name, arr in raw.items():
        if not name.endswith(".in_sum2"):
            continue
        base = name[: -len(".in_sum2")]
        counts = raw.get(base + ".counts")
        fam = _classify(base)
        sample_names.setdefault(fam, base)
        # Note: for stacked 3D MoE expert tensors (n_experts x d_in), counts has shape (n_experts,) or (1,)!
        if counts is not None and counts.size > 1 and arr.size % counts.size == 0:
            n_exp = counts.size
            arr2d = arr.reshape(n_exp, -1)
            for e in range(n_exp):
                if counts[e] <= 0:
                    continue
                mean_sq = arr2d[e] / float(counts[e])
                if np.all(mean_sq <= 0):
                    continue
                buckets.setdefault(fam, []).append(_channel_anisotropy(torch.from_numpy(mean_sq)))
        else:
            denom = float(counts[0]) if (counts is not None and counts.size > 0 and counts[0] > 0) else 1.0
            mean_sq = arr / denom
            if np.all(mean_sq <= 0):
                continue
            buckets.setdefault(fam, []).append(_channel_anisotropy(torch.from_numpy(mean_sq)))

    summary: dict[str, Any] = {}
    for fam, vals in sorted(buckets.items()):
        summary[fam] = {
            "n_entries": len(vals),
            "sample_tensor": sample_names[fam],
            "mean_max_over_median": round(float(np.mean([x["max_over_median"] for x in vals])), 3),
            "median_max_over_median": round(float(np.median([x["max_over_median"] for x in vals])), 3),
            "mean_cv": round(float(np.mean([x["cv"] for x in vals])), 4),
            "mean_ex2": round(float(np.mean([x["mean_ex2"] for x in vals])), 6),
        }
    return summary


def run_gguf_ladder(
    work_dir: Path,
    tag: str,
    bf16_gguf: Path,
    gpu_index: int,
    bf16_ngl: int = BF16_NGL,
) -> dict[str, Any]:
    gdir = bf16_gguf.parent
    kld_dir = work_dir / "kld" / tag
    kld_dir.mkdir(parents=True, exist_ok=True)
    log_dir = work_dir / "logs"
    state_dir = work_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    # 1. BF16 reference .kld on Wiki & Code (partial offload -ngl bf16_ngl to stay <15GB VRAM)
    bf16_bases: dict[str, Any] = {}
    for c, cfile in CORPORA.items():
        kld_file = kld_dir / f"{tag}_{c}_bf16.kld"
        st_file = state_dir / f"llama_base_{tag}_{c}.json"
        if kld_file.exists() and st_file.exists():
            bf16_bases[c] = json.loads(st_file.read_text(encoding="utf-8"))
            _log(f"[skip] BF16 base {tag}/{c}: PPL={bf16_bases[c]['ppl']}")
        else:
            tmp = kld_file.with_suffix(".kld.tmp")
            args = [
                "-v", f"{gdir}:/work:ro",
                "-v", f"{kld_dir}:/kld",
                "-v", f"{DATA_DIR}:/data:ro",
                "--entrypoint", "/app/llama", LLAMA_IMAGE,
                "perplexity", "-m", f"/work/{bf16_gguf.name}",
                "-f", f"/data/{cfile}",
                "--chunks", str(CHUNKS), "-c", str(CTX),
                "--kl-divergence-base", f"/kld/{tmp.name}",
                "-ngl", str(bf16_ngl), "-fa", "auto", "-t", str(THREADS),
            ]
            _, text, elapsed = run_docker_gpu(
                args, f"bf16 base {tag}/{c} (-ngl {bf16_ngl})", gpu_index=gpu_index, use_gpu=True, log_path=log_dir / f"base_{tag}_{c}.log"
            )
            tmp.replace(kld_file)
            parsed = parse_perplexity_output(text)
            rec = {"corpus": c, "ppl": parsed.get("ppl"), "ppl_stderr": parsed.get("ppl_stderr"), "ngl": bf16_ngl, "elapsed_sec": elapsed}
            st_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            bf16_bases[c] = rec
            _log(f"[done] BF16 base {tag}/{c}: PPL={rec['ppl']} ({elapsed}s)")

    # 2. Disjoint llama-imatrix (40 chunks x 512 on imatrix_calib.txt, partial offload -ngl bf16_ngl)
    imat_file = gdir / f"{tag}.imatrix.gguf"
    if not imat_file.exists():
        tmp = imat_file.with_suffix(".tmp.gguf")
        args = [
            "-v", f"{gdir}:/work",
            "-v", f"{DATA_DIR}:/data:ro",
            "--entrypoint", "/app/llama-imatrix", LLAMA_IMAGE,
            "-m", f"/work/{bf16_gguf.name}",
            "-f", f"/data/{IMATRIX_CORPUS}",
            "-o", f"/work/{tmp.name}",
            "--output-format", "gguf",
            "--chunks", str(IMATRIX_CHUNKS), "-c", str(CTX),
            "-ngl", str(bf16_ngl), "-fa", "auto", "-t", str(THREADS),
        ]
        run_docker_gpu(args, f"imatrix {tag} (-ngl {bf16_ngl})", gpu_index=gpu_index, use_gpu=True, log_path=log_dir / f"imatrix_{tag}.log")
        tmp.replace(imat_file)

    imat_aniso = _audit_moe_imatrix_gguf_anisotropy(imat_file)
    _log(f"[info] Audited {imat_file.name}: families={list(imat_aniso.keys())}")

    # 3. Quantize & evaluate plain + imatrix for Q2_K, Q3_K_S, IQ3_S, Q4_K_M (-ngl 99 fits 100% on 4090!)
    evals: dict[str, dict[str, Any]] = {"plain": {}, "imat": {}}
    imat_gains: dict[str, dict[str, Any]] = {}

    for mode in ("plain", "imat"):
        for qtype, qtag in GGUF_QUANTS:
            q_gguf = gdir / f"{tag}_{mode}_{qtag}.gguf"
            if not q_gguf.exists():
                tmp = q_gguf.with_suffix(".tmp.gguf")
                q_cmd = ["-v", f"{gdir}:/work", "--entrypoint", "/app/llama-quantize", LLAMA_IMAGE]
                if mode == "imat":
                    q_cmd += ["--imatrix", f"/work/{imat_file.name}"]
                q_cmd += [f"/work/{bf16_gguf.name}", f"/work/{tmp.name}", qtype, str(THREADS)]
                run_docker_gpu(
                    q_cmd, f"quant {tag} {mode} {qtype}", use_gpu=False, log_path=log_dir / f"quant_{tag}_{mode}_{qtag}.log"
                )
                tmp.replace(q_gguf)

            evals[mode][qtag] = {}
            for c, cfile in CORPORA.items():
                st_file = state_dir / f"llama_eval_{tag}_{mode}_{qtag}_{c}.json"
                if st_file.exists():
                    rec = json.loads(st_file.read_text(encoding="utf-8"))
                else:
                    kld_file = kld_dir / f"{tag}_{c}_bf16.kld"
                    args = [
                        "-v", f"{gdir}:/work:ro",
                        "-v", f"{kld_dir}:/kld:ro",
                        "-v", f"{DATA_DIR}:/data:ro",
                        "--entrypoint", "/app/llama", LLAMA_IMAGE,
                        "perplexity", "-m", f"/work/{q_gguf.name}",
                        "-f", f"/data/{cfile}",
                        "--chunks", str(CHUNKS), "-c", str(CTX),
                        "--kl-divergence-base", f"/kld/{kld_file.name}", "--kl-divergence",
                        "-ngl", "99", "-fa", "auto", "-t", str(THREADS),
                    ]
                    _, text, elapsed = run_docker_gpu(
                        args, f"eval {tag}/{mode}/{qtag}/{c}", gpu_index=gpu_index, use_gpu=True, log_path=log_dir / f"eval_{tag}_{mode}_{qtag}_{c}.log"
                    )
                    parsed = parse_perplexity_output(text)
                    chunks = parse_chunks(text)
                    delta_ce = math.log(parsed["ppl"] / parsed["base_ppl"]) if ("ppl" in parsed and "base_ppl" in parsed) else None
                    rec = {
                        **parsed,
                        "delta_ce": round(delta_ce, 6) if delta_ce is not None else None,
                        "file_bytes": q_gguf.stat().st_size,
                        "elapsed_sec": elapsed,
                        "chunks": chunks,
                    }
                    rec["boot_mean_kld_ci95"] = single_chunk_bootstrap(rec)
                    st_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                    _log(
                        f"[done] {tag:18s} | {mode:5s} {qtag:4s} | {c:4s} | PPL={rec['ppl']:.4f} "
                        f"(base={rec['base_ppl']:.4f}, dCE={rec['delta_ce']:+.4f}) | "
                        f"KLD={rec['mean_kld']:.5f} | p99={rec.get('p99_kld'):.4f} | Top1={rec['same_top1_pct']:.2f}%"
                    )
                evals[mode][qtag][c] = rec

    for _, qtag in GGUF_QUANTS:
        imat_gains[qtag] = {
            c: paired_chunk_bootstrap(evals["plain"][qtag][c], evals["imat"][qtag][c]) for c in CORPORA
        }

    # Strip verbose chunk arrays only when exporting final summary (keep state files full!)
    evals_compact: dict[str, dict[str, Any]] = {"plain": {}, "imat": {}}
    for mode in ("plain", "imat"):
        for _, qtag in GGUF_QUANTS:
            evals_compact[mode][qtag] = {
                c: {k: v for k, v in evals[mode][qtag][c].items() if k != "chunks"} for c in CORPORA
            }

    return {
        "bf16_bases": bf16_bases,
        "imatrix_gguf_anisotropy": imat_aniso,
        "evals": evals_compact,
        "imatrix_vs_plain_bootstrap": imat_gains,
    }


# ---------------------------------------------------------------------------
# Stage 3: Memory-Safe Streaming PyTorch Geometry + W/A Flip Check (<2.5 GB VRAM)
# ---------------------------------------------------------------------------


def _gram_spectrum_large(w_f32: torch.Tensor) -> dict[str, float]:
    """Compute exact singular-value erank & normalized entropy for tall matrices (V x D)
    via the tiny (D x D) Gram matrix W^T W."""
    # Ensure smaller dim is last
    if w_f32.shape[0] < w_f32.shape[1]:
        w_f32 = w_f32.T
    g = (w_f32.T @ w_f32).double()
    g = 0.5 * (g + g.T)
    evals = torch.linalg.eigvalsh(g).clamp_min(0.0)
    ps = evals / evals.sum().clamp_min(1e-30)
    ent = float(-(ps * ps.clamp_min(1e-30).log()).sum().item())
    erank = float(math.exp(ent))
    max_ent = math.log(float(w_f32.shape[1]))
    norm_ent = float(ent / max_ent) if max_ent > 0 else 0.0
    rms = float(w_f32.pow(2).mean().sqrt().item())
    return {
        "erank": round(erank, 3),
        "norm_entropy": round(norm_ent, 5),
        "rms": round(rms, 6),
        "absmax": round(float(w_f32.abs().max().item()), 6),
    }


def _layer_linear_modules(layer: nn.Module) -> list[tuple[str, nn.Linear]]:
    """All quantizable nn.Linear modules in a DeepseekV2/V3 DecoderLayer (excluding router gate)."""
    out: list[tuple[str, nn.Linear]] = []
    attn = layer.self_attn
    for attr in ("q_proj", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"):
        mod = getattr(attn, attr, None)
        if isinstance(mod, nn.Linear):
            out.append((f"attn.{attr}", mod))
    mlp = layer.mlp
    if hasattr(mlp, "shared_experts"):
        se = mlp.shared_experts
        for attr in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(se, attr, None)
            if isinstance(mod, nn.Linear):
                out.append((f"shexp.{attr}", mod))
    else:
        for attr in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(mlp, attr, None)
            if isinstance(mod, nn.Linear):
                out.append((f"dense.{attr}", mod))
    return out


def _quantize_param_tensor(w: torch.Tensor, wb: int, wm: str, wg: int | None) -> torch.Tensor:
    if wm == "asym":
        return fake_quant_weight_asym_g(w, bits=wb, group_size=wg)
    return fake_quant_sym(w, bits=wb, group_size=wg)


@contextmanager
def _quantized_layer_context(
    layer: nn.Module,
    wb: int | None,
    wm: str | None,
    wg: int | None,
    ab: int | None,
    ag: int | None,
):
    """Apply weight and/or activation fake quantization to a single DeepseekV2/V3 layer
    (MLA attention + dense/shared MLP + ALL 64 routed MoE experts), then restore cleanly.
    """
    saved_weights: list[tuple[nn.Parameter, torch.Tensor]] = []
    hooks = []
    orig_experts_forward = None
    experts_mod = getattr(layer.mlp, "experts", None)

    try:
        # 1. Quantize nn.Linear weights
        lins = _layer_linear_modules(layer)
        if wb is not None:
            for _, mod in lins:
                saved_weights.append((mod.weight, mod.weight.data.clone()))
                mod.weight.data.copy_(_quantize_param_tensor(mod.weight.data, wb, wm, wg))
            if experts_mod is not None:
                for p in (experts_mod.gate_up_proj, experts_mod.down_proj):
                    saved_weights.append((p, p.data.clone()))
                    p.data.copy_(_quantize_param_tensor(p.data, wb, wm, wg))

        # 2. Attach activation quantization pre-hooks to nn.Linear modules
        if ab is not None:
            def _pre_hook(_mod, inp):
                x = inp[0]
                return (fake_quant_sym(x, bits=ab, group_size=ag),) + inp[1:]

            for _, mod in lins:
                hooks.append(mod.register_forward_pre_hook(_pre_hook))

            # Wrap 3D-parameter DeepseekV2/V3Experts.forward so BOTH gate_up_proj AND down_proj inputs are quantized!
            if experts_mod is not None:
                orig_experts_forward = experts_mod.forward

                def _quant_experts_forward(self_exp, hidden_states, top_k_index, top_k_weights):
                    final_hidden_states = torch.zeros_like(hidden_states)
                    with torch.no_grad():
                        expert_mask = F.one_hot(top_k_index, num_classes=self_exp.num_experts + 1)
                        expert_mask = expert_mask.permute(2, 1, 0)
                        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

                    for expert_idx in expert_hit:
                        e = expert_idx[0]
                        if e == self_exp.num_experts:
                            continue
                        top_k_pos, token_idx = torch.where(expert_mask[e])
                        cur = hidden_states[token_idx]
                        cur_q = fake_quant_sym(cur, bits=ab, group_size=ag)
                        gate, up = F.linear(cur_q, self_exp.gate_up_proj[e]).chunk(2, dim=-1)
                        inter = self_exp.act_fn(gate) * up
                        inter_q = fake_quant_sym(inter, bits=ab, group_size=ag)
                        out_e = F.linear(inter_q, self_exp.down_proj[e])
                        out_e = out_e * top_k_weights[token_idx, top_k_pos, None]
                        final_hidden_states.index_add_(0, token_idx, out_e.to(final_hidden_states.dtype))
                    return final_hidden_states

                experts_mod.forward = types.MethodType(_quant_experts_forward, experts_mod)

        yield
    finally:
        for h in hooks:
            h.remove()
        if experts_mod is not None and orig_experts_forward is not None:
            experts_mod.forward = orig_experts_forward
        for p, orig_data in saved_weights:
            p.data.copy_(orig_data)


@torch.no_grad()
def _stream_forward_all_layers(
    model: nn.Module,
    chunks_ids: torch.Tensor,
    device: torch.device,
    *,
    wb: int | None = None,
    wm: str | None = None,
    wg: int | None = None,
    ab: int | None = None,
    ag: int | None = None,
    batch_size: int = 4,
    collect_geom: bool = False,
) -> tuple[torch.Tensor, dict[str, Any] | None]:
    """Stream `chunks_ids` (N_chunks, ctx) through a 16B MoE model ONE LAYER AT A TIME on GPU.
    Peak GPU VRAM < 2.5 GB! Returns post-final-norm hidden states `(N_chunks, ctx, d_model)` bf16 on CPU.
    """
    n_chunks, seq_len = chunks_ids.shape
    hidden_cpu = model.model.embed_tokens(chunks_ids).to(dtype=torch.bfloat16)

    # Precompute shared rotary embeddings & causal mask on GPU for batch_size
    model.model.rotary_emb.to(device)
    position_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    dummy_emb = torch.empty((1, seq_len, model.config.hidden_size), device=device, dtype=torch.bfloat16)
    pos_emb = model.model.rotary_emb(dummy_emb, position_ids)
    causal_mask = create_causal_mask(
        config=model.config,
        inputs_embeds=dummy_emb,
        attention_mask=None,
        cache=None,
        position_ids=position_ids,
    )
    del dummy_emb

    per_layer_act: list[dict[str, Any]] = []
    n_layers = int(model.config.num_hidden_layers)

    for L in range(n_layers):
        layer = model.model.layers[L]
        layer.to(device)

        geom_hooks = []
        resid_buf: list[torch.Tensor] = []
        post_ln2_buf: list[torch.Tensor] = []
        ex2_acc: dict[str, torch.Tensor] = {}
        n_tok_seen = 0

        if collect_geom:
            ex2_acc["q_in"] = torch.zeros(model.config.hidden_size, dtype=torch.float64)
            ex2_acc["kv_b_in"] = torch.zeros(model.config.kv_lora_rank, dtype=torch.float64)
            ex2_acc["o_in"] = torch.zeros(model.config.num_attention_heads * model.config.v_head_dim, dtype=torch.float64)
            ex2_acc["mlp_in"] = torch.zeros(model.config.hidden_size, dtype=torch.float64)

            def _h_resid(_m, inp):
                resid_buf.append(inp[0].detach().reshape(-1, inp[0].shape[-1])[::4].cpu())

            def _h_postln2(_m, _inp, out):
                post_ln2_buf.append(out.detach().reshape(-1, out.shape[-1])[::4].cpu())

            def _mk_ex2(k: str):
                def _h(_m, inp):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    ex2_acc[k] += (x * x).sum(dim=0, dtype=torch.float64).cpu()
                return _h

            geom_hooks.append(layer.register_forward_pre_hook(_h_resid))
            geom_hooks.append(layer.post_attention_layernorm.register_forward_hook(_h_postln2))
            geom_hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(_mk_ex2("q_in")))
            geom_hooks.append(layer.self_attn.kv_b_proj.register_forward_pre_hook(_mk_ex2("kv_b_in")))
            geom_hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(_mk_ex2("o_in")))
            geom_hooks.append(layer.mlp.register_forward_pre_hook(_mk_ex2("mlp_in")))

            if hasattr(layer.mlp, "shared_experts"):
                ex2_acc["shexp_down_in"] = torch.zeros(
                    layer.mlp.shared_experts.down_proj.in_features, dtype=torch.float64
                )
                geom_hooks.append(
                    layer.mlp.shared_experts.down_proj.register_forward_pre_hook(_mk_ex2("shexp_down_in"))
                )
            elif hasattr(layer.mlp, "down_proj"):
                ex2_acc["dense_down_in"] = torch.zeros(layer.mlp.down_proj.in_features, dtype=torch.float64)
                geom_hooks.append(layer.mlp.down_proj.register_forward_pre_hook(_mk_ex2("dense_down_in")))

        with _quantized_layer_context(layer, wb, wm, wg, ab, ag):
            for i in range(0, n_chunks, batch_size):
                xb = hidden_cpu[i : i + batch_size].to(device=device, dtype=torch.bfloat16)
                n_tok_seen += int(xb.shape[0] * xb.shape[1])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = layer(
                        xb,
                        position_embeddings=pos_emb,
                        attention_mask=causal_mask,
                        position_ids=position_ids,
                        use_cache=False,
                    )
                if isinstance(out, tuple):
                    out = out[0]
                hidden_cpu[i : i + batch_size].copy_(out.to(dtype=torch.bfloat16).cpu())

        for h in geom_hooks:
            h.remove()

        if collect_geom:
            r_cat = torch.cat(resid_buf, dim=0)
            p_cat = torch.cat(post_ln2_buf, dim=0)
            aniso = {k: _channel_anisotropy(v / float(n_tok_seen)) for k, v in ex2_acc.items()}
            per_layer_act.append(
                {
                    "layer": L,
                    "is_moe": hasattr(layer.mlp, "experts"),
                    "residual": _compute_kurtosis_and_outlier(r_cat),
                    "post_ln2": _compute_kurtosis_and_outlier(p_cat),
                    "imatrix_anisotropy": aniso,
                }
            )

        layer.to("cpu")
        torch.cuda.empty_cache()

    # Final RMSNorm on GPU
    model.model.norm.to(device)
    final_ln_samples: list[torch.Tensor] = []
    for i in range(0, n_chunks, batch_size):
        xb = hidden_cpu[i : i + batch_size].to(device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.model.norm(xb)
        if collect_geom:
            final_ln_samples.append(out.detach().reshape(-1, out.shape[-1])[::4].cpu())
        hidden_cpu[i : i + batch_size].copy_(out.to(dtype=torch.bfloat16).cpu())
    model.model.norm.to("cpu")
    model.model.rotary_emb.to("cpu")
    torch.cuda.empty_cache()

    geom_out = None
    if collect_geom:
        fln_stats = _compute_kurtosis_and_outlier(torch.cat(final_ln_samples, dim=0))
        geom_out = {"per_layer_activations": per_layer_act, "final_norm_activations": fln_stats}

    return hidden_cpu, geom_out


@torch.no_grad()
def _score_hidden_states_with_lm_head(
    lm_head: nn.Linear,
    cand_h_cpu: torch.Tensor,
    chunks_ids: torch.Tensor,
    device: torch.device,
    *,
    ref_h_cpu: torch.Tensor | None = None,
    ref_ce: float | None = None,
    batch_size: int = 2,
) -> dict[str, Any]:
    """Compute exact CE, PPL, Mean KLD, p99 KLD, Top-1 agreement, and chunk-bootstrap 95% CI
    on positions [CTX//2 .. CTX-2] (255 scored tokens/chunk -> 8,160 scored tokens for 32 chunks).
    """
    start_pos = CTX // 2
    n_scored = CTX // 2 - 1
    n_chunks = int(chunks_ids.shape[0])

    lm_head.to(device)
    tot_nll = 0.0
    tot_top1 = 0
    tot_tok = 0
    per_chunk_kld: list[float] = []
    all_tok_kld: list[np.ndarray] = []

    for i in range(0, n_chunks, batch_size):
        j = min(i + batch_size, n_chunks)
        hc = cand_h_cpu[i:j, start_pos : start_pos + n_scored, :].to(device=device, dtype=torch.bfloat16)
        targets = chunks_ids[i:j, start_pos + 1 : start_pos + 1 + n_scored].to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q_logits = lm_head(hc).float()
        nll = F.cross_entropy(q_logits.reshape(-1, q_logits.shape[-1]), targets.reshape(-1), reduction="sum")
        tot_nll += float(nll.item())
        tot_tok += int(targets.numel())

        if ref_h_cpu is not None:
            hr = ref_h_cpu[i:j, start_pos : start_pos + n_scored, :].to(device=device, dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                r_logits = lm_head(hr).float()
            r_lp = F.log_softmax(r_logits, dim=-1)
            q_lp = F.log_softmax(q_logits, dim=-1)
            r_p = r_lp.exp()
            tok_kl = (r_p * (r_lp - q_lp)).sum(dim=-1).clamp_min(0.0)  # (B, n_scored)
            per_chunk_kld.extend(tok_kl.mean(dim=-1).cpu().tolist())
            all_tok_kld.append(tok_kl.reshape(-1).cpu().numpy())
            tot_top1 += int((r_logits.argmax(dim=-1) == q_logits.argmax(dim=-1)).sum().item())

    lm_head.to("cpu")
    torch.cuda.empty_cache()

    ce = tot_nll / max(tot_tok, 1)
    if ref_h_cpu is None:
        return {"ref_ce": round(ce, 6), "ref_ppl": round(math.exp(ce), 5), "n_scored_tokens": tot_tok}

    flat_kl = np.concatenate(all_tok_kld, axis=0)
    arr_c = np.asarray(per_chunk_kld, dtype=np.float64)
    rng = np.random.default_rng(20261212)
    idx = rng.integers(0, len(arr_c), size=(10000, len(arr_c)))
    boot = arr_c[idx].mean(axis=1)

    return {
        "mean_kld": round(float(flat_kl.mean()), 6),
        "p99_kld": round(float(np.quantile(flat_kl, 0.99)), 6),
        "boot_mean_kld_ci95": [round(float(np.quantile(boot, 0.025)), 6), round(float(np.quantile(boot, 0.975)), 6)],
        "same_top1_pct": round(100.0 * tot_top1 / max(tot_tok, 1), 3),
        "ce": round(ce, 6),
        "delta_ce": round(ce - float(ref_ce), 6) if ref_ce is not None else None,
        "ppl": round(math.exp(ce), 5),
        "ref_ppl": round(math.exp(float(ref_ce)), 5) if ref_ce is not None else None,
        "n_scored_tokens": tot_tok,
    }


@torch.no_grad()
def run_streaming_pytorch_audit(
    work_dir: Path,
    tag: str,
    hf_dir: Path,
    model_cls: type,
    device: torch.device,
) -> dict[str, Any]:
    state_file = work_dir / "state" / f"pytorch_audit_{tag}.json"
    if state_file.exists():
        _log(f"[skip] PyTorch streaming geometry + W/A flip recorded for {tag}")
        return json.loads(state_file.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    _log(f"[run ] Loading {tag} on CPU (bf16) for streaming geometry + W/A flip audit...")
    tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=True, local_files_only=True)
    model = model_cls.from_pretrained(
        str(hf_dir),
        dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
    )
    model.eval()
    model.config.use_cache = False

    n_layers = int(model.config.num_hidden_layers)
    _log(f"[info] Loaded {tag} ({n_layers} layers) on CPU in {time.perf_counter()-t0:.1f}s")

    # ------------------------------------------------------------------
    # 1. Weight Spectrum Audit (MLA + Dense L0 + Shared MoE + Routed MoE + Emb/Head + Norms)
    # ------------------------------------------------------------------
    _log(f"[run ] Measuring weight spectra (erank / SV entropy / RMS) for {tag} on RTX 4090...")
    t_spec = time.perf_counter()
    fam_vals: dict[str, dict[str, list[float]]] = {}

    def _rec_spec(fam: str, st: dict[str, float]) -> None:
        d = fam_vals.setdefault(fam, {"erank": [], "norm_entropy": [], "rms": [], "absmax": []})
        for mk in ("erank", "norm_entropy", "rms", "absmax"):
            d[mk].append(float(st[mk]))

    norm_stats: dict[str, list[dict[str, float]]] = {"input_ln": [], "post_ln": [], "kv_a_ln": []}
    sampled_experts = [0, 8, 16, 24, 32, 40, 48, 56]

    for L in range(n_layers):
        layer = model.model.layers[L]
        # Norms
        for nk, mod in [
            ("input_ln", layer.input_layernorm),
            ("post_ln", layer.post_attention_layernorm),
            ("kv_a_ln", layer.self_attn.kv_a_layernorm),
        ]:
            w = mod.weight.detach().float()
            norm_stats[nk].append(
                {
                    "mean": float(w.mean().item()),
                    "std": float(w.std().item()),
                    "absmax": float(w.abs().max().item()),
                }
            )

        # MLA projections
        for attr in ("q_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"):
            w = getattr(layer.self_attn, attr).weight.detach().to(device=device, dtype=torch.float32)
            st = _compute_matrix_spectrum(w)
            st["absmax"] = round(float(w.abs().max().item()), 6)
            _rec_spec(f"mla.{attr}", st)
            _rec_spec("ALL_MLA", st)

        # Dense L0 or MoE L1..26
        mlp = layer.mlp
        if hasattr(mlp, "shared_experts"):
            for attr in ("gate_proj", "up_proj", "down_proj"):
                w = getattr(mlp.shared_experts, attr).weight.detach().to(device=device, dtype=torch.float32)
                st = _compute_matrix_spectrum(w)
                st["absmax"] = round(float(w.abs().max().item()), 6)
                _rec_spec(f"shared.{attr}", st)
                _rec_spec("ALL_SHARED_MOE", st)

            # Sample 8 evenly-spaced routed experts per MoE layer (26 * 8 = 208 experts!)
            gup = mlp.experts.gate_up_proj.detach()
            dn = mlp.experts.down_proj.detach()
            inter = mlp.experts.intermediate_dim
            for e in sampled_experts:
                wg = gup[e, :inter, :].to(device=device, dtype=torch.float32)
                wu = gup[e, inter:, :].to(device=device, dtype=torch.float32)
                wd = dn[e].to(device=device, dtype=torch.float32)
                for aname, wt in (("gate_proj", wg), ("up_proj", wu), ("down_proj", wd)):
                    st = _compute_matrix_spectrum(wt)
                    st["absmax"] = round(float(wt.abs().max().item()), 6)
                    _rec_spec(f"routed.{aname}", st)
                    _rec_spec("ALL_ROUTED_MOE", st)
        else:
            for attr in ("gate_proj", "up_proj", "down_proj"):
                w = getattr(mlp, attr).weight.detach().to(device=device, dtype=torch.float32)
                st = _compute_matrix_spectrum(w)
                st["absmax"] = round(float(w.abs().max().item()), 6)
                _rec_spec(f"dense_l0.{attr}", st)

    # Embeddings, lm_head, final norm
    emb_spec = _gram_spectrum_large(model.model.embed_tokens.weight.detach().to(device=device, dtype=torch.float32))
    head_spec = _gram_spectrum_large(model.lm_head.weight.detach().to(device=device, dtype=torch.float32))
    fn_w = model.model.norm.weight.detach().float()
    final_norm_stat = {
        "mean": round(float(fn_w.mean().item()), 6),
        "std": round(float(fn_w.std().item()), 6),
        "absmax": round(float(fn_w.abs().max().item()), 6),
    }
    torch.cuda.empty_cache()

    spec_summary = {
        fam: {mk: round(float(np.mean(vals)), 5) for mk, vals in d.items()} for fam, d in sorted(fam_vals.items())
    }
    spec_summary["embed_tokens"] = emb_spec
    spec_summary["lm_head"] = head_spec
    norm_summary = {
        nk: {
            "mean": round(float(np.mean([x["mean"] for x in arr])), 6),
            "std": round(float(np.mean([x["std"] for x in arr])), 6),
            "max_absmax": round(float(np.max([x["absmax"] for x in arr])), 6),
        }
        for nk, arr in norm_stats.items()
    }
    norm_summary["final_norm"] = final_norm_stat
    _log(
        f"[done] Spectra {tag} in {time.perf_counter()-t_spec:.1f}s | "
        f"MLA erank={spec_summary['ALL_MLA']['erank']:.1f} (H={spec_summary['ALL_MLA']['norm_entropy']:.4f}) | "
        f"Routed erank={spec_summary['ALL_ROUTED_MOE']['erank']:.1f} (H={spec_summary['ALL_ROUTED_MOE']['norm_entropy']:.4f}) | "
        f"Shared erank={spec_summary['ALL_SHARED_MOE']['erank']:.1f} | "
        f"lm_head erank={head_spec['erank']:.1f} rms={head_spec['rms']:.4f}"
    )

    # ------------------------------------------------------------------
    # 2. BF16 Streaming Reference + Activation Geometry (32 chunks x 512 = 8,160 scored tokens/corpus)
    # ------------------------------------------------------------------
    eval_chunks = {
        c: build_eval_chunks_from_text(tok, DATA_DIR / cfile, n_chunks=PYTORCH_CHUNKS, ctx=CTX)
        for c, cfile in CORPORA.items()
    }

    ref_h: dict[str, torch.Tensor] = {}
    ref_stats: dict[str, Any] = {}
    act_geom_wiki: dict[str, Any] = {}

    for c, ch in eval_chunks.items():
        t_ref = time.perf_counter()
        h_cpu, g_out = _stream_forward_all_layers(model, ch, device, collect_geom=(c == "wiki"))
        ref_h[c] = h_cpu
        ref_stats[c] = _score_hidden_states_with_lm_head(model.lm_head, h_cpu, ch, device)
        if g_out is not None:
            act_geom_wiki = g_out
        _log(
            f"[done] PyTorch BF16 ref {tag}/{c}: PPL={ref_stats[c]['ref_ppl']:.4f} "
            f"(CE={ref_stats[c]['ref_ce']:.5f}, {ref_stats[c]['n_scored_tokens']} tok, {time.perf_counter()-t_ref:.1f}s)"
        )

    pla = act_geom_wiki["per_layer_activations"]
    act_summary = {
        "mean_resid_tok_kurtosis": round(float(np.mean([r["residual"]["mean_token_excess_kurtosis"] for r in pla])), 4),
        "max_resid_tok_kurtosis": round(float(np.max([r["residual"]["mean_token_excess_kurtosis"] for r in pla])), 4),
        "mean_resid_global_kurtosis": round(float(np.mean([r["residual"]["global_excess_kurtosis"] for r in pla])), 4),
        "mean_resid_outlier_max_med": round(float(np.mean([r["residual"]["outlier_max_over_median"] for r in pla])), 3),
        "mean_post_ln2_tok_kurtosis": round(float(np.mean([r["post_ln2"]["mean_token_excess_kurtosis"] for r in pla])), 4),
        "max_post_ln2_tok_kurtosis": round(float(np.max([r["post_ln2"]["mean_token_excess_kurtosis"] for r in pla])), 4),
        "mean_post_ln2_outlier_max_med": round(float(np.mean([r["post_ln2"]["outlier_max_over_median"] for r in pla])), 3),
        "final_norm": act_geom_wiki["final_norm_activations"],
        "imatrix_anisotropy_mean": {
            k: {
                "max_over_median": round(
                    float(np.mean([r["imatrix_anisotropy"][k]["max_over_median"] for r in pla if k in r["imatrix_anisotropy"]])),
                    3,
                ),
                "cv": round(
                    float(np.mean([r["imatrix_anisotropy"][k]["cv"] for r in pla if k in r["imatrix_anisotropy"]])),
                    4,
                ),
            }
            for k in ("q_in", "kv_b_in", "o_in", "mlp_in", "shexp_down_in")
        },
    }
    _log(
        f"[info] Act geom {tag}: resid_kurt={act_summary['mean_resid_tok_kurtosis']:.2f} "
        f"(max={act_summary['max_resid_tok_kurtosis']:.2f}), post_ln2_kurt={act_summary['mean_post_ln2_tok_kurtosis']:.2f}, "
        f"q_in max/med={act_summary['imatrix_anisotropy_mean']['q_in']['max_over_median']:.1f}, "
        f"mlp_in max/med={act_summary['imatrix_anisotropy_mean']['mlp_in']['max_over_median']:.1f}"
    )

    # ------------------------------------------------------------------
    # 3. PyTorch W/A Quantization Flip Matrix (streaming, peak <2.5 GB VRAM!)
    # ------------------------------------------------------------------
    schemes = [
        ("W3A16_asym_g32", 3, "asym", 32, None, None),
        ("W4A16_asym_g32", 4, "asym", 32, None, None),
        ("W8A8_tok", 8, "sym", None, 8, None),
        ("W16A4_tok", None, None, None, 4, None),
        ("W4A4_tok", 4, "asym", 32, 4, None),
        ("W4A4_g32", 4, "asym", 32, 4, 32),
    ]
    flip_out: dict[str, dict[str, Any]] = {}
    for s_name, wb, wm, wg, ab, ag in schemes:
        t_s = time.perf_counter()
        flip_out[s_name] = {}
        for c, ch in eval_chunks.items():
            h_q, _ = _stream_forward_all_layers(
                model, ch, device, wb=wb, wm=wm, wg=wg, ab=ab, ag=ag, collect_geom=False
            )
            st = _score_hidden_states_with_lm_head(
                model.lm_head, h_q, ch, device, ref_h_cpu=ref_h[c], ref_ce=ref_stats[c]["ref_ce"]
            )
            flip_out[s_name][c] = st
            del h_q
        _log(
            f"  [flip {tag:18s} | {s_name:14s}] "
            f"Wiki KLD={flip_out[s_name]['wiki']['mean_kld']:.5f} (PPL={flip_out[s_name]['wiki']['ppl']:.3f}, Top1={flip_out[s_name]['wiki']['same_top1_pct']:.1f}%) | "
            f"Code KLD={flip_out[s_name]['code']['mean_kld']:.5f} (PPL={flip_out[s_name]['code']['ppl']:.3f}) [{time.perf_counter()-t_s:.1f}s]"
        )

    del model, ref_h
    gc.collect()
    torch.cuda.empty_cache()

    rec = {
        "tag": tag,
        "weight_spectrum_summary": spec_summary,
        "norm_weight_summary": norm_summary,
        "activation_geometry_summary": act_summary,
        "per_layer_activations": pla,
        "pytorch_bf16_refs": ref_stats,
        "pytorch_flip_matrix": flip_out,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description="Part F: Moonlight-16B-A3B vs DeepSeek-V2-Lite 5.7T Audit")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--gpu-index", type=int, default=1)
    parser.add_argument("--bf16-ngl", type=int, default=BF16_NGL)
    parser.add_argument(
        "--stage",
        choices=["convert", "gguf", "pytorch", "all"],
        default="all",
    )
    parser.add_argument("--output-json", type=Path, default=RESULTS_DIR / "part_f_moonlight_vs_deepseek_v2_lite.json")
    args = parser.parse_args()

    t_all = time.perf_counter()
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "convert":
        for tag, info in MODELS.items():
            hf_dir = work_dir / "hf_models" / info["local_subdir"]
            convert_to_bf16_gguf(work_dir, tag, hf_dir)
        _log(f"[convert done] Finished BF16 conversions in {time.perf_counter()-t_all:.1f}s")
        return

    gpu_info = verify_gpu_is_4090(args.gpu_index)
    device = torch.device("cuda:0")
    if "4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"PyTorch device is not RTX 4090: {torch.cuda.get_device_name(0)}")

    results: dict[str, Any] = {
        "meta": {
            "experiment": "part_f_production_5p7t_moonlight_vs_deepseek_v2_lite",
            "gpu": gpu_info,
            "llama_image": LLAMA_IMAGE,
            "llama_chunks": CHUNKS,
            "llama_scored_tokens_per_corpus": CHUNKS * (CTX // 2 - 1),
            "pytorch_chunks": PYTORCH_CHUNKS,
            "pytorch_scored_tokens_per_corpus": PYTORCH_CHUNKS * (CTX // 2 - 1),
            "bf16_ngl": args.bf16_ngl,
            "framing_note": (
                "Moonlight-16B-A3B and DeepSeek-V2-Lite share the exact 27-layer 16B-A3B MLA-MoE "
                "architecture family and 5.7T token budget, but differ in pretraining corpus, tokenizer "
                "vocab (163.8k vs 102.4k), and router nonlinearity (sigmoid noaux_tc vs softmax greedy). "
                "This audit is therefore a real-world production-behavior confirmation complementing "
                "the strictly controlled OSP-1.4B-100B ablation."
            ),
        },
        "models": {},
    }

    for tag, info in MODELS.items():
        _log(f"\n==================== {tag} ({info['repo']}) ====================")
        hf_dir = work_dir / "hf_models" / info["local_subdir"]
        cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
        bf16_gguf = convert_to_bf16_gguf(work_dir, tag, hf_dir)

        model_rec: dict[str, Any] = {
            "repo": info["repo"],
            "optimizer": info["opt"],
            "config_summary": {
                "architectures": cfg.get("architectures"),
                "num_hidden_layers": cfg.get("num_hidden_layers"),
                "hidden_size": cfg.get("hidden_size"),
                "intermediate_size": cfg.get("intermediate_size"),
                "moe_intermediate_size": cfg.get("moe_intermediate_size"),
                "n_routed_experts": cfg.get("n_routed_experts"),
                "n_shared_experts": cfg.get("n_shared_experts"),
                "num_experts_per_tok": cfg.get("num_experts_per_tok"),
                "kv_lora_rank": cfg.get("kv_lora_rank"),
                "q_lora_rank": cfg.get("q_lora_rank"),
                "num_attention_heads": cfg.get("num_attention_heads"),
                "qk_nope_head_dim": cfg.get("qk_nope_head_dim"),
                "qk_rope_head_dim": cfg.get("qk_rope_head_dim"),
                "v_head_dim": cfg.get("v_head_dim"),
                "vocab_size": cfg.get("vocab_size"),
                "scoring_func": cfg.get("scoring_func"),
                "tie_word_embeddings": cfg.get("tie_word_embeddings"),
            },
        }

        if args.stage in ("gguf", "all"):
            model_rec["llama_cpp_ladder"] = run_gguf_ladder(
                work_dir, tag, bf16_gguf, gpu_index=args.gpu_index, bf16_ngl=args.bf16_ngl
            )

        if args.stage in ("pytorch", "all"):
            model_rec["pytorch_audit"] = run_streaming_pytorch_audit(
                work_dir, tag, hf_dir, info["cls"], device
            )

        results["models"][tag] = model_rec

    # Cross-model comparisons (note: different tokenizers -> compare via self-KLD distributions & imatrix gain ratios!)
    if args.stage in ("gguf", "all"):
        ds_l = results["models"]["deepseek_v2_lite"]["llama_cpp_ladder"]
        ml_l = results["models"]["moonlight_16b_a3b"]["llama_cpp_ladder"]
        comp: dict[str, Any] = {"gguf_kld_ratios": {}, "imatrix_blinding_comparison": {}}
        for _, qtag in GGUF_QUANTS:
            comp["gguf_kld_ratios"][qtag] = {}
            comp["imatrix_blinding_comparison"][qtag] = {}
            for c in CORPORA:
                comp["gguf_kld_ratios"][qtag][c] = {}
                for mode in ("plain", "imat"):
                    dk = ds_l["evals"][mode][qtag][c]["mean_kld"]
                    mk = ml_l["evals"][mode][qtag][c]["mean_kld"]
                    comp["gguf_kld_ratios"][qtag][c][mode] = {
                        "deepseek_kld": dk,
                        "moonlight_kld": mk,
                        "moonlight_vs_deepseek_pct": round(100.0 * (mk - dk) / max(dk, 1e-30), 2),
                        "moonlight_over_deepseek_ratio": round(mk / max(dk, 1e-30), 3),
                    }
                d_gain = -ds_l["imatrix_vs_plain_bootstrap"][qtag][c]["delta_mean_kld_pct"]
                m_gain = -ml_l["imatrix_vs_plain_bootstrap"][qtag][c]["delta_mean_kld_pct"]
                comp["imatrix_blinding_comparison"][qtag][c] = {
                    "deepseek_imat_reduction_pct": round(d_gain, 2),
                    "moonlight_imat_reduction_pct": round(m_gain, 2),
                    "blinding_ratio_ds_over_ml": round(d_gain / m_gain, 3) if m_gain > 0.01 else None,
                }
        results["cross_model_gguf_summary"] = comp

    if args.stage in ("pytorch", "all"):
        ds_p = results["models"]["deepseek_v2_lite"]["pytorch_audit"]["pytorch_flip_matrix"]
        ml_p = results["models"]["moonlight_16b_a3b"]["pytorch_audit"]["pytorch_flip_matrix"]
        pcomp: dict[str, Any] = {}
        for s_name in ds_p:
            pcomp[s_name] = {}
            for c in CORPORA:
                dk = ds_p[s_name][c]["mean_kld"]
                mk = ml_p[s_name][c]["mean_kld"]
                pcomp[s_name][c] = {
                    "deepseek_kld": dk,
                    "moonlight_kld": mk,
                    "moonlight_vs_deepseek_pct": round(100.0 * (mk - dk) / max(dk, 1e-30), 2),
                    "deepseek_ppl": ds_p[s_name][c]["ppl"],
                    "moonlight_ppl": ml_p[s_name][c]["ppl"],
                }
        results["cross_model_pytorch_summary"] = pcomp

    results["meta"]["total_elapsed_sec"] = round(time.perf_counter() - t_all, 2)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    tmp.replace(args.output_json)
    _log(f"[ALL DONE] Saved {args.output_json} in {results['meta']['total_elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
