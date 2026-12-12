"""Part E Addendum (Task #1): 1T-Muon-OSP Head/Embedding Table Isolation & output_norm Unfolding.

Directly tests whether the large llama.cpp Q4_K_M+imatrix KLD gap on
`1T-Muon-SSNorm-EmbProj` (+586% vs. 1T-Adam, while PyTorch W4A16 with BF16
head/embeds was +12%) is caused by:
  - Default GGUF quantization of scaled-up `token_embd.weight` (EmbProj, rms=3.29)
    and `output.weight` (pre-folded SSNorm output_norm=0.05 -> lm_head max=93.5), OR
  - True transformer-body weight spectrum + `--imatrix` blinding.

Controls evaluated on WikiText-2 + Python Code (16,320 scored tokens each,
paired chunk-bootstrap 95% CIs & z-scores, unmodified llama.cpp full-cuda-v1.1.1):
  - Control A (`q8_0` tables): Both `1t_adam` and `1t_muon_ssnorm_embproj` quantized to
    Q2_K, IQ3_S, Q4_K_M (plain & +imatrix) with `--output-tensor-type q8_0 --token-embedding-type q8_0`.
  - Control B (`bf16` tables): Same with `--output-tensor-type bf16 --token-embedding-type bf16`
    (exact apples-to-apples match to PyTorch W4A16 BF16 head/embeds).
  - Control C (Unfolded `output_norm` on `1t_muon_ssnorm_embproj`): Unfolded BF16 GGUF with
    `output_norm.weight *= 20.0` (0.05 -> 1.0) and `output.weight /= 20.0` (rms 4.90 -> 0.245,
    max 93.5 -> 4.68). First asserts < 1e-4 BF16 KLD and relative PPL equivalence vs.
    original `1t_muon_ssnorm_embproj_bf16.gguf`, then runs fresh imatrix + standard Q2_K,
    IQ3_S, Q4_K_M (plain & +imatrix, default table types).
  - Diagnostic split on Q4_K_M (`1t_muon_ssnorm_embproj` only): `--output-tensor-type bf16`
    alone vs. `--token-embedding-type bf16` alone to isolate lm_head vs. embed_tokens.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
CONVERTER = ROOT_DIR / "tools" / "llama_cpp_convert" / "convert_hf_to_gguf.py"
GGUF_PY_DIR = ROOT_DIR / "tools" / "llama_cpp_convert" / "gguf-py"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(GGUF_PY_DIR))

from gguf import GGUFReader  # type: ignore[import-not-found]
from audit_osp14b import (
    paired_chunk_bootstrap,
    parse_chunks,
    parse_perplexity_output,
    single_chunk_bootstrap,
)

LLAMA_IMAGE = "ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1"
DEFAULT_WORK_DIR = Path("/mnt/backup/models/routh-audit-osp14b")
CORPORA = {"wiki": "wikitext2_test.txt", "code": "real_python_code.txt"}
IMATRIX_CORPUS = "imatrix_calib.txt"
CHUNKS = 64
CTX = 512
IMATRIX_CHUNKS = 40
THREADS = 16
QUANTS = [("Q2_K", "q2k"), ("IQ3_S", "iq3s"), ("Q4_K_M", "q4km")]
UNFOLD_SCALE = 16.0  # Exact power-of-two (2^4): zero BF16 mantissa rounding, output_norm 0.050 -> 0.801, lm_head rms 4.90 -> 0.306 (matches 1t_adam 0.308!)

_CONTAINER_SEQ = itertools.count()
_LAUNCHER = (
    "import os, runpy, sys; s = sys.argv[1]; sys.path.insert(0, os.path.dirname(s)); "
    "sys.argv = sys.argv[1:]; runpy.run_path(s, run_name='__main__')"
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_docker_gpu(
    docker_args: list[str],
    what: str,
    *,
    gpu_index: int = 1,
    use_gpu: bool = True,
    log_path: Path | None = None,
) -> tuple[int, str, float]:
    cname = f"pe-ctrl1t-{os.getpid()}-{next(_CONTAINER_SEQ)}"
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
        tail = "\n".join(combined.splitlines()[-30:])
        raise RuntimeError(f"Docker step {what!r} failed (rc={proc.returncode}):\n{tail}")
    return proc.returncode, combined, elapsed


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


def build_unfolded_1t_muon_bf16(work_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Create unfolded 1T-Muon-SSNorm-EmbProj BF16 GGUF:
    output_norm.weight *= 20.0 (0.05005 -> 1.0010), output.weight /= 20.0 (rms 4.90 -> 0.245, max 93.5 -> 4.68).
    """
    src_hf = work_dir / "hf_models" / "1t_muon_ssnorm_embproj"
    dst_hf = work_dir / "hf_models" / "1t_muon_unfolded"
    out_dir = work_dir / "gguf" / "controls_1t" / "1t_muon_unfolded"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gguf = out_dir / "1t_muon_unfolded_bf16.gguf"
    stats_path = out_dir / "unfold_tensor_stats.json"

    if out_gguf.exists() and stats_path.exists():
        _log(f"[skip] Unfolded BF16 GGUF exists: {out_gguf.name}")
        return out_gguf, json.loads(stats_path.read_text(encoding="utf-8"))

    dst_hf.mkdir(parents=True, exist_ok=True)
    for item in src_hf.iterdir():
        if item.name == "model.safetensors":
            continue
        dst_item = dst_hf / item.name
        if not dst_item.exists():
            if item.is_file():
                shutil.copy2(item, dst_item)

    _log("[run ] Loading 1t_muon_ssnorm_embproj model.safetensors for output_norm unfolding...")
    sd = load_file(str(src_hf / "model.safetensors"), device="cpu")
    orig_norm = sd["model.norm.weight"].float()
    orig_head = sd["lm_head.weight"].float()
    orig_emb = sd["model.embed_tokens.weight"].float()

    # Keep model.norm.weight in float32 so 20.0x scale is bit-exact (GGUF stores norm as F32 anyway).
    new_norm = (orig_norm * UNFOLD_SCALE).to(torch.float32)
    new_head = (orig_head / UNFOLD_SCALE).to(torch.bfloat16)

    sd["model.norm.weight"] = new_norm
    sd["lm_head.weight"] = new_head

    # Check mathematical product invariance on CPU
    orig_prod = (orig_head * orig_norm.unsqueeze(0)).float()
    new_prod = (new_head.float() * new_norm.unsqueeze(0)).float()
    max_rel_err = float((orig_prod - new_prod).abs().max().item() / orig_prod.abs().max().clamp_min(1e-12).item())
    rms_rel_err = float(
        (orig_prod - new_prod).pow(2).mean().sqrt().item() / orig_prod.pow(2).mean().sqrt().clamp_min(1e-12).item()
    )

    stats = {
        "unfold_scale": UNFOLD_SCALE,
        "orig_output_norm_mean": round(float(orig_norm.mean().item()), 6),
        "new_output_norm_mean": round(float(new_norm.mean().item()), 6),
        "orig_lm_head_rms": round(float(orig_head.pow(2).mean().sqrt().item()), 6),
        "orig_lm_head_absmax": round(float(orig_head.abs().max().item()), 6),
        "new_lm_head_rms": round(float(new_head.float().pow(2).mean().sqrt().item()), 6),
        "new_lm_head_absmax": round(float(new_head.float().abs().max().item()), 6),
        "embed_tokens_rms_unchanged": round(float(orig_emb.pow(2).mean().sqrt().item()), 6),
        "embed_tokens_absmax_unchanged": round(float(orig_emb.abs().max().item()), 6),
        "product_max_rel_err": round(max_rel_err, 6),
        "product_rms_rel_err": round(rms_rel_err, 6),
    }
    _log(
        f"[info] Unfolded tensors: output_norm {stats['orig_output_norm_mean']} -> {stats['new_output_norm_mean']} | "
        f"lm_head rms {stats['orig_lm_head_rms']} -> {stats['new_lm_head_rms']}, "
        f"absmax {stats['orig_lm_head_absmax']} -> {stats['new_lm_head_absmax']} | "
        f"product rms_rel_err={rms_rel_err:.6f}"
    )

    save_file(sd, str(dst_hf / "model.safetensors"))
    del sd

    tmp = out_gguf.with_suffix(".tmp.gguf")
    _log(f"[run ] Converting unfolded HF checkpoint -> {out_gguf.name} (CPU)...")
    t0 = time.perf_counter()
    cmd = [
        sys.executable,
        "-I",
        "-c",
        _LAUNCHER,
        str(CONVERTER),
        str(dst_hf),
        "--outtype",
        "bf16",
        "--outfile",
        str(tmp),
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(THREADS))
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(ROOT_DIR))
    log_file = work_dir / "logs_controls_1t" / "convert_1t_muon_unfolded.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0 or not tmp.exists():
        raise RuntimeError(f"convert_hf_to_gguf failed:\n{proc.stderr[-1500:]}")
    tmp.replace(out_gguf)

    # Verify GGUF tensor stats directly
    r = GGUFReader(str(out_gguf))
    gguf_check = {}
    for t in r.tensors:
        if t.name in ("output_norm.weight", "output.weight", "token_embd.weight"):
            arr = np.asarray(t.data)
            if t.tensor_type.name == "BF16":
                f32 = (arr.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                f32 = arr.astype(np.float32)
            gguf_check[t.name] = {
                "type": t.tensor_type.name,
                "rms": round(float(np.sqrt(np.mean(f32**2))), 6),
                "absmax": round(float(np.abs(f32).max()), 6),
            }
    stats["gguf_verified"] = gguf_check
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    _log(f"[done] Built {out_gguf.name} in {time.perf_counter()-t0:.1f}s | gguf_verified={gguf_check}")
    return out_gguf, stats


def eval_gguf_against_kld(
    gguf_path: Path,
    kld_path: Path,
    corpus_key: str,
    state_path: Path,
    log_path: Path,
    gpu_index: int,
    label: str,
) -> dict[str, Any]:
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))

    args = [
        "-v", f"{gguf_path.parent}:/work:ro",
        "-v", f"{kld_path.parent}:/kld:ro",
        "-v", f"{DATA_DIR}:/data:ro",
        "--entrypoint", "/app/llama", LLAMA_IMAGE,
        "perplexity", "-m", f"/work/{gguf_path.name}",
        "-f", f"/data/{CORPORA[corpus_key]}",
        "--chunks", str(CHUNKS), "-c", str(CTX),
        "--kl-divergence-base", f"/kld/{kld_path.name}", "--kl-divergence",
        "-ngl", "99", "-fa", "on", "-t", str(THREADS),
    ]
    _, text, elapsed = run_docker_gpu(args, f"eval {label}/{corpus_key}", gpu_index=gpu_index, use_gpu=True, log_path=log_path)
    parsed = parse_perplexity_output(text)
    chunks = parse_chunks(text)
    delta_ce = math.log(parsed["ppl"] / parsed["base_ppl"]) if ("ppl" in parsed and "base_ppl" in parsed) else None
    rec = {
        **parsed,
        "delta_ce": round(delta_ce, 6) if delta_ce is not None else None,
        "file_bytes": gguf_path.stat().st_size,
        "elapsed_sec": elapsed,
        "chunks": chunks,
    }
    rec["boot_mean_kld_ci95"] = single_chunk_bootstrap(rec)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    _log(
        f"[done] {label:42s} | {corpus_key:4s} | PPL={rec['ppl']:.4f} (base={rec['base_ppl']:.4f}) | "
        f"KLD={rec['mean_kld']:.5f} | p99={rec.get('p99_kld'):.4f} | Top1={rec['same_top1_pct']:.2f}%"
    )
    return rec


def quantize_gguf(
    bf16_gguf: Path,
    out_gguf: Path,
    qtype: str,
    imat_gguf: Path | None,
    extra_flags: list[str],
    log_path: Path,
    label: str,
) -> Path:
    if out_gguf.exists():
        return out_gguf
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_gguf.with_suffix(".tmp.gguf")
    mounts = [
        "-v", f"{bf16_gguf.parent}:/src:ro",
        "-v", f"{out_gguf.parent}:/dst",
    ]
    q_cmd = mounts[:]
    if imat_gguf is not None:
        q_cmd += ["-v", f"{imat_gguf.parent}:/imat:ro"]
    q_cmd += ["--entrypoint", "/app/llama-quantize", LLAMA_IMAGE]
    if imat_gguf is not None:
        q_cmd += ["--imatrix", f"/imat/{imat_gguf.name}"]
    q_cmd += extra_flags
    q_cmd += [f"/src/{bf16_gguf.name}", f"/dst/{tmp.name}", qtype, str(THREADS)]
    run_docker_gpu(q_cmd, f"quant {label}", use_gpu=False, log_path=log_path)
    tmp.replace(out_gguf)
    return out_gguf


def compute_imatrix(bf16_gguf: Path, imat_gguf: Path, gpu_index: int, log_path: Path, label: str) -> Path:
    if imat_gguf.exists():
        _log(f"[skip] imatrix exists: {imat_gguf.name}")
        return imat_gguf
    tmp = imat_gguf.with_suffix(".tmp.gguf")
    args = [
        "-v", f"{bf16_gguf.parent}:/work",
        "-v", f"{DATA_DIR}:/data:ro",
        "--entrypoint", "/app/llama-imatrix", LLAMA_IMAGE,
        "-m", f"/work/{bf16_gguf.name}",
        "-f", f"/data/{IMATRIX_CORPUS}",
        "-o", f"/work/{tmp.name}",
        "--output-format", "gguf",
        "--chunks", str(IMATRIX_CHUNKS), "-c", str(CTX),
        "-ngl", "99", "-fa", "on", "-t", str(THREADS),
    ]
    run_docker_gpu(args, f"imatrix {label}", gpu_index=gpu_index, use_gpu=True, log_path=log_path)
    tmp.replace(imat_gguf)
    return imat_gguf


def inspect_imatrix_output_entry(imat_gguf: Path) -> dict[str, Any]:
    r = GGUFReader(str(imat_gguf))
    raw = {t.name: np.asarray(t.data, dtype=np.float64).reshape(-1) for t in r.tensors}
    out = {}
    for k in ("output.weight", "blk.0.attn_q.weight", "blk.0.ffn_down.weight"):
        s2 = raw.get(k + ".in_sum2")
        cnt = raw.get(k + ".counts")
        if s2 is not None:
            denom = float(cnt[0]) if (cnt is not None and cnt.size > 0 and cnt[0] > 0) else 1.0
            ex2 = s2 / denom
            med = float(np.median(ex2))
            mx = float(ex2.max())
            mn = float(ex2.mean())
            sd = float(ex2.std())
            out[k] = {
                "mean_ex2": round(mn, 8),
                "max_over_median": round(mx / max(med, 1e-30), 4),
                "cv": round(sd / max(mn, 1e-30), 5),
            }
    return out


def strip_chunks(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if k != "chunks"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Part E Task #1: 1T-Muon-OSP Head/Embedding Isolation & Unfolding")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--gpu-index", type=int, default=1)
    parser.add_argument("--output-json", type=Path, default=RESULTS_DIR / "part_e_1t_head_unfold_controls.json")
    args = parser.parse_args()

    work_dir = args.work_dir
    gpu_info = verify_gpu_is_4090(args.gpu_index)
    t_all = time.perf_counter()

    state_dir = work_dir / "state_controls_1t"
    log_dir = work_dir / "logs_controls_1t"
    ctrl_gguf_root = work_dir / "gguf" / "controls_1t"
    state_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    ctrl_gguf_root.mkdir(parents=True, exist_ok=True)

    # Load existing default-table baselines for 1t_adam and 1t_muon_ssnorm_embproj
    orig_evals: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for ckpt in ("1t_adam", "1t_muon_ssnorm_embproj"):
        orig_evals[ckpt] = {"plain": {}, "imat": {}}
        for mode in ("plain", "imat"):
            for _, qtag in QUANTS:
                orig_evals[ckpt][mode][qtag] = {}
                for c in CORPORA:
                    st = work_dir / "state" / f"llama_eval_{ckpt}_{mode}_{qtag}_{c}.json"
                    if not st.exists():
                        raise FileNotFoundError(f"Missing baseline eval state: {st}")
                    orig_evals[ckpt][mode][qtag][c] = json.loads(st.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Control A (q8_0 tables) and Control B (bf16 tables)
    # ------------------------------------------------------------------
    table_controls = {
        "ctrl_a_q8_0_tables": ["--output-tensor-type", "q8_0", "--token-embedding-type", "q8_0"],
        "ctrl_b_bf16_tables": ["--output-tensor-type", "bf16", "--token-embedding-type", "bf16"],
    }
    ctrl_evals: dict[str, dict[str, dict[str, dict[str, dict[str, Any]]]]] = {}

    for ctrl_name, extra_flags in table_controls.items():
        ctrl_evals[ctrl_name] = {}
        for ckpt in ("1t_adam", "1t_muon_ssnorm_embproj"):
            ctrl_evals[ctrl_name][ckpt] = {"plain": {}, "imat": {}}
            bf16_gguf = work_dir / "gguf" / ckpt / f"{ckpt}_bf16.gguf"
            imat_gguf = work_dir / "gguf" / ckpt / f"{ckpt}.imatrix.gguf"
            for mode in ("plain", "imat"):
                for qtype, qtag in QUANTS:
                    out_gguf = ctrl_gguf_root / ctrl_name / ckpt / f"{ckpt}_{ctrl_name}_{mode}_{qtag}.gguf"
                    quantize_gguf(
                        bf16_gguf=bf16_gguf,
                        out_gguf=out_gguf,
                        qtype=qtype,
                        imat_gguf=imat_gguf if mode == "imat" else None,
                        extra_flags=extra_flags,
                        log_path=log_dir / f"quant_{ctrl_name}_{ckpt}_{mode}_{qtag}.log",
                        label=f"{ctrl_name}/{ckpt}/{mode}/{qtag}",
                    )
                    ctrl_evals[ctrl_name][ckpt][mode][qtag] = {}
                    for c in CORPORA:
                        kld_ref = work_dir / "kld" / ckpt / f"{ckpt}_{c}_bf16.kld"
                        rec = eval_gguf_against_kld(
                            gguf_path=out_gguf,
                            kld_path=kld_ref,
                            corpus_key=c,
                            state_path=state_dir / f"eval_{ctrl_name}_{ckpt}_{mode}_{qtag}_{c}.json",
                            log_path=log_dir / f"eval_{ctrl_name}_{ckpt}_{mode}_{qtag}_{c}.log",
                            gpu_index=args.gpu_index,
                            label=f"{ctrl_name}/{ckpt}/{mode}/{qtag}",
                        )
                        ctrl_evals[ctrl_name][ckpt][mode][qtag][c] = rec

    # ------------------------------------------------------------------
    # Control C: Unfolded output_norm on 1t_muon_ssnorm_embproj
    # ------------------------------------------------------------------
    unfolded_bf16, unfold_tensor_stats = build_unfolded_1t_muon_bf16(work_dir)

    # Assert < 1e-4 BF16 KLD and relative PPL equivalence vs original 1t_muon_ssnorm_embproj_bf16.gguf!
    unfold_bf16_equiv: dict[str, Any] = {}
    for c in CORPORA:
        kld_ref = work_dir / "kld" / "1t_muon_ssnorm_embproj" / f"1t_muon_ssnorm_embproj_{c}_bf16.kld"
        orig_base = json.loads((work_dir / "state" / f"llama_base_1t_muon_ssnorm_embproj_{c}.json").read_text(encoding="utf-8"))
        orig_bf16_ppl = float(orig_base["ppl"])
        rec = eval_gguf_against_kld(
            gguf_path=unfolded_bf16,
            kld_path=kld_ref,
            corpus_key=c,
            state_path=state_dir / f"eval_unfolded_bf16_equiv_{c}.json",
            log_path=log_dir / f"eval_unfolded_bf16_equiv_{c}.log",
            gpu_index=args.gpu_index,
            label="ctrl_c_unfolded_bf16_equiv",
        )
        rel_ppl_diff = abs(rec["ppl"] - orig_bf16_ppl) / max(orig_bf16_ppl, 1e-12)
        kld_abs = abs(float(rec["mean_kld"]))
        unfold_bf16_equiv[c] = {
            **strip_chunks(rec),
            "orig_bf16_ppl": orig_bf16_ppl,
            "rel_ppl_diff_vs_orig_bf16": round(rel_ppl_diff, 8),
            "passed_1e4_kld": bool(kld_abs < 1e-4),
            "passed_1e4_ppl": bool(rel_ppl_diff < 1e-4),
        }
        _log(
            f"[check] Unfolded BF16 equiv ({c}): mean_kld={rec['mean_kld']:.8f} (<1e-4? {kld_abs < 1e-4}), "
            f"PPL={rec['ppl']:.6f} vs orig_bf16={orig_bf16_ppl:.6f} (rel_diff={rel_ppl_diff:.8f})"
        )
        if not (kld_abs < 1e-4 and rel_ppl_diff < 1e-4):
            raise AssertionError(
                f"Unfolded BF16 equivalence FAILED on {c}: kld={rec['mean_kld']}, rel_ppl_diff={rel_ppl_diff}"
            )

    # Compute fresh imatrix on unfolded BF16 GGUF
    unfolded_imat = unfolded_bf16.parent / "1t_muon_unfolded.imatrix.gguf"
    compute_imatrix(
        bf16_gguf=unfolded_bf16,
        imat_gguf=unfolded_imat,
        gpu_index=args.gpu_index,
        log_path=log_dir / "imatrix_1t_muon_unfolded.log",
        label="1t_muon_unfolded",
    )
    imat_scale_compare = {
        "orig_1t_muon": inspect_imatrix_output_entry(
            work_dir / "gguf" / "1t_muon_ssnorm_embproj" / "1t_muon_ssnorm_embproj.imatrix.gguf"
        ),
        "unfolded_1t_muon": inspect_imatrix_output_entry(unfolded_imat),
        "orig_1t_adam": inspect_imatrix_output_entry(
            work_dir / "gguf" / "1t_adam" / "1t_adam.imatrix.gguf"
        ),
    }

    ctrl_c_evals: dict[str, dict[str, dict[str, Any]]] = {"plain": {}, "imat": {}}
    for mode in ("plain", "imat"):
        for qtype, qtag in QUANTS:
            out_gguf = unfolded_bf16.parent / f"1t_muon_unfolded_{mode}_{qtag}.gguf"
            quantize_gguf(
                bf16_gguf=unfolded_bf16,
                out_gguf=out_gguf,
                qtype=qtype,
                imat_gguf=unfolded_imat if mode == "imat" else None,
                extra_flags=[],  # standard default table types!
                log_path=log_dir / f"quant_ctrl_c_{mode}_{qtag}.log",
                label=f"ctrl_c_unfolded/{mode}/{qtag}",
            )
            ctrl_c_evals[mode][qtag] = {}
            for c in CORPORA:
                kld_ref = work_dir / "kld" / "1t_muon_ssnorm_embproj" / f"1t_muon_ssnorm_embproj_{c}_bf16.kld"
                rec = eval_gguf_against_kld(
                    gguf_path=out_gguf,
                    kld_path=kld_ref,
                    corpus_key=c,
                    state_path=state_dir / f"eval_ctrl_c_unfolded_{mode}_{qtag}_{c}.json",
                    log_path=log_dir / f"eval_ctrl_c_unfolded_{mode}_{qtag}_{c}.log",
                    gpu_index=args.gpu_index,
                    label=f"ctrl_c_unfolded/{mode}/{qtag}",
                )
                ctrl_c_evals[mode][qtag][c] = rec

    # ------------------------------------------------------------------
    # Bonus 1-table diagnostic on 1t_muon_ssnorm_embproj Q4_K_M:
    # isolate output.weight alone vs token_embd.weight alone (and unfolded + embd bf16!)
    # ------------------------------------------------------------------
    diag_arms = {
        "diag_output_only_bf16": (
            work_dir / "gguf" / "1t_muon_ssnorm_embproj" / "1t_muon_ssnorm_embproj_bf16.gguf",
            work_dir / "gguf" / "1t_muon_ssnorm_embproj" / "1t_muon_ssnorm_embproj.imatrix.gguf",
            ["--output-tensor-type", "bf16"],
        ),
        "diag_embd_only_bf16": (
            work_dir / "gguf" / "1t_muon_ssnorm_embproj" / "1t_muon_ssnorm_embproj_bf16.gguf",
            work_dir / "gguf" / "1t_muon_ssnorm_embproj" / "1t_muon_ssnorm_embproj.imatrix.gguf",
            ["--token-embedding-type", "bf16"],
        ),
        "diag_unfolded_plus_embd_bf16": (
            unfolded_bf16,
            unfolded_imat,
            ["--token-embedding-type", "bf16"],
        ),
    }
    diag_evals: dict[str, dict[str, dict[str, Any]]] = {}
    for dname, (src_bf16, src_imat, dflags) in diag_arms.items():
        diag_evals[dname] = {"plain": {}, "imat": {}}
        for mode in ("plain", "imat"):
            out_gguf = ctrl_gguf_root / "diag_q4km" / f"{dname}_{mode}_q4km.gguf"
            quantize_gguf(
                bf16_gguf=src_bf16,
                out_gguf=out_gguf,
                qtype="Q4_K_M",
                imat_gguf=src_imat if mode == "imat" else None,
                extra_flags=dflags,
                log_path=log_dir / f"quant_{dname}_{mode}_q4km.log",
                label=f"{dname}/{mode}/q4km",
            )
            diag_evals[dname][mode] = {}
            for c in CORPORA:
                kld_ref = work_dir / "kld" / "1t_muon_ssnorm_embproj" / f"1t_muon_ssnorm_embproj_{c}_bf16.kld"
                rec = eval_gguf_against_kld(
                    gguf_path=out_gguf,
                    kld_path=kld_ref,
                    corpus_key=c,
                    state_path=state_dir / f"eval_{dname}_{mode}_q4km_{c}.json",
                    log_path=log_dir / f"eval_{dname}_{mode}_q4km_{c}.log",
                    gpu_index=args.gpu_index,
                    label=f"{dname}/{mode}/q4km",
                )
                diag_evals[dname][mode][c] = rec

    # ------------------------------------------------------------------
    # Paired chunk-bootstrap analysis across every arm & blinding ratios
    # ------------------------------------------------------------------
    def _summarize_arm(
        adam_ev: dict[str, Any], muon_ev: dict[str, Any]
    ) -> dict[str, Any]:
        out: dict[str, Any] = {"imatrix_vs_plain": {}, "muon_vs_adam": {}, "imatrix_blinding_ratio": {}}
        for _, qtag in QUANTS:
            out["imatrix_vs_plain"][qtag] = {}
            out["muon_vs_adam"][qtag] = {}
            out["imatrix_blinding_ratio"][qtag] = {}
            for c in CORPORA:
                adam_im = paired_chunk_bootstrap(adam_ev["plain"][qtag][c], adam_ev["imat"][qtag][c])
                muon_im = paired_chunk_bootstrap(muon_ev["plain"][qtag][c], muon_ev["imat"][qtag][c])
                out["imatrix_vs_plain"][qtag][c] = {"1t_adam": adam_im, "1t_muon": muon_im}
                out["muon_vs_adam"][qtag][c] = {
                    "plain": paired_chunk_bootstrap(adam_ev["plain"][qtag][c], muon_ev["plain"][qtag][c]),
                    "imat": paired_chunk_bootstrap(adam_ev["imat"][qtag][c], muon_ev["imat"][qtag][c]),
                }
                # Blinding ratio = (-adam_imat_pct) / (-muon_imat_pct) when both negative
                a_gain = -adam_im["delta_mean_kld_pct"]
                m_gain = -muon_im["delta_mean_kld_pct"]
                ratio = round(a_gain / m_gain, 3) if m_gain > 0.01 else None
                out["imatrix_blinding_ratio"][qtag][c] = {
                    "adam_gain_pct": round(a_gain, 3),
                    "muon_gain_pct": round(m_gain, 3),
                    "blinding_ratio_adam_over_muon": ratio,
                }
        return out

    def _strip_tree(ev_tree: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for mode, qdict in ev_tree.items():
            out[mode] = {}
            for qtag, cdict in qdict.items():
                out[mode][qtag] = {c: strip_chunks(rec) for c, rec in cdict.items()}
        return out

    # Control C vs default 1t_muon AND vs default 1t_adam
    ctrl_c_vs_default_muon: dict[str, Any] = {}
    for _, qtag in QUANTS:
        ctrl_c_vs_default_muon[qtag] = {}
        for mode in ("plain", "imat"):
            ctrl_c_vs_default_muon[qtag][mode] = {
                c: paired_chunk_bootstrap(
                    orig_evals["1t_muon_ssnorm_embproj"][mode][qtag][c],
                    ctrl_c_evals[mode][qtag][c],
                )
                for c in CORPORA
            }

    payload = {
        "meta": {
            "gpu": gpu_info,
            "llama_image": LLAMA_IMAGE,
            "chunks": CHUNKS,
            "ctx": CTX,
            "scored_tokens_per_corpus": CHUNKS * (CTX // 2 - 1),
            "unfold_scale": UNFOLD_SCALE,
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "default_baseline": {
            "evals": {
                "1t_adam": _strip_tree(orig_evals["1t_adam"]),
                "1t_muon_ssnorm_embproj": _strip_tree(orig_evals["1t_muon_ssnorm_embproj"]),
            },
            "comparisons": _summarize_arm(orig_evals["1t_adam"], orig_evals["1t_muon_ssnorm_embproj"]),
        },
        "ctrl_a_q8_0_tables": {
            "evals": {
                "1t_adam": _strip_tree(ctrl_evals["ctrl_a_q8_0_tables"]["1t_adam"]),
                "1t_muon_ssnorm_embproj": _strip_tree(ctrl_evals["ctrl_a_q8_0_tables"]["1t_muon_ssnorm_embproj"]),
            },
            "comparisons": _summarize_arm(
                ctrl_evals["ctrl_a_q8_0_tables"]["1t_adam"],
                ctrl_evals["ctrl_a_q8_0_tables"]["1t_muon_ssnorm_embproj"],
            ),
        },
        "ctrl_b_bf16_tables": {
            "evals": {
                "1t_adam": _strip_tree(ctrl_evals["ctrl_b_bf16_tables"]["1t_adam"]),
                "1t_muon_ssnorm_embproj": _strip_tree(ctrl_evals["ctrl_b_bf16_tables"]["1t_muon_ssnorm_embproj"]),
            },
            "comparisons": _summarize_arm(
                ctrl_evals["ctrl_b_bf16_tables"]["1t_adam"],
                ctrl_evals["ctrl_b_bf16_tables"]["1t_muon_ssnorm_embproj"],
            ),
        },
        "ctrl_c_unfolded_output_norm": {
            "tensor_stats": unfold_tensor_stats,
            "bf16_equivalence": unfold_bf16_equiv,
            "imatrix_scale_compare": imat_scale_compare,
            "evals": _strip_tree(ctrl_c_evals),
            "comparisons_vs_default_1t_adam": _summarize_arm(orig_evals["1t_adam"], ctrl_c_evals),
            "comparisons_vs_default_1t_muon": ctrl_c_vs_default_muon,
        },
        "diag_q4km_single_table": {
            dname: {
                "evals": {
                    mode: {c: strip_chunks(rec) for c, rec in cdict.items()}
                    for mode, cdict in dtree.items()
                },
                "vs_default_1t_muon": {
                    mode: {
                        c: paired_chunk_bootstrap(
                            orig_evals["1t_muon_ssnorm_embproj"][mode]["q4km"][c],
                            dtree[mode][c],
                        )
                        for c in CORPORA
                    }
                    for mode in ("plain", "imat")
                },
                "vs_default_1t_adam": {
                    mode: {
                        c: paired_chunk_bootstrap(
                            orig_evals["1t_adam"][mode]["q4km"][c],
                            dtree[mode][c],
                        )
                        for c in CORPORA
                    }
                    for mode in ("plain", "imat")
                },
                "imatrix_vs_plain": {
                    c: paired_chunk_bootstrap(dtree["plain"][c], dtree["imat"][c])
                    for c in CORPORA
                },
            }
            for dname, dtree in diag_evals.items()
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(args.output_json)
    _log(f"[ALL DONE] Saved {args.output_json} in {payload['meta']['elapsed_sec']}s")

    # Print crisp executive summary table to stdout
    print("\n=== TASK #1 SUMMARY (Q4_K_M +IMAT, Wiki / Code) ===", flush=True)
    for label, comp, m_ev, a_ev in [
        ("Default tables", payload["default_baseline"]["comparisons"], payload["default_baseline"]["evals"]["1t_muon_ssnorm_embproj"], payload["default_baseline"]["evals"]["1t_adam"]),
        ("Control A (q8_0)", payload["ctrl_a_q8_0_tables"]["comparisons"], payload["ctrl_a_q8_0_tables"]["evals"]["1t_muon_ssnorm_embproj"], payload["ctrl_a_q8_0_tables"]["evals"]["1t_adam"]),
        ("Control B (bf16)", payload["ctrl_b_bf16_tables"]["comparisons"], payload["ctrl_b_bf16_tables"]["evals"]["1t_muon_ssnorm_embproj"], payload["ctrl_b_bf16_tables"]["evals"]["1t_adam"]),
        ("Control C (unfold)", payload["ctrl_c_unfolded_output_norm"]["comparisons_vs_default_1t_adam"], payload["ctrl_c_unfolded_output_norm"]["evals"], payload["default_baseline"]["evals"]["1t_adam"]),
    ]:
        for qtag in ("q2k", "iq3s", "q4km"):
            kw = m_ev["imat"][qtag]["wiki"]["mean_kld"]
            aw = a_ev["imat"][qtag]["wiki"]["mean_kld"]
            dw = comp["muon_vs_adam"][qtag]["wiki"]["imat"]["delta_mean_kld_pct"]
            zw = comp["muon_vs_adam"][qtag]["wiki"]["imat"]["z_paired_chunks"]
            bw = comp["imatrix_blinding_ratio"][qtag]["wiki"]
            print(
                f"{label:20s} | {qtag:4s} | Wiki Adam={aw:.5f} Muon={kw:.5f} ({dw:+7.2f}%, z={zw:+.1f}) | "
                f"imat gain: Adam -{bw['adam_gain_pct']:.1f}% vs Muon -{bw['muon_gain_pct']:.1f}% (ratio={bw['blinding_ratio_adam_over_muon']})"
            )


if __name__ == "__main__":
    main()
