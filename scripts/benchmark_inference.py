"""Benchmark MVGGT inference latency/VRAM and optionally verify equivalence against baseline."""

import argparse
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime

import hydra
import torch
from safetensors.torch import load_file


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def build_model(overrides, ckpt_path, device):
    config_dir = os.path.abspath("configs")
    base_overrides = [
        "train=train_mvggt_refer_lowres",
        "model.pretrained_model_name_or_path=null",
    ] + overrides
    with hydra.initialize_config_dir(version_base="1.2", config_dir=config_dir):
        cfg = hydra.compose(config_name="default", overrides=base_overrides)

    model = hydra.utils.instantiate(cfg.model)
    if ckpt_path and ckpt_path.lower() != "none":
        state = (
            load_file(ckpt_path)
            if ckpt_path.endswith(".safetensors")
            else torch.load(ckpt_path, map_location="cpu", weights_only=False)
        )
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(
                f"[warn] ckpt load: missing={len(missing)}, unexpected={len(unexpected)}"
            )
    return model.to(device).eval()


def to_cpu_outputs(out):
    cpu_out = {}
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            cpu_out[k] = v.detach().float().cpu()
        elif isinstance(v, list) and v and isinstance(v[0], torch.Tensor):
            cpu_out[k] = torch.stack([t.detach().float().cpu() for t in v], dim=0)
    return cpu_out


def benchmark_views(
    model,
    num_views,
    height,
    width,
    use_bf16,
    warmup,
    iters,
    device,
    seed,
    capture_output=False,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    imgs = torch.rand((1, num_views, 3, height, width), generator=gen, device=device)
    input_ids = torch.randint(1, 1000, (1, 64), generator=gen, device=device)
    attention_mask = torch.ones((1, 64), dtype=torch.long, device=device)

    captured = None
    with torch.no_grad():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                model(imgs, input_ids=input_ids, attention_mask=attention_mask)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        times_ms = []
        for it in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                res = model(imgs, input_ids=input_ids, attention_mask=attention_mask)
            end.record()
            torch.cuda.synchronize()
            times_ms.append(start.elapsed_time(end))
            if capture_output and it == iters - 1:
                captured = to_cpu_outputs(res)
            del res

    times_sorted = sorted(times_ms)
    p95_idx = min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))
    mean_ms = statistics.mean(times_ms)
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

    metrics = {
        "views": num_views,
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(statistics.median(times_ms), 3),
        "p95_ms": round(times_sorted[p95_idx], 3),
        "min_ms": round(times_sorted[0], 3),
        "frames_per_sec": round(num_views * 1000.0 / mean_ms, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
    return metrics, captured


def run_suite(overrides, args, device, capture_views=None):
    torch.manual_seed(args.seed)
    model = build_model(overrides, args.ckpt, device)
    use_bf16 = args.dtype == "bf16"

    results = []
    captured_out = None
    for v in args.views:
        metrics, out = benchmark_views(
            model,
            v,
            args.height,
            args.width,
            use_bf16,
            args.warmup,
            args.iters,
            device,
            args.seed,
            capture_output=(v == capture_views),
        )
        results.append(metrics)
        if out is not None:
            captured_out = out

    del model
    torch.cuda.empty_cache()
    return results, captured_out


def check_equivalence(out_base, out_opt, atol):
    print(f"\n{'Output Key':<30} {'MaxAbsDiff':>12} {'MeanAbsDiff':>12} {'Status':>8}")
    print("-" * 66)

    all_ok = True
    summary = {}
    for k in out_base:
        if k not in out_opt:
            if k == "layer_referring_mask_preds":
                print(f"{k:<30} {'-':>12} {'-':>12} {'SKIPPED':>8}")
                summary[k] = {"status": "SKIPPED"}
            else:
                all_ok = False
                print(f"{k:<30} {'-':>12} {'-':>12} {'MISSING':>8}")
                summary[k] = {"status": "MISSING"}
            continue
        diff = (out_base[k] - out_opt[k]).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        ok = max_diff <= atol
        all_ok = all_ok and ok
        status = "PASS" if ok else "FAIL"
        print(f"{k:<30} {max_diff:12.6e} {mean_diff:12.6e} {status:>8}")
        summary[k] = {
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff,
            "status": status,
        }

    mask_iou = None
    if "referring_mask_pred" in out_base and "referring_mask_pred" in out_opt:
        m1 = out_base["referring_mask_pred"] > 0.0
        m2 = out_opt["referring_mask_pred"] > 0.0
        union = (m1 | m2).sum().item()
        mask_iou = 1.0 if union == 0 else (m1 & m2).sum().item() / union
        print(f"Binary mask agreement IoU (logit > 0): {mask_iou:.6f}")

    return all_ok, {
        "passed": all_ok,
        "atol": atol,
        "binary_mask_iou": mask_iou,
        "outputs": summary,
    }


def print_single_table(results):
    print(
        f"{'Views':>6} {'Mean(ms)':>10} {'Med(ms)':>10} {'P95(ms)':>10} {'Min(ms)':>10} {'FPS':>8} {'PeakVRAM(MB)':>14}"
    )
    print("-" * 74)
    for r in results:
        print(
            f"{r['views']:6d} {r['mean_ms']:10.2f} {r['median_ms']:10.2f} "
            f"{r['p95_ms']:10.2f} {r['min_ms']:10.2f} {r['frames_per_sec']:8.2f} {r['peak_vram_mb']:14.1f}"
        )


def print_compare_table(base_results, opt_results):
    print(
        f"\n{'Views':>6} {'Base(ms)':>10} {'Opt(ms)':>10} {'Delta(ms)':>10} {'Speedup':>9} {'BaseVRAM':>10} {'OptVRAM':>10} {'DeltaMB':>9}"
    )
    print("-" * 82)
    for b, o in zip(base_results, opt_results):
        delta_ms = o["mean_ms"] - b["mean_ms"]
        speedup = b["mean_ms"] / o["mean_ms"]
        delta_mb = o["peak_vram_mb"] - b["peak_vram_mb"]
        print(
            f"{o['views']:6d} {b['mean_ms']:10.2f} {o['mean_ms']:10.2f} {delta_ms:+10.2f} "
            f"{speedup:8.3f}x {b['peak_vram_mb']:10.1f} {o['peak_vram_mb']:10.1f} {delta_mb:+9.1f}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark MVGGT inference and optionally verify against baseline."
    )
    parser.add_argument("--name", default="run", help="Experiment label saved in JSON.")
    parser.add_argument(
        "--ckpt",
        default="ckpts/best/model.safetensors",
        help="Checkpoint path, or 'none'.",
    )
    parser.add_argument(
        "--opt",
        action="append",
        default=[],
        help="Hydra override(s), e.g. --opt model.eval_last_mask_only=true",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Also run baseline to verify equivalence and print speedup.",
    )
    parser.add_argument(
        "--verify-views",
        type=int,
        default=None,
        help="View count used for equivalence check (default: 8 if in --views else first).",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-4,
        help="Absolute tolerance for equivalence check.",
    )
    parser.add_argument("--views", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--height", type=int, default=336)
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save-json", default=None, help="Optional path to save JSON results."
    )
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU is required for benchmark_inference.py"
    if args.verify and not args.opt:
        parser.error(
            "--verify requires at least one --opt override to compare against baseline."
        )

    device = torch.device("cuda")
    print(
        f"Benchmark: {args.name} | overrides={args.opt} | res={args.height}x{args.width} | dtype={args.dtype}"
    )
    print(f"GPU: {torch.cuda.get_device_name(device)} | PyTorch: {torch.__version__}")

    all_ok = True
    base_results = None
    equiv_summary = None

    if args.verify:
        verify_v = args.verify_views or (8 if 8 in args.views else args.views[0])
        if verify_v not in args.views:
            parser.error(
                f"--verify-views ({verify_v}) must be in --views ({args.views})."
            )
        base_results, out_base = run_suite([], args, device, capture_views=verify_v)
        opt_results, out_opt = run_suite(args.opt, args, device, capture_views=verify_v)
        all_ok, equiv_summary = check_equivalence(out_base, out_opt, args.atol)
        print_compare_table(base_results, opt_results)
    else:
        opt_results, _ = run_suite(args.opt, args, device)
        print_single_table(opt_results)

    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        payload = {
            "name": args.name,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "git_commit": get_git_commit(),
            "gpu": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "overrides": args.opt,
            "height": args.height,
            "width": args.width,
            "dtype": args.dtype,
            "warmup": args.warmup,
            "iters": args.iters,
            "results": opt_results,
        }
        if base_results is not None:
            payload["baseline_results"] = base_results
        if equiv_summary is not None:
            payload["equivalence"] = equiv_summary
        with open(args.save_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved JSON to {args.save_json}")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
