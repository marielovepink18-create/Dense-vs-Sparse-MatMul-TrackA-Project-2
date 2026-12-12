#!/usr/bin/env python3
"""Run the Project A2 experiment matrix with build/spmm_bench(.exe) and store raw CSV in data/raw/.

Usage (PowerShell, from the repo folder):
    python scripts\\run_experiments.py --profile quick
    python scripts\\run_experiments.py --profile quick --stages density,structure
    python scripts\\run_experiments.py --dry-run          # print the commands, run nothing

Each stage writes data/raw/<stage>.csv (overwritten when the stage is re-run).
Every command that was executed is appended to data/raw/commands.log.
"""
import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")

STAGES = ["env", "selftest", "baseline", "simd_threads", "density", "rect", "structure",
          "workingset", "tiling", "layout", "smt", "autovec"]

PROFILES = {
    # quick: ~15-25 min on a 2-core laptop. standard: ~45-60 min.
    "quick": dict(reps=3, min_time=0.05, density_sizes=[512, 1024], big=1024, peak_s=1.0,
                  densities=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5],
                  ws_dense=[64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536],
                  ws_n=[16, 32, 64, 128, 256, 512, 1024]),
    "standard": dict(reps=5, min_time=0.2, density_sizes=[512, 1024, 2048], big=2048, peak_s=2.0,
                     densities=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5],
                     ws_dense=[64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048],
                     ws_n=[8, 16, 32, 64, 128, 256, 512, 1024, 2048]),
}


def default_exe():
    name = "spmm_bench.exe" if os.name == "nt" else "spmm_bench"
    return os.path.join(ROOT, "build", name)


def machine_info(exe):
    out = subprocess.run([exe, "--info"], capture_output=True, text=True, check=True).stdout
    info = {}
    for line in out.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    return info, out


class Runner:
    def __init__(self, exe, dry, log_path):
        self.exe, self.dry, self.log_path = exe, dry, log_path
        self.n_cmds = 0

    def run(self, args, out_rows, header_state):
        cmd = [self.exe] + [str(a) for a in args]
        self.n_cmds += 1
        printable = " ".join(cmd)
        print(f"  [{self.n_cmds}] {printable}", flush=True)
        if self.dry:
            return
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(printable + "\n")
        t0 = time.time()
        p = subprocess.run(cmd + (["--header"] if not header_state["done"] else []),
                           capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stdout)
            print(p.stderr, file=sys.stderr)
            raise SystemExit(f"command failed with exit code {p.returncode}")
        if p.stderr.strip():
            print("    stderr:", p.stderr.strip())
        lines = [l for l in p.stdout.splitlines() if l.strip()]
        if not header_state["done"] and lines:
            header_state["done"] = True
        out_rows.extend(lines)
        print(f"      {len(lines)} rows, {time.time() - t0:.1f} s", flush=True)


def stage_commands(stage, P, prof, pin):
    """Yield argument lists for one stage. P = physical cores, L = logical CPUs."""
    reps = ["--reps", prof["reps"], "--min-time", prof["min_time"], "--pin", pin]
    thr_all = sorted({t for t in (1, 2, 4, 8, 16, 32) if t <= P} | {P})  # 1,2,4,... up to physical cores
    T = str(P)
    big = prof["big"]

    if stage == "baseline":
        # correctness + scalar/SIMD single-thread baselines (all kernels incl. naive)
        for d in (0.01, 0.1):
            yield ["--tag", "baseline", "--size", 512, "--density", d, "--threads", 1,
                   "--kernels", "dense_naive,dense_scalar,dense_simd_ikj,dense_simd,csr_scalar,csr_simd",
                   "--tile", "0,64", "--dtile", 128] + reps
    elif stage == "simd_threads":
        thr = ",".join(str(t) for t in thr_all)
        for d in (0.01, 0.1):
            yield ["--tag", "simd_threads", "--size", 1024, "--density", d, "--threads", thr,
                   "--kernels", "dense_scalar,dense_simd,csr_scalar,csr_simd", "--tile", 0, "--dtile", 128] + reps
    elif stage == "density":
        for n in prof["density_sizes"]:
            for i, d in enumerate(prof["densities"]):
                kern = "csr_scalar,csr_simd"
                if i == 0:  # dense time does not depend on the values; measure once per size
                    kern = ("dense_scalar," if n <= 1024 else "") + "dense_simd," + kern
                yield ["--tag", "density", "--size", n, "--density", d, "--threads", f"1,{T}" if P > 1 else "1",
                       "--kernels", kern, "--tile", "0,64", "--dtile", 128] + reps
    elif stage == "rect":
        # rectangular: tall-skinny B (GNN-like, N=64) and a wide-K case
        for (m, k, n) in ((2048, 2048, 64), (256, 4096, 1024)):
            for i, d in enumerate([0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5]):
                kern = "csr_simd" if i else "dense_simd,csr_simd"
                yield ["--tag", "rect", "--m", m, "--k", k, "--n", n, "--density", d, "--threads", T,
                       "--kernels", kern, "--tile", "0,64", "--dtile", 128] + reps
    elif stage == "structure":
        for st in ("uniform", "banded", "powerlaw"):
            for part in ("nnz", "rows"):
                yield ["--tag", "structure", "--size", big, "--density", 0.01, "--structure", st, "--part", part,
                       "--threads", f"1,{T}" if P > 1 else "1", "--kernels", "csr_simd", "--tile", 0] + reps
    elif stage == "workingset":
        for n in prof["ws_dense"]:
            yield ["--tag", "ws_dense", "--size", n, "--density", 0.01, "--threads", f"1,{T}" if P > 1 else "1",
                   "--kernels", "dense_simd", "--dtile", 128] + reps
        for n in prof["ws_n"]:  # sparse: B = K x N grows from 256 KB to >L3
            yield ["--tag", "ws_sparse", "--m", 4096, "--k", 4096, "--n", n, "--density", 0.005,
                   "--threads", f"1,{T}" if P > 1 else "1", "--kernels", "csr_simd", "--tile", 0] + reps
    elif stage == "tiling":
        yield ["--tag", "tiling_dense", "--size", 1024, "--density", 0.01, "--threads", f"1,{T}" if P > 1 else "1",
               "--kernels", "dense_simd", "--dtile", "0,32,64,128,256,512"] + reps
        for d in (0.01, 0.1):
            yield ["--tag", "tiling_csr", "--size", 1024, "--density", d, "--threads", "1",
                   "--kernels", "csr_simd", "--tile", "0,8,16,32,64"] + reps
        yield ["--tag", "tiling_csr", "--m", 2048, "--k", 2048, "--n", 64, "--density", 0.01, "--threads", "1",
               "--kernels", "csr_simd", "--tile", "0,8,16,32,64"] + reps
    elif stage == "layout":
        for bl in ("row", "col"):
            yield ["--tag", "layout", "--size", 512, "--density", 0.01, "--threads", 1, "--blayout", bl,
                   "--kernels", "dense_naive"] + reps
            yield ["--tag", "layout", "--size", 1024, "--density", 0.01, "--threads", 1, "--blayout", bl,
                   "--kernels", "csr_scalar"] + reps
    elif stage == "smt":
        # 2 threads on 2 physical cores (spread) vs 2 threads on one core's SMT siblings (compact) vs all logical
        for kern, d in (("dense_simd", 0.01), ("csr_simd", 0.01), ("csr_simd", 0.1)):
            base = ["--tag", "smt", "--size", 1024, "--density", d, "--kernels", kern, "--tile", 0, "--dtile", 128,
                    "--reps", prof["reps"], "--min-time", prof["min_time"]]
            yield base + ["--threads", "1,2", "--pin", "spread"]
            yield base + ["--threads", "2", "--pin", "compact"]
            yield base + ["--threads", "LOGICAL", "--pin", "spread"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=default_exe())
    ap.add_argument("--profile", choices=PROFILES, default="quick")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--pin", default="spread", choices=["spread", "compact", "none"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(a.exe):
        raise SystemExit(f"benchmark binary not found: {a.exe}\nBuild it first: powershell -ExecutionPolicy Bypass -File scripts\\build.ps1")
    os.makedirs(RAW, exist_ok=True)
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    for s in stages:
        if s not in STAGES:
            raise SystemExit(f"unknown stage {s}; choose from {STAGES}")
    prof = PROFILES[a.profile]
    info, info_txt = machine_info(a.exe)
    P = int(info.get("physical_cores", "1"))
    L = int(info.get("logical_cpus", str(P)))
    print(f"profile={a.profile} physical_cores={P} logical_cpus={L} exe={a.exe}")
    runner = Runner(a.exe, a.dry_run, os.path.join(RAW, "commands.log"))

    cfg_path = os.path.join(RAW, "run_config.json")
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    cfg.setdefault("stages", {})
    cfg.update({"profile": a.profile, "exe": os.path.basename(a.exe), "physical_cores": P, "logical_cpus": L,
                "python": sys.version.split()[0], "platform": platform.platform(), "info": info})

    t_start = time.time()
    for stage in stages:
        print(f"\n=== stage {stage} ===", flush=True)
        t0 = time.time()
        if stage == "env":
            if not a.dry_run:
                with open(os.path.join(RAW, "bench_info.txt"), "w", encoding="utf-8") as f:
                    f.write(info_txt)
            rows, hs = [], {"done": False}
            thr = ",".join(str(t) for t in sorted(set([1, P, L])))
            runner.run(["--peak", "--tag", "peak", "--threads", thr, "--peak-seconds", prof["peak_s"], "--pin", a.pin], rows, hs)
            runner.run(["--stream", "--tag", "stream", "--threads", thr, "--reps", 5, "--stream-mb", 64, "--pin", a.pin], rows, hs)
            if not a.dry_run:
                with open(os.path.join(RAW, "env.csv"), "w", encoding="utf-8") as f:
                    f.write("\n".join(rows) + "\n")
        elif stage == "selftest":
            cmd = [a.exe, "--test"]
            print("  " + " ".join(cmd))
            if not a.dry_run:
                p = subprocess.run(cmd, capture_output=True, text=True)
                with open(os.path.join(RAW, "selftest.txt"), "w", encoding="utf-8") as f:
                    f.write(p.stdout + p.stderr)
                last = (p.stdout.strip().splitlines() or ["(no output)"])[-1]
                print("  " + last)
                if p.returncode != 0:
                    raise SystemExit("self-test FAILED - see data/raw/selftest.txt. Do not trust the benchmark results.")
        elif stage == "autovec":
            # Pitfall: the same 'scalar' source compiled with -O3 (auto-vectorization on).
            av = os.path.join(os.path.dirname(a.exe), os.path.basename(a.exe).replace("spmm_bench", "spmm_bench_autovec"))
            if not os.path.exists(av):
                print(f"  skipped: {av} not built (build.ps1 builds it)")
                continue
            rows, hs = [], {"done": False}
            r2 = Runner(av, a.dry_run, runner.log_path)
            r2.n_cmds = runner.n_cmds
            args = ["--size", 1024, "--density", 0.1, "--threads", 1, "--kernels", "dense_scalar,csr_scalar,dense_simd",
                    "--reps", prof["reps"], "--min-time", prof["min_time"], "--pin", a.pin]
            r2.run(["--tag", "autovec_O3"] + args, rows, hs)
            runner.n_cmds = r2.n_cmds
            runner.run(["--tag", "autovec_off"] + args, rows, hs)
            if not a.dry_run:
                with open(os.path.join(RAW, "autovec.csv"), "w", encoding="utf-8") as f:
                    f.write("\n".join(rows) + "\n")
        else:
            rows, hs = [], {"done": False}
            for args in stage_commands(stage, P, prof, a.pin):
                args = [str(L) if x == "LOGICAL" else x for x in args]
                if stage == "smt" and L == P and "compact" in args:
                    print("  skipped compact pinning: no SMT on this CPU")
                    continue
                runner.run(args, rows, hs)
            if not a.dry_run:
                with open(os.path.join(RAW, f"{stage}.csv"), "w", encoding="utf-8") as f:
                    f.write("\n".join(rows) + "\n")
        cfg["stages"][stage] = {"finished": dt.datetime.now().isoformat(timespec="seconds"),
                                "seconds": round(time.time() - t0, 1)}
        if not a.dry_run:
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
        print(f"  stage {stage} took {time.time() - t0:.0f} s", flush=True)
    print(f"\nall done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
