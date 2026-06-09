
"""
Time-step sensitivity check for the three-species schooling model.

Run after the main simulation has produced outputs/parameters.json.
This script compares dt=0.04 and dt=0.02 for L=0 and L=4, using the tuned parameters.

Recommended PowerShell command:
    python .\3_timestep_sensitivity.py --workers 18 --n-trials 1000 > timestep_sensitivity.log 2>&1

Outputs:
    outputs/timestep_sensitivity/timestep_sensitivity_raw.csv
    outputs/timestep_sensitivity/timestep_sensitivity_summary.csv
"""
from __future__ import annotations

from pathlib import Path
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import math
import pandas as pd

_SIM = None

def default_worker_count(fraction=0.90):
    n = os.cpu_count() or 1
    return max(1, min(n, int(math.floor(fraction * n))))

def load_main_module(module_path: Path):
    if not module_path.exists():
        raise FileNotFoundError(f"Could not find main simulation script: {module_path}")
    spec = importlib.util.spec_from_file_location("three_species_main", str(module_path))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module

def _init_worker(module_path_str: str):
    global _SIM
    _SIM = load_main_module(Path(module_path_str))

def _job(job):
    global _SIM
    params, dt_value, L, eta, seed, rep = job
    row, _, _ = _SIM.simulate_trial(params, L=L, eta=eta, seed=seed, save_trajectory=False)
    row["dt"] = dt_value
    row["rep"] = rep
    row["scenario"] = f"L={L}"
    return row

def summarize(raw: pd.DataFrame):
    metrics = [
        "final_prey_survival",
        "meso_hunting_efficiency",
        "avg_meso_polarization",
        "avg_meso_components",
        "avg_meso_nn_distance",
        "final_meso_survival",
        "prey_captured",
        "meso_captured_by_top",
    ]
    rows = []
    for (dt, L), g in raw.groupby(["dt", "L_top"]):
        row = {"dt": dt, "L_top": L, "n_trials": len(g)}
        for m in metrics:
            vals = g[m].dropna()
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            se = sd / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
            row[m + "_mean"] = mean
            row[m + "_std"] = sd
            row[m + "_se"] = se
            row[m + "_ci95_lo"] = mean - 1.96 * se
            row[m + "_ci95_hi"] = mean + 1.96 * se
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["L_top", "dt"])

def main():
    parser = argparse.ArgumentParser(description="Time-step sensitivity check for L=0 and L=4.")
    parser.add_argument("--module", default="1_three_species_simulation_with_tuning.py")
    parser.add_argument("--params", default="outputs/parameters.json")
    parser.add_argument("--output-dir", default="outputs/timestep_sensitivity")
    parser.add_argument("--n-trials", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--chunksize", type=int, default=16)
    parser.add_argument("--dt-values", default="0.04,0.02")
    parser.add_argument("--L-values", default="0,4")
    parser.add_argument("--base-seed-offset", type=int, default=12000000)
    args = parser.parse_args()

    module_path = Path(args.module).resolve()
    params_path = Path(args.params)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with params_path.open("r", encoding="utf-8") as f:
        base_params = json.load(f)

    dt_values = [float(x.strip()) for x in args.dt_values.split(",") if x.strip()]
    L_values = [int(x.strip()) for x in args.L_values.split(",") if x.strip()]
    workers = int(args.workers if args.workers is not None else default_worker_count(0.90))

    jobs = []
    for dt_idx, dt in enumerate(dt_values):
        for L_idx, L in enumerate(L_values):
            p = copy.deepcopy(base_params)
            p["dt"] = dt
            p["T"] = base_params["T"]
            eta = float(p["k_meso_avoid_top"])
            seed0 = int(base_params.get("base_seed", 0)) + args.base_seed_offset + dt_idx * 100000 + L_idx * 10000
            for rep in range(args.n_trials):
                jobs.append((copy.deepcopy(p), dt, L, eta, seed0 + rep, rep))

    config = {
        "module": str(module_path),
        "params": str(params_path),
        "output_dir": str(output_dir),
        "n_trials": args.n_trials,
        "workers": workers,
        "chunksize": args.chunksize,
        "dt_values": dt_values,
        "L_values": L_values,
        "base_seed_offset": args.base_seed_offset,
    }
    (output_dir / "timestep_sensitivity_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Starting time-step sensitivity check")
    print(json.dumps(config, indent=2), flush=True)
    print(f"Total jobs={len(jobs)}", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(module_path),)) as ex:
        for k, row in enumerate(ex.map(_job, jobs, chunksize=args.chunksize), start=1):
            rows.append(row)
            if k % 500 == 0 or k == len(jobs):
                print(f"  completed {k}/{len(jobs)} jobs", flush=True)
                pd.DataFrame(rows).to_csv(output_dir / "timestep_sensitivity_raw_partial.csv", index=False)

    raw = pd.DataFrame(rows)
    raw.to_csv(output_dir / "timestep_sensitivity_raw.csv", index=False)
    summary = summarize(raw)
    summary.to_csv(output_dir / "timestep_sensitivity_summary.csv", index=False)

    # Also write compact LaTeX rows for the manuscript table.
    latex_lines = []
    for _, r in summary.iterrows():
        latex_lines.append(
            f"$L={int(r['L_top'])}$ & ${r['dt']:.2f}$ & "
            f"{r['final_prey_survival_mean']:.3f} & "
            f"{r['meso_hunting_efficiency_mean']:.3f} & "
            f"{r['avg_meso_components_mean']:.2f} " + r"\\" + "\n"
        )
    (output_dir / "timestep_sensitivity_table_rows.tex").write_text("".join(latex_lines), encoding="utf-8")
    print(f"Done. Results written to {output_dir}", flush=True)

if __name__ == "__main__":
    main()
