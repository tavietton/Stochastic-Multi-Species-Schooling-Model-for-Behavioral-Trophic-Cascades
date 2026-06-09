
"""
Parallel targeted local parameter-sensitivity analysis for the model-faithful
three-species stochastic schooling food-chain simulation.

Run after:
    python 1_three_species_simulation_with_tuning.py

Default use on a 20-logical-CPU workstation:
    python 2_targeted_parameter_sensitivity.py --n-trials 1000 --multipliers 0.8,0.9,1.0,1.1,1.2

The script uses about 90 percent of logical CPUs by default. Override with:
    python 2_targeted_parameter_sensitivity.py --workers 18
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
from typing import Dict, List

import pandas as pd
import matplotlib.pyplot as plt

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


def parse_csv_list(value: str, cast=str):
    if value is None or value.strip() == "":
        return []
    return [cast(x.strip()) for x in value.split(",") if x.strip() != ""]


def summarize_rows(rows: List[Dict]) -> Dict[str, float]:
    df = pd.DataFrame(rows)
    keys = [
        "final_prey_survival",
        "meso_hunting_efficiency",
        "avg_meso_polarization",
        "avg_meso_components",
        "avg_meso_nn_distance",
        "avg_meso_prey_centroid_distance",
        "final_meso_survival",
        "prey_captured",
        "meso_captured_by_top",
        "top_capture_efficiency",
    ]
    out = {}
    for k in keys:
        out[k + "_mean"] = float(df[k].mean())
        out[k + "_std"] = float(df[k].std(ddof=1)) if len(df) > 1 else 0.0
        out[k + "_se"] = float(df[k].std(ddof=1) / math.sqrt(len(df))) if len(df) > 1 else 0.0
    out["n_trials"] = int(len(df))
    return out


def diagnostic_from_summaries(base: Dict, effect: Dict) -> Dict[str, float | bool]:
    prey_release = effect["final_prey_survival_mean"] - base["final_prey_survival_mean"]
    hunting_reduction = base["meso_hunting_efficiency_mean"] - effect["meso_hunting_efficiency_mean"]
    hunting_reduction_fraction = hunting_reduction / max(base["meso_hunting_efficiency_mean"], 1e-12)
    polarization_drop = base["avg_meso_polarization_mean"] - effect["avg_meso_polarization_mean"]
    component_increase = effect["avg_meso_components_mean"] - base["avg_meso_components_mean"]
    nn_increase = effect["avg_meso_nn_distance_mean"] - base["avg_meso_nn_distance_mean"]
    return {
        "prey_release": float(prey_release),
        "hunting_reduction": float(hunting_reduction),
        "hunting_reduction_fraction": float(hunting_reduction_fraction),
        "polarization_drop": float(polarization_drop),
        "component_increase": float(component_increase),
        "nn_increase": float(nn_increase),
        "flag_prey_release_positive": bool(prey_release > 0),
        "flag_hunting_reduced": bool(hunting_reduction > 0),
        "flag_polarization_reduced": bool(polarization_drop > 0),
        "flag_components_increased": bool(component_increase > 0),
        "flag_all_four_patterns": bool(prey_release > 0 and hunting_reduction > 0 and polarization_drop > 0 and component_increase > 0),
    }


def _sensitivity_job(job):
    global _SIM
    params, parameter, base_value, multiplier, perturbed_value, condition, L, eta, seed, rep = job
    row, _, _ = _SIM.simulate_trial(params, L=L, eta=eta, seed=seed, save_trajectory=False)
    row["parameter"] = parameter
    row["base_value"] = base_value
    row["multiplier"] = multiplier
    row["perturbed_value"] = perturbed_value
    row["condition"] = condition
    row["rep"] = rep
    return row


def make_sensitivity_figures(diag: pd.DataFrame, figdir: Path):
    figdir.mkdir(parents=True, exist_ok=True)
    metrics = [
        ("prey_release", "Prey release"),
        ("hunting_reduction_fraction", "Hunting reduction fraction"),
        ("polarization_drop", "Polarization drop"),
        ("component_increase", "Component increase"),
    ]
    for parameter, g in diag.groupby("parameter"):
        g = g.sort_values("multiplier")
        fig, axs = plt.subplots(2, 2, figsize=(10, 7))
        for ax, (metric, ylabel) in zip(axs.ravel(), metrics):
            ax.axhline(0, color="black", lw=1)
            ax.plot(g["multiplier"], g[metric], marker="o")
            ax.set_xlabel("Multiplier")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{parameter}: {ylabel}")
            ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(figdir / f"sensitivity_{parameter}.png", dpi=250)
        plt.close(fig)

    pivot = diag.pivot(index="parameter", columns="multiplier", values="flag_all_four_patterns")
    fig, ax = plt.subplots(figsize=(8, max(3, 0.45 * len(pivot))))
    mat = pivot.astype(float).values
    im = ax.imshow(mat, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(x) for x in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel("Multiplier")
    ax.set_title("All four qualitative patterns preserved")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, "yes" if mat[i, j] > 0.5 else "no", ha="center", va="center")
    fig.colorbar(im, ax=ax, ticks=[0, 1])
    fig.tight_layout()
    fig.savefig(figdir / "sensitivity_all_four_patterns.png", dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Parallel targeted local sensitivity analysis.")
    parser.add_argument("--module", default="1_three_species_simulation_with_tuning.py")
    parser.add_argument("--params", default="outputs/parameters.json")
    parser.add_argument("--output-dir", default="outputs/sensitivity")
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None, help="Default: about 90 percent of logical CPUs.")
    parser.add_argument("--chunksize", type=int, default=16)
    parser.add_argument(
        "--parameters",
        default="k_meso_hunt_prey,k_meso_avoid_top,capture_prey_by_meso,capture_meso_by_top,meso_initial_distance",
    )
    parser.add_argument("--multipliers", default="0.9,1.0,1.1")
    parser.add_argument("--base-seed-offset", type=int, default=9000000)
    args = parser.parse_args()

    module_path = Path(args.module).resolve()
    params_path = Path(args.params)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)

    with params_path.open("r", encoding="utf-8") as f:
        base_params = json.load(f)

    parameters = parse_csv_list(args.parameters, str)
    multipliers = parse_csv_list(args.multipliers, float)
    n_trials = int(args.n_trials if args.n_trials is not None else base_params.get("n_trials", 1000))
    workers = int(args.workers if args.workers is not None else default_worker_count(0.90))

    L_baseline = 0
    L_effect = int(base_params.get("N_top_default", 4))

    jobs = []
    for p_idx, pname in enumerate(parameters):
        if pname not in base_params:
            raise KeyError(f"Parameter {pname!r} not found in {params_path}")
        base_value = float(base_params[pname])
        for m_idx, mult in enumerate(multipliers):
            p = copy.deepcopy(base_params)
            p[pname] = base_value * mult
            eta = float(p["k_meso_avoid_top"])
            seed_block = int(base_params.get("base_seed", 0)) + args.base_seed_offset + p_idx * 100000 + m_idx * 10000
            for rep in range(n_trials):
                jobs.append((copy.deepcopy(p), pname, base_value, mult, p[pname], "baseline_L0", L_baseline, eta, seed_block + rep, rep))
                jobs.append((copy.deepcopy(p), pname, base_value, mult, p[pname], f"effect_L{L_effect}", L_effect, eta, seed_block + 5000 + rep, rep))

    config = {
        "module": str(module_path),
        "params": str(params_path),
        "output_dir": str(output_dir),
        "parameters": parameters,
        "multipliers": multipliers,
        "n_trials": n_trials,
        "workers": workers,
        "chunksize": args.chunksize,
        "L_baseline": L_baseline,
        "L_effect": L_effect,
        "base_seed_offset": args.base_seed_offset,
    }
    (output_dir / "sensitivity_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Starting parallel targeted sensitivity analysis")
    print(json.dumps(config, indent=2), flush=True)
    print(f"Total jobs={len(jobs)}", flush=True)

    raw_rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(module_path),)) as ex:
        for k, row in enumerate(ex.map(_sensitivity_job, jobs, chunksize=args.chunksize), start=1):
            raw_rows.append(row)
            if k % 500 == 0 or k == len(jobs):
                print(f"  completed {k}/{len(jobs)} sensitivity jobs", flush=True)
                pd.DataFrame(raw_rows).to_csv(output_dir / "sensitivity_raw_partial.csv", index=False)

    raw = pd.DataFrame(raw_rows)
    raw.to_csv(output_dir / "sensitivity_raw.csv", index=False)

    summary_rows = []
    diagnostic_rows = []
    for (pname, mult, condition), g in raw.groupby(["parameter", "multiplier", "condition"]):
        row = {"parameter": pname, "multiplier": mult, "condition": condition, "base_value": float(g["base_value"].iloc[0]), "perturbed_value": float(g["perturbed_value"].iloc[0])}
        row.update(summarize_rows(g.to_dict("records")))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "sensitivity_summary.csv", index=False)

    for (pname, mult), g in summary.groupby(["parameter", "multiplier"]):
        base = g[g["condition"] == "baseline_L0"].iloc[0].to_dict()
        effect = g[g["condition"].str.startswith("effect_L")].iloc[0].to_dict()
        diag = {"parameter": pname, "base_value": base["base_value"], "multiplier": mult, "perturbed_value": base["perturbed_value"]}
        diag.update(diagnostic_from_summaries(base, effect))
        diagnostic_rows.append(diag)
    diag = pd.DataFrame(diagnostic_rows)
    diag.to_csv(output_dir / "sensitivity_diagnostics.csv", index=False)
    flags = diag[["parameter", "base_value", "multiplier", "perturbed_value", "flag_prey_release_positive", "flag_hunting_reduced", "flag_polarization_reduced", "flag_components_increased", "flag_all_four_patterns"]]
    flags.to_csv(output_dir / "sensitivity_flags.csv", index=False)

    make_sensitivity_figures(diag, output_dir / "figures")

    lines = ["# Targeted Local Parameter-Sensitivity Report\n\n"]
    lines.append("## Configuration\n\n```json\n" + json.dumps(config, indent=2) + "\n```\n\n")
    lines.append("## Flags\n\n")
    lines.append(flags.to_markdown(index=False))
    lines.append("\n")
    (output_dir / "README_sensitivity.md").write_text("".join(lines), encoding="utf-8")
    print(f"Done. Results written to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
