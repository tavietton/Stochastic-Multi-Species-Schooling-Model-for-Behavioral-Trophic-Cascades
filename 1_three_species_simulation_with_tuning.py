
"""
Model-faithful three-species averaged-interaction simulation with automatic parameter tuning.

Species:
    1. Prey
    2. Mesopredators
    3. Top predators

This code follows the model used in the paper:
    dX_i^a = V_i^a dt + sigma_a dW_i^a,
    dV_i^a = (F_i^{a,intra} + F_i^{a,inter} - lambda_a V_i^a) dt,
where F_i^{a,intra} is averaged attraction--repulsion--alignment within species and
F_i^{a,inter} is the averaged pursuit/avoidance interaction between species.

Important modeling choice:
    This version does NOT add extra biological mechanisms that are absent from the model, such as
    risk-dependent hunting reduction or confinement. The only tuned quantities are model parameters
    and initial-condition geometry.

Run:
    python3 1_run_three_species_simulation_with_tuning_final.py

Outputs:
    outputs/tuning/tuning_log.jsonl
    outputs/tuning/best_params.json
    outputs/tuning/best_tuning_summary.json
    outputs/parameters.json
    outputs/results_raw.csv
    outputs/timeseries_metrics.csv
    outputs/summary_by_scenario.csv
    outputs/cascade_index_by_L.csv
    outputs/figures/*.png
    outputs/trajectories/*.npz
"""

from pathlib import Path
import os
# Avoid oversubscription when many Python worker processes each call NumPy.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import json
import math
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Base parameters for final simulations.
# The tuning routine modifies only model parameters and initial-condition parameters.
# ============================================================
PARAMS = {
    "dt": 0.04,
    "T": 18.0,
    "d": 2,
    "N_prey": 60,
    "N_meso": 10,
    "N_top_default": 4,
    "sigma_prey": 0.015,
    "sigma_meso": 0.012,
    "sigma_top": 0.010,
    "lambda_prey": 0.35,
    "lambda_meso": 0.50,
    "lambda_top": 0.50,
    "eps": 0.08,
    "p": 2.0,
    "q": 4.0,
    "r_att": 1.0,
    "r_rep": 0.55,
    "alpha_prey": 0.22,
    "beta_prey": 0.10,
    "alpha_meso": 0.10,
    "beta_meso": 0.10,
    "alpha_top": 0.05,
    "beta_top": 0.05,
    "k_prey_avoid_meso": 1.10,
    "k_meso_hunt_prey": 2.50,
    "k_meso_avoid_top": 3.00,
    "k_top_hunt_meso": 0.80,
    "c_inter": 0.10,
    "R_inter": 2.0,
    "theta_inter": 1.0,
    "capture_prey_by_meso": 0.20,
    "capture_meso_by_top": 0.10,
    "component_threshold_meso": 1.45,
    "transient_fraction": 0.30,
    "save_every": 8,
    "n_trials": 1000,
    "L_values": [0, 2, 4, 6, 8],
    "eta_values": [0.0, 0.75, 1.5, 3.0, 5.0, 7.0],
    "base_seed": 20260607,
    # Parallel execution. None means use about 90 percent of available logical CPUs.
    "parallel_workers": None,
    "parallel_chunksize": 8,
    # Initial-condition geometry. These are not extra forces; they only set the initial state.
    "meso_initial_distance": 2.20,
    "top_initial_ahead_distance": -1.10,
    "top_lateral_offset": 0.50,
}


# ============================================================
# Tuning settings.
# ============================================================
TUNING = {
    "enabled": True,
    "reuse_existing_best": False,
    "timeout_hours": 12.0,
    "max_candidates": 1200,
    "tune_trials": 4,
    "tune_T": 14.0,
    "tune_dt": 0.05,
    "L_baseline": 0,
    "L_effect": 4,
    "eta_effect": 3.0,
    "seed": 987654321,
    # Desired qualitative patterns.
    "baseline_survival_min": 0.10,
    "baseline_survival_max": 0.90,
    "prey_release_min": 0.05,
    "hunting_reduction_fraction_min": 0.10,
    "component_increase_min": 0.50,
    "polarization_drop_min": 0.02,
}


# ============================================================
# Core model utilities
# ============================================================
def pairwise_diff(A, B):
    return A[:, None, :] - B[None, :, :]


def intra_force(X, V, active, alpha, beta, p_exp, q_exp, r_att, r_rep, eps):
    """Averaged intra-species attraction--repulsion--alignment force."""
    F = np.zeros_like(X)
    n_active = int(active.sum())
    if n_active <= 1:
        return F
    idx = np.where(active)[0]
    Xa = X[idx]
    Va = V[idx]
    D = pairwise_diff(Xa, Xa)
    dist = np.linalg.norm(D, axis=2)
    np.fill_diagonal(dist, np.inf)
    A = (r_att**p_exp) / (dist**p_exp + eps) - (r_rep**q_exp) / (dist**q_exp + eps)
    B = (r_att**p_exp) / (dist**p_exp + eps) + (r_rep**q_exp) / (dist**q_exp + eps)
    A[np.isinf(dist)] = 0.0
    B[np.isinf(dist)] = 0.0
    Vdiff = Va[:, None, :] - Va[None, :, :]
    F[idx] = -alpha / n_active * np.sum(A[:, :, None] * D, axis=1) - beta / n_active * np.sum(B[:, :, None] * Vdiff, axis=1)
    return F


def inter_force(Xa, Va, active_a, Xb, Vb, active_b, sign, kappa, c, R, theta, eps):
    """Averaged inter-species pursuit/avoidance force."""
    F = np.zeros_like(Xa)
    n_a = int(active_a.sum())
    n_b = int(active_b.sum())
    if n_a == 0 or n_b == 0 or sign == 0 or kappa == 0:
        return F
    ia = np.where(active_a)[0]
    ib = np.where(active_b)[0]
    D = pairwise_diff(Xa[ia], Xb[ib])
    dist = np.linalg.norm(D, axis=2)
    K = (R**theta) / (dist**theta + eps)
    Vdiff = Va[ia][:, None, :] - Vb[ib][None, :, :]
    F[ia] = sign * kappa / n_b * np.sum(K[:, :, None] * (D + c * Vdiff), axis=1)
    return F


def polarization(V, active):
    idx = np.where(active)[0]
    if len(idx) == 0:
        return np.nan
    speed = np.linalg.norm(V[idx], axis=1)
    mask = speed > 1e-12
    if mask.sum() == 0:
        return 0.0
    dirs = V[idx][mask] / speed[mask, None]
    return float(np.linalg.norm(dirs.sum(axis=0)) / dirs.shape[0])


def connected_components_count(X, active, threshold):
    idx = np.where(active)[0]
    n = len(idx)
    if n == 0:
        return 0
    if n == 1:
        return 1
    D = np.linalg.norm(pairwise_diff(X[idx], X[idx]), axis=2)
    adj = D <= threshold
    seen = np.zeros(n, dtype=bool)
    comps = 0
    for i in range(n):
        if seen[i]:
            continue
        comps += 1
        stack = [i]
        seen[i] = True
        while stack:
            u = stack.pop()
            for v in np.where(adj[u] & (~seen))[0]:
                seen[v] = True
                stack.append(v)
    return comps


def mean_nearest_neighbor(X, active):
    idx = np.where(active)[0]
    if len(idx) <= 1:
        return np.nan
    D = np.linalg.norm(pairwise_diff(X[idx], X[idx]), axis=2)
    np.fill_diagonal(D, np.inf)
    return float(np.mean(np.min(D, axis=1)))


def init_state(p, L, seed):
    """Initial geometry; this is part of the simulation design, not an extra force."""
    rng = np.random.default_rng(seed)
    d = p["d"]
    N = p["N_prey"]
    M = p["N_meso"]
    angle = rng.uniform(0, 2 * np.pi)
    axis = np.array([np.cos(angle), np.sin(angle)])
    perp = np.array([-axis[1], axis[0]])
    prey_center = np.zeros(d)
    meso_center = prey_center + p["meso_initial_distance"] * axis
    top_center = meso_center + p["top_initial_ahead_distance"] * axis + p["top_lateral_offset"] * perp
    Xp = prey_center + rng.normal(scale=0.55, size=(N, d))
    Xm = meso_center + rng.normal(scale=0.38, size=(M, d))
    Xt = top_center + rng.normal(scale=0.38, size=(L, d)) if L > 0 else np.zeros((0, d))
    Vp = -0.10 * axis + rng.normal(scale=0.05, size=(N, d))
    Vm = -0.20 * axis + rng.normal(scale=0.05, size=(M, d))
    Vt = 0.05 * perp + rng.normal(scale=0.05, size=(L, d)) if L > 0 else np.zeros((0, d))
    return Xp, Vp, Xm, Vm, Xt, Vt


def capture_update(Xp, Xm, Xt, active_p, active_m, active_t, cap_pm, cap_mt):
    prey_cap = 0
    meso_cap = 0
    ip = np.where(active_p)[0]
    im = np.where(active_m)[0]
    if len(ip) and len(im):
        D = np.linalg.norm(pairwise_diff(Xp[ip], Xm[im]), axis=2)
        loc = np.where(D.min(axis=1) < cap_pm)[0]
        if len(loc):
            active_p[ip[loc]] = False
            prey_cap = len(loc)
    im = np.where(active_m)[0]
    it = np.where(active_t)[0]
    if len(im) and len(it):
        D = np.linalg.norm(pairwise_diff(Xm[im], Xt[it]), axis=2)
        loc = np.where(D.min(axis=1) < cap_mt)[0]
        if len(loc):
            active_m[im[loc]] = False
            meso_cap = len(loc)
    return prey_cap, meso_cap


# ============================================================
# Simulation
# ============================================================
def simulate_trial(p, L, eta, seed, save_trajectory=False):
    rng = np.random.default_rng(seed + 12345)
    dt = p["dt"]
    T = p["T"]
    steps = int(round(T / dt))
    d = p["d"]
    N = p["N_prey"]
    M = p["N_meso"]
    Xp, Vp, Xm, Vm, Xt, Vt = init_state(p, L, seed)
    active_p = np.ones(N, dtype=bool)
    active_m = np.ones(M, dtype=bool)
    active_t = np.ones(L, dtype=bool)
    prey_cap_total = 0
    meso_cap_total = 0
    meso_alive_time = 0.0
    top_alive_time = 0.0
    rows = []
    traj = {"t": [], "Xp": [], "Xm": [], "Xt": [], "active_p": [], "active_m": []} if save_trajectory else None
    for step in range(steps + 1):
        t = step * dt
        if step % p["save_every"] == 0 or step == steps:
            if active_p.any() and active_m.any():
                mp_dist = float(np.linalg.norm(Xm[active_m].mean(axis=0) - Xp[active_p].mean(axis=0)))
            else:
                mp_dist = np.nan
            rows.append({
                "t": t,
                "prey_survival": float(active_p.mean()),
                "meso_survival": float(active_m.mean()),
                "meso_polarization": polarization(Vm, active_m),
                "meso_components": connected_components_count(Xm, active_m, p["component_threshold_meso"]),
                "meso_nn_distance": mean_nearest_neighbor(Xm, active_m),
                "meso_prey_centroid_distance": mp_dist,
                "prey_alive": int(active_p.sum()),
                "meso_alive": int(active_m.sum()),
            })
            if save_trajectory:
                traj["t"].append(t)
                traj["Xp"].append(Xp.copy())
                traj["Xm"].append(Xm.copy())
                traj["Xt"].append(Xt.copy())
                traj["active_p"].append(active_p.copy())
                traj["active_m"].append(active_m.copy())
        if step == steps:
            break
        Fp = intra_force(Xp, Vp, active_p, p["alpha_prey"], p["beta_prey"], p["p"], p["q"], p["r_att"], p["r_rep"], p["eps"])
        Fm = intra_force(Xm, Vm, active_m, p["alpha_meso"], p["beta_meso"], p["p"], p["q"], p["r_att"], p["r_rep"], p["eps"])
        Ft = intra_force(Xt, Vt, active_t, p["alpha_top"], p["beta_top"], p["p"], p["q"], p["r_att"], p["r_rep"], p["eps"]) if L > 0 else np.zeros((0, d))
        # Interactions follow the sign convention in the paper.
        # Prey avoid mesopredators: s_12=+1.
        Fp += inter_force(Xp, Vp, active_p, Xm, Vm, active_m, +1, p["k_prey_avoid_meso"], p["c_inter"], p["R_inter"], p["theta_inter"], p["eps"])
        # Mesopredators pursue prey: s_21=-1.
        Fm += inter_force(Xm, Vm, active_m, Xp, Vp, active_p, -1, p["k_meso_hunt_prey"], p["c_inter"], p["R_inter"], p["theta_inter"], p["eps"])
        if L > 0:
            # Mesopredators avoid top predators: s_23=+1.
            Fm += inter_force(Xm, Vm, active_m, Xt, Vt, active_t, +1, eta, p["c_inter"], p["R_inter"], p["theta_inter"], p["eps"])
            # Top predators pursue mesopredators: s_32=-1.
            Ft += inter_force(Xt, Vt, active_t, Xm, Vm, active_m, -1, p["k_top_hunt_meso"], p["c_inter"], p["R_inter"], p["theta_inter"], p["eps"])
        Fp -= p["lambda_prey"] * Vp
        Fm -= p["lambda_meso"] * Vm
        if L > 0:
            Ft -= p["lambda_top"] * Vt
        sqrt_dt = math.sqrt(dt)
        for X, V, F, active, sig in [
            (Xp, Vp, Fp, active_p, p["sigma_prey"]),
            (Xm, Vm, Fm, active_m, p["sigma_meso"]),
            (Xt, Vt, Ft, active_t, p["sigma_top"] if L > 0 else 0.0),
        ]:
            idx = np.where(active)[0]
            if len(idx):
                V[idx] += F[idx] * dt
                X[idx] += V[idx] * dt + sig * sqrt_dt * rng.normal(size=(len(idx), d))
            V[~active] = 0.0
        pc, mc = capture_update(Xp, Xm, Xt, active_p, active_m, active_t, p["capture_prey_by_meso"], p["capture_meso_by_top"])
        prey_cap_total += pc
        meso_cap_total += mc
        # Use total active time, not only post-transient active time, to avoid artificial huge efficiencies.
        meso_alive_time += active_m.sum() * dt
        top_alive_time += active_t.sum() * dt
    ts = pd.DataFrame(rows)
    post = ts[ts["t"] >= p["transient_fraction"] * T]
    meso_eff = prey_cap_total / meso_alive_time if meso_alive_time > 0 else 0.0
    top_eff = meso_cap_total / top_alive_time if (L > 0 and top_alive_time > 0) else 0.0
    out = {
        "seed": seed,
        "L_top": L,
        "eta": eta,
        "prey_captured": prey_cap_total,
        "meso_captured_by_top": meso_cap_total,
        "final_prey_survival": float(active_p.mean()),
        "final_meso_survival": float(active_m.mean()),
        "meso_hunting_efficiency": float(meso_eff),
        "top_capture_efficiency": float(top_eff),
        "avg_meso_polarization": float(post["meso_polarization"].mean()),
        "avg_meso_components": float(post["meso_components"].mean()),
        "avg_meso_nn_distance": float(post["meso_nn_distance"].mean()),
        "avg_meso_prey_centroid_distance": float(post["meso_prey_centroid_distance"].mean()),
    }
    return out, ts, traj


# ============================================================
# Tuning
# ============================================================
def summarize_trials(rows):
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
    ]
    return {k: float(df[k].mean()) for k in keys}


def evaluate_candidate(p, tune, candidate_id):
    rows0 = []
    rows1 = []
    seeds = [p["base_seed"] + 1000000 + candidate_id * 100 + j for j in range(tune["tune_trials"])]
    for seed in seeds:
        row0, _, _ = simulate_trial(p, L=tune["L_baseline"], eta=tune["eta_effect"], seed=seed, save_trajectory=False)
        row1, _, _ = simulate_trial(p, L=tune["L_effect"], eta=tune["eta_effect"], seed=seed + 17, save_trajectory=False)
        rows0.append(row0)
        rows1.append(row1)
    b = summarize_trials(rows0)
    e = summarize_trials(rows1)
    prey_release = e["final_prey_survival"] - b["final_prey_survival"]
    hunting_reduction = b["meso_hunting_efficiency"] - e["meso_hunting_efficiency"]
    hunting_reduction_fraction = hunting_reduction / max(b["meso_hunting_efficiency"], 1e-8)
    pol_drop = b["avg_meso_polarization"] - e["avg_meso_polarization"]
    comp_increase = e["avg_meso_components"] - b["avg_meso_components"]
    nn_increase = e["avg_meso_nn_distance"] - b["avg_meso_nn_distance"]
    baseline_low_penalty = max(0.0, tune["baseline_survival_min"] - b["final_prey_survival"])
    baseline_high_penalty = max(0.0, b["final_prey_survival"] - tune["baseline_survival_max"])
    score = 0.0
    score += 4.0 * prey_release
    score += 2.5 * hunting_reduction_fraction
    score += 1.5 * pol_drop
    score += 0.35 * comp_increase
    score += 0.08 * nn_increase
    score -= 4.0 * (baseline_low_penalty + baseline_high_penalty)
    accepted = (
        tune["baseline_survival_min"] <= b["final_prey_survival"] <= tune["baseline_survival_max"]
        and prey_release >= tune["prey_release_min"]
        and hunting_reduction_fraction >= tune["hunting_reduction_fraction_min"]
        and comp_increase >= tune["component_increase_min"]
        and pol_drop >= tune["polarization_drop_min"]
    )
    return {
        "candidate_id": candidate_id,
        "accepted": bool(accepted),
        "score": float(score),
        "baseline": b,
        "effect": e,
        "diagnostics": {
            "prey_release": float(prey_release),
            "hunting_reduction": float(hunting_reduction),
            "hunting_reduction_fraction": float(hunting_reduction_fraction),
            "polarization_drop": float(pol_drop),
            "component_increase": float(comp_increase),
            "nn_increase": float(nn_increase),
        },
    }


def sample_candidate(base, rng):
    p = copy.deepcopy(base)
    p["T"] = TUNING["tune_T"]
    p["dt"] = TUNING["tune_dt"]
    p["meso_initial_distance"] = float(rng.uniform(1.4, 2.8))
    p["top_initial_ahead_distance"] = float(rng.uniform(-2.2, 0.0))
    p["top_lateral_offset"] = float(rng.uniform(-1.5, 1.5))
    p["k_meso_hunt_prey"] = float(rng.uniform(1.8, 4.2))
    p["k_prey_avoid_meso"] = float(rng.uniform(0.5, 1.8))
    p["k_meso_avoid_top"] = float(rng.uniform(1.0, 6.0))
    p["k_top_hunt_meso"] = float(rng.uniform(0.05, 1.4))
    p["capture_prey_by_meso"] = float(rng.uniform(0.16, 0.30))
    p["capture_meso_by_top"] = float(rng.uniform(0.04, 0.14))
    p["lambda_meso"] = float(rng.uniform(0.35, 1.00))
    p["lambda_top"] = float(rng.uniform(0.35, 1.00))
    p["alpha_meso"] = float(rng.uniform(0.04, 0.22))
    p["beta_meso"] = float(rng.uniform(0.04, 0.22))
    return p


def tune_parameters(base_params, output_dir, tune=TUNING):
    output_dir = Path(output_dir)
    tune_dir = output_dir / "tuning"
    tune_dir.mkdir(parents=True, exist_ok=True)
    existing_params = tune_dir / "best_params.json"
    existing_summary = tune_dir / "best_tuning_summary.json"
    if tune.get("reuse_existing_best", False) and existing_params.exists():
        with existing_params.open("r", encoding="utf-8") as f:
            best_params = json.load(f)
        if existing_summary.exists():
            with existing_summary.open("r", encoding="utf-8") as f:
                best_result = json.load(f)
        else:
            best_result = {"accepted": None, "message": "Loaded existing best parameters."}
        print(f"Loaded existing tuned parameters from {existing_params}", flush=True)
        return best_params, best_result
    rng = np.random.default_rng(tune["seed"])
    t0 = time.time()
    deadline = t0 + tune["timeout_hours"] * 3600.0
    best_params = None
    best_result = None
    log_path = tune_dir / "tuning_log.jsonl"
    with log_path.open("w", encoding="utf-8") as log:
        for cand in range(1, tune["max_candidates"] + 1):
            if time.time() >= deadline:
                break
            p = sample_candidate(base_params, rng)
            result = evaluate_candidate(p, tune, cand)
            record = {"candidate_id": cand, "params": p, "result": result, "elapsed_seconds": time.time() - t0}
            log.write(json.dumps(record) + "\n")
            log.flush()
            if best_result is None or result["score"] > best_result["score"]:
                best_result = result
                best_params = p
                (tune_dir / "best_params_so_far.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")
                (tune_dir / "best_tuning_summary_so_far.json").write_text(json.dumps(best_result, indent=2), encoding="utf-8")
            dgn = result["diagnostics"]
            print(
                f"tune candidate={cand} score={result['score']:.3f} accepted={result['accepted']} "
                f"release={dgn['prey_release']:.3f} hunting_red_frac={dgn['hunting_reduction_fraction']:.3f} "
                f"comp_inc={dgn['component_increase']:.3f} pol_drop={dgn['polarization_drop']:.3f}",
                flush=True,
            )
            if result["accepted"]:
                best_params = p
                best_result = result
                break
    if best_params is None:
        best_params = copy.deepcopy(base_params)
        best_result = {"accepted": False, "score": None, "message": "No candidate was evaluated; using base parameters."}
    # Restore final simulation settings after tuning.
    best_params["T"] = base_params["T"]
    best_params["dt"] = base_params["dt"]
    best_params["n_trials"] = base_params["n_trials"]
    best_params["L_values"] = base_params["L_values"]
    best_params["eta_values"] = base_params["eta_values"]
    (tune_dir / "best_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    (tune_dir / "best_tuning_summary.json").write_text(json.dumps(best_result, indent=2), encoding="utf-8")
    print("TUNING FINISHED", json.dumps(best_result, indent=2), flush=True)
    return best_params, best_result


# ============================================================
# Output and plotting
# ============================================================
def errbar(ax, df, x, y, xlabel, ylabel, title):
    g = df.groupby(x)[y].agg(["mean", "std", "count"]).reset_index()
    se = g["std"].fillna(0) / np.sqrt(g["count"])
    ax.errorbar(g[x], g["mean"], yerr=se, marker="o", capsize=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)


def make_figures(raw, ts, figdir):
    figdir = Path(figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    dfL = raw[raw["experiment"] == "vary_L"]
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    errbar(axs[0, 0], dfL, "L_top", "meso_hunting_efficiency", "Number of top predators L", "Prey captures per mesopredator-time", "A: Mesopredator hunting efficiency")
    errbar(axs[0, 1], dfL, "L_top", "final_prey_survival", "Number of top predators L", "Final prey survival rate", "B: Prey survival / prey release")
    errbar(axs[1, 0], dfL, "L_top", "avg_meso_polarization", "Number of top predators L", "Mean mesopredator polarization", "C: Mesopredator coordination")
    errbar(axs[1, 1], dfL, "L_top", "avg_meso_components", "Number of top predators L", "Mean mesopredator components", "D: Mesopredator spatial dispersion")
    fig.tight_layout()
    fig.savefig(figdir / "patterns_vs_top_predator_number.png", dpi=250)
    plt.close(fig)
    dfE = raw[raw["experiment"] == "vary_eta"]
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    errbar(axs[0, 0], dfE, "eta", "meso_hunting_efficiency", "Fear strength eta", "Prey captures per mesopredator-time", "A: Hunting efficiency vs fear")
    errbar(axs[0, 1], dfE, "eta", "final_prey_survival", "Fear strength eta", "Final prey survival rate", "B: Prey survival vs fear")
    errbar(axs[1, 0], dfE, "eta", "avg_meso_polarization", "Fear strength eta", "Mean mesopredator polarization", "C: Coordination vs fear")
    errbar(axs[1, 1], dfE, "eta", "avg_meso_nn_distance", "Fear strength eta", "Mean nearest-neighbor distance", "D: Spatial dispersion vs fear")
    fig.tight_layout()
    fig.savefig(figdir / "patterns_vs_fear_strength.png", dpi=250)
    plt.close(fig)
    baseline = dfL[dfL["L_top"] == 0]["final_prey_survival"].mean()
    g = dfL.groupby("L_top")["final_prey_survival"].mean().reset_index()
    g["cascade_index"] = g["final_prey_survival"] - baseline
    g.to_csv(figdir.parent / "cascade_index_by_L.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axhline(0, color="black", lw=1)
    ax.plot(g["L_top"], g["cascade_index"], marker="o")
    ax.set_xlabel("Number of top predators L")
    ax.set_ylabel("Survival(L) - Survival(0)")
    ax.set_title("Behavioral trophic-cascade index")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(figdir / "cascade_index.png", dpi=250)
    plt.close(fig)


def make_report(raw, output_dir, tuning_summary=None):
    output_dir = Path(output_dir)
    dfL = raw[raw["experiment"] == "vary_L"]
    lines = ["# Simulation output report\n\n"]
    if tuning_summary is not None:
        lines.append("## Tuning summary\n\n")
        lines.append(f"- Accepted: {tuning_summary.get('accepted')}\n")
        lines.append(f"- Score: {tuning_summary.get('score')}\n")
        if "diagnostics" in tuning_summary:
            for k, v in tuning_summary["diagnostics"].items():
                lines.append(f"- {k}: {v}\n")
        lines.append("\n")
    lines.append("## L-sweep means\n\n")
    for metric in ["meso_hunting_efficiency", "final_prey_survival", "avg_meso_polarization", "avg_meso_components", "avg_meso_nn_distance", "avg_meso_prey_centroid_distance"]:
        g = dfL.groupby("L_top")[metric].mean()
        lines.append("- " + metric + ": " + ", ".join([f"L={int(k)}: {v:.3f}" for k, v in g.items()]) + ".\n")
    (output_dir / "README_outputs.md").write_text("".join(lines), encoding="utf-8")



def default_worker_count(fraction=0.90):
    """Use about 90 percent of logical CPU cores by default."""
    n = os.cpu_count() or 1
    return max(1, min(n, int(math.floor(fraction * n))))


def _simulate_experiment_job(job):
    """Worker job for final simulations. Returns raw row and time-series rows."""
    p, experiment, L, eta, seed, rep = job
    row, ts, _ = simulate_trial(p, L=L, eta=eta, seed=seed, save_trajectory=False)
    row["experiment"] = experiment
    row["rep"] = rep
    ts = ts.copy()
    ts["experiment"] = experiment
    ts["seed"] = seed
    ts["L_top"] = L
    ts["eta"] = eta
    ts["rep"] = rep
    return row, ts.to_dict("records")


def build_experiment_jobs(p):
    """Build deterministic job list for the L-sweep and eta-sweep."""
    jobs = []
    for L in p["L_values"]:
        for rep in range(p["n_trials"]):
            seed = p["base_seed"] + 1000 * L + rep
            jobs.append((copy.deepcopy(p), "vary_L", L, p["k_meso_avoid_top"], seed, rep))
    for eta in p["eta_values"]:
        for rep in range(p["n_trials"]):
            seed = p["base_seed"] + 50000 + int(1000 * eta) + rep
            jobs.append((copy.deepcopy(p), "vary_eta", p["N_top_default"], eta, seed, rep))
    return jobs

def run_experiments(output_dir, params, tuning_summary=None, workers=None, parallel=True):
    output_dir = Path(output_dir)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    (output_dir / "trajectories").mkdir(parents=True, exist_ok=True)
    p = copy.deepcopy(params)
    json.dump(p, open(output_dir / "parameters.json", "w"), indent=2)

    if workers is None:
        workers = p.get("parallel_workers", None)
    if workers is None:
        workers = default_worker_count(0.90)
    workers = max(1, int(workers))
    chunksize = int(p.get("parallel_chunksize", 8))

    jobs = build_experiment_jobs(p)
    raw_rows = []
    ts_records = []

    print(f"Final simulations: jobs={len(jobs)}, workers={workers}, chunksize={chunksize}, parallel={parallel}", flush=True)

    if parallel and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for k, (row, ts_rows) in enumerate(ex.map(_simulate_experiment_job, jobs, chunksize=chunksize), start=1):
                raw_rows.append(row)
                ts_records.extend(ts_rows)
                if k % 250 == 0 or k == len(jobs):
                    print(f"  completed {k}/{len(jobs)} final simulation jobs", flush=True)
    else:
        for k, job in enumerate(jobs, start=1):
            row, ts_rows = _simulate_experiment_job(job)
            raw_rows.append(row)
            ts_records.extend(ts_rows)
            if k % 250 == 0 or k == len(jobs):
                print(f"  completed {k}/{len(jobs)} final simulation jobs", flush=True)

    # Save one sample trajectory separately. This does not affect raw results.
    sample_seed = p["base_seed"] + 1000 * p["N_top_default"]
    _, _, traj = simulate_trial(p, L=p["N_top_default"], eta=p["k_meso_avoid_top"], seed=sample_seed, save_trajectory=True)
    np.savez_compressed(
        output_dir / "trajectories" / "sample_trajectory_vary_L_Ldefault_rep0.npz",
        **{k: np.array(v, dtype=object) if k != "t" else np.array(v) for k, v in traj.items()}
    )

    raw = pd.DataFrame(raw_rows)
    ts = pd.DataFrame(ts_records)
    raw.to_csv(output_dir / "results_raw.csv", index=False)
    ts.to_csv(output_dir / "timeseries_metrics.csv", index=False)

    summary = raw.groupby(["experiment", "L_top", "eta"]).agg(["mean", "std", "count"])
    summary.columns = ["_".join([str(c) for c in col if c]) for col in summary.columns]
    summary.reset_index().to_csv(output_dir / "summary_by_scenario.csv", index=False)

    make_figures(raw, ts, output_dir / "figures")
    make_report(raw, output_dir, tuning_summary=tuning_summary)
    return raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Three-species stochastic schooling simulation with tuning and parallel final runs.")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes for final simulations. Default: about 90 percent of logical CPUs.")
    parser.add_argument("--no-parallel", action="store_true", help="Run final simulations sequentially.")
    parser.add_argument("--n-trials", type=int, default=None, help="Override number of trials per scenario.")
    parser.add_argument("--reuse-existing-best", action="store_true", help="Reuse outputs/tuning/best_params.json if available.")
    parser.add_argument("--skip-tuning", action="store_true", help="Skip tuning and use PARAMS directly.")
    args = parser.parse_args()

    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.n_trials is not None:
        PARAMS["n_trials"] = int(args.n_trials)
    if args.reuse_existing_best:
        TUNING["reuse_existing_best"] = True
    if args.skip_tuning:
        TUNING["enabled"] = False

    if TUNING.get("enabled", True):
        tuned_params, tuning_summary = tune_parameters(PARAMS, out, TUNING)
    else:
        tuned_params = copy.deepcopy(PARAMS)
        tuning_summary = {"accepted": None, "message": "Tuning disabled."}

    if args.n_trials is not None:
        tuned_params["n_trials"] = int(args.n_trials)

    raw = run_experiments(
        out,
        tuned_params,
        tuning_summary=tuning_summary,
        workers=args.workers,
        parallel=not args.no_parallel,
    )
    print(f"Output directory: {out}", flush=True)
    print(f"Done. rows={len(raw)}, elapsed={time.time() - t0:.1f}s", flush=True)
