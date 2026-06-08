
# Three-species stochastic food-chain simulation package

This package contains code for exploratory simulations of the three-species averaged-interaction model:

- species 1: prey,
- species 2: mesopredators,
- species 3: top predators.

## Run order

1. Run all simulations and generate outputs:

```bash
python src/1_run_three_species_simulation.py
```

2. Regenerate figures from saved CSV files, without rerunning simulations:

```bash
python src/2_regenerate_figures_from_outputs.py
```

## Outputs

The main script saves:

- `outputs/parameters.json`
- `outputs/results_raw.csv`
- `outputs/timeseries_metrics.csv`
- `outputs/summary_by_scenario.csv`
- `outputs/README_outputs.md`
- `outputs/figures/patterns_vs_top_predator_number.png`
- `outputs/figures/patterns_vs_fear_strength.png`
- `outputs/figures/cascade_index.png`
- `outputs/trajectories/sample_trajectory_vary_L_Ldefault_rep0.npz`

## Metrics

The code computes patterns A--D:

- A: mesopredator hunting efficiency,
- B: prey survival / prey release,
- C: mesopredator polarization,
- D: mesopredator spatial dispersion, measured by connected components and nearest-neighbor distance.

## Server recommendations

For exploratory checks, use the default settings. For publication-quality results, edit `PARAMS` in `src/1_run_three_species_simulation.py` and increase:

- `n_trials`, e.g. 50--200,
- `T`, e.g. 30--60,

and reduce:

- `dt`, e.g. 0.01--0.02.

Dependencies: `numpy`, `pandas`, `matplotlib`.
