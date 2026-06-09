# Parallel reproducibility package: stochastic schooling trophic cascade

This repository contains CPU-parallel Python scripts for a three-species stochastic schooling trophic-cascade simulation and post-run robustness checks.

## Workstation target

The scripts are configured for a workstation with multiple logical CPU processors. By default, they use about 90% of available logical CPUs. You can override this behavior with `--workers`.

The GPU is not used because the simulation is NumPy/CPU-based and consists of many independent stochastic realizations. The efficient strategy is therefore multiprocessing over realizations.

## Files

- `1_three_species_simulation_with_tuning.py`  
  Runs automatic parameter tuning, then performs the final `L`-sweep and `eta`-sweep simulations. Final simulations are parallelized.

- `2_targeted_parameter_sensitivity.py`  
  Runs local one-at-a-time parameter-sensitivity analysis using the tuned parameters saved by the main script. This script is also parallelized.

- `3_timestep_sensitivity.py`  
  Runs a time-step sensitivity check for selected `dt` and `L` values using the tuned parameters saved by the main script.

- `requirements.txt`  
  Minimal Python dependencies.

## Installation

Create and activate a Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Recommended Windows PowerShell commands

Run the main experiment:

```powershell
python ._three_species_simulation_with_tuning.py --workers 18 *> main_run.log
```

After the main experiment finishes, run the targeted parameter-sensitivity analysis:

```powershell
python ._targeted_parameter_sensitivity.py --workers 18 --n-trials 1000 --multipliers 0.8,0.9,1.0,1.1,1.2 *> parameter_sensitivity.log
```

Then run the time-step sensitivity check:

```powershell
python ._timestep_sensitivity.py --workers 18 --n-trials 1000 *> timestep_sensitivity.log
```

If you want to keep the workstation slightly more responsive, use `--workers 16` instead of `--workers 18`.

## Expected main output

The main run writes files under `outputs/`, including:

- `outputs/parameters.json`
- `outputs/results_raw.csv`
- `outputs/timeseries_metrics.csv`
- `outputs/summary_by_scenario.csv`
- `outputs/cascade_index_by_L.csv`
- `outputs/README_outputs.md`
- `outputs/figures/*.png`
- `outputs/trajectories/*.npz`

The tuning step also writes files under `outputs/tuning/`, including:

- `outputs/tuning/best_params.json`
- `outputs/tuning/best_tuning_summary.json`
- `outputs/tuning/tuning_log.jsonl`

## Expected targeted sensitivity output

The targeted parameter-sensitivity run writes files under `outputs/sensitivity/`, including:

- `outputs/sensitivity/sensitivity_config.json`
- `outputs/sensitivity/sensitivity_raw.csv`
- `outputs/sensitivity/sensitivity_summary.csv`
- `outputs/sensitivity/sensitivity_diagnostics.csv`
- `outputs/sensitivity/sensitivity_flags.csv`
- `outputs/sensitivity/README_sensitivity.md`
- `outputs/sensitivity/figures/*.png`

## Expected time-step sensitivity output

The time-step sensitivity run writes files under `outputs/timestep_sensitivity/`, including:

- `outputs/timestep_sensitivity/timestep_sensitivity_config.json`
- `outputs/timestep_sensitivity/timestep_sensitivity_raw.csv`
- `outputs/timestep_sensitivity/timestep_sensitivity_summary.csv`

## Notes

- Use `--reuse-existing-best` if you already have `outputs/tuning/best_params.json` and do not want to tune again.
- Use `--skip-tuning` only for debugging; it uses the base parameters rather than the tuned accepted candidate.
- The scripts set NumPy-related thread environment variables to `1` to avoid CPU oversubscription when many worker processes are used.
- The scripts are deterministic for fixed parameters, seed settings, and command-line options.
