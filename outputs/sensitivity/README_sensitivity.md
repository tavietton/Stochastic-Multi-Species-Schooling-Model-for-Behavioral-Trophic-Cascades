# Targeted Local Parameter-Sensitivity Report

## Configuration

```json
{
  "module": "D:\\tavietton\\Research\\20260608\\1_three_species_simulation_with_tuning.py",
  "params": "outputs\\parameters.json",
  "output_dir": "outputs\\sensitivity",
  "parameters": [
    "k_meso_hunt_prey",
    "k_meso_avoid_top",
    "capture_prey_by_meso",
    "capture_meso_by_top",
    "meso_initial_distance"
  ],
  "multipliers": [
    0.8,
    0.9,
    1.0,
    1.1,
    1.2
  ],
  "n_trials": 1000,
  "workers": 18,
  "chunksize": 16,
  "L_baseline": 0,
  "L_effect": 4,
  "base_seed_offset": 9000000
}
```

## Flags

| parameter             |   base_value |   multiplier |   perturbed_value | flag_prey_release_positive   | flag_hunting_reduced   | flag_polarization_reduced   | flag_components_increased   | flag_all_four_patterns   |
|:----------------------|-------------:|-------------:|------------------:|:-----------------------------|:-----------------------|:----------------------------|:----------------------------|:-------------------------|
| capture_meso_by_top   |    0.0730004 |          0.8 |         0.0584003 | True                         | True                   | True                        | True                        | True                     |
| capture_meso_by_top   |    0.0730004 |          0.9 |         0.0657003 | True                         | True                   | True                        | True                        | True                     |
| capture_meso_by_top   |    0.0730004 |          1   |         0.0730004 | True                         | True                   | True                        | True                        | True                     |
| capture_meso_by_top   |    0.0730004 |          1.1 |         0.0803004 | True                         | True                   | True                        | True                        | True                     |
| capture_meso_by_top   |    0.0730004 |          1.2 |         0.0876005 | True                         | True                   | True                        | True                        | True                     |
| capture_prey_by_meso  |    0.227038  |          0.8 |         0.18163   | True                         | True                   | True                        | True                        | True                     |
| capture_prey_by_meso  |    0.227038  |          0.9 |         0.204334  | True                         | True                   | True                        | True                        | True                     |
| capture_prey_by_meso  |    0.227038  |          1   |         0.227038  | True                         | True                   | True                        | True                        | True                     |
| capture_prey_by_meso  |    0.227038  |          1.1 |         0.249742  | True                         | True                   | True                        | True                        | True                     |
| capture_prey_by_meso  |    0.227038  |          1.2 |         0.272446  | True                         | True                   | True                        | True                        | True                     |
| k_meso_avoid_top      |    4.34493   |          0.8 |         3.47594   | True                         | True                   | True                        | True                        | True                     |
| k_meso_avoid_top      |    4.34493   |          0.9 |         3.91043   | True                         | True                   | True                        | True                        | True                     |
| k_meso_avoid_top      |    4.34493   |          1   |         4.34493   | True                         | True                   | True                        | True                        | True                     |
| k_meso_avoid_top      |    4.34493   |          1.1 |         4.77942   | True                         | True                   | True                        | True                        | True                     |
| k_meso_avoid_top      |    4.34493   |          1.2 |         5.21391   | True                         | True                   | True                        | True                        | True                     |
| k_meso_hunt_prey      |    2.64866   |          0.8 |         2.11893   | True                         | True                   | True                        | True                        | True                     |
| k_meso_hunt_prey      |    2.64866   |          0.9 |         2.38379   | True                         | True                   | True                        | True                        | True                     |
| k_meso_hunt_prey      |    2.64866   |          1   |         2.64866   | True                         | True                   | True                        | True                        | True                     |
| k_meso_hunt_prey      |    2.64866   |          1.1 |         2.91353   | True                         | True                   | True                        | True                        | True                     |
| k_meso_hunt_prey      |    2.64866   |          1.2 |         3.17839   | True                         | True                   | True                        | True                        | True                     |
| meso_initial_distance |    2.01049   |          0.8 |         1.60839   | True                         | True                   | True                        | True                        | True                     |
| meso_initial_distance |    2.01049   |          0.9 |         1.80944   | True                         | True                   | True                        | True                        | True                     |
| meso_initial_distance |    2.01049   |          1   |         2.01049   | True                         | True                   | True                        | True                        | True                     |
| meso_initial_distance |    2.01049   |          1.1 |         2.21154   | True                         | True                   | True                        | True                        | True                     |
| meso_initial_distance |    2.01049   |          1.2 |         2.41259   | True                         | True                   | True                        | True                        | True                     |
