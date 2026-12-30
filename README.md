# Closed-form classical surrogate for the ZZ quantum feature map

Code and data for *"A closed-form classical surrogate for the ZZ quantum kernel, with application to near-infrared spectroscopic calibration"* (Tekeli). An earlier version is available as arXiv:2608.29422.

We derive the metric induced by the ZZ feature map in the small-bandwidth
regime, $M = I + \pi^{2}Q$ with $Q$ the signless Laplacian of the
entanglement graph, and evaluate the corresponding parameter-free classical
kernel against the quantum kernel on two NIR spectroscopic regression
benchmarks.

## Requirements

```
python >= 3.11
numpy pandas scipy scikit-learn joblib matplotlib qiskit rdata
```

Use a separate environment, because the pinned versions may conflict with
packages you already have:

```bash
conda create -n zzkernel python=3.12
conda activate zzkernel
pip install -r requirements.txt
```

Datasets are downloaded automatically on first run from the public
repositories of the R packages `fda.usc` (Tecator) and `pls` (Gasoline).
No credentials or manual downloads are required.

## Layout

```
src/          analysis scripts
figures/      figure scripts
results/      pre-computed CSV outputs
```

## Reproducing the paper

Each script writes CSVs and prints the corresponding table. All support
`--n-jobs` and `--resume`; runtimes below are for 10 cores.

| Paper item | Command | Runtime |
|---|---|---|
| Table 1 (topology verification) | `python src/topology_test.py` | ~2 min |
| Table 2 (depth × convention) | `python src/reps_conv_test.py` | ~3 min |
| Tables 3, 5 · Figure 3 | `python src/s_threshold_full.py --n-reps 100 --n-jobs 10` | ~40 min |
| Table 4 (twin equivalence) | `python src/t3_twin_robustness.py --n-reps 100 --n-jobs 10` | ~30 min |
| Table 6, ridge rows | `python src/pc_control_full.py --n-reps 100 --n-jobs 10 --with-quantum-anchor` | ~2 h |
| Tables 8, 9, rows with unscaled inputs, and full-spectrum baselines | `python src/edf_study_v3.py --n-reps 100 --n-jobs 10 --qubits 6` | ~1.5 h |
| Tables 6-9 (identical inputs, k by cross-validation) | `python src/equal_input_study.py --n-reps 100 --n-jobs 10` | ~15 min |
| Figure 1 | `python figures/figure3.py --out fig1_metric --formats pdf` | seconds |
| Figure 2 | `python figures/figure2.py --out fig2_scatter --formats pdf` | ~1 min |
| Figure 3 | `python figures/figure1.py --by-target --out fig3_boundary --formats pdf` | seconds |

To regenerate a table from stored results without recomputing:

```bash
python src/equal_input_study.py --report-only
```

This also prints numbers quoted in the running text. The check with a higher
lower limit for the ridge parameter is
`python src/equal_input_study.py --lambda-check --n-jobs 10`.

In `edf_study_v3.py` the classical kernels receive the unscaled principal
component scores, whereas the quantum kernel, its twin and PQK receive scaled
and clipped scores. `equal_input_study.py` gives every kernel the same scaled
input; it is the basis of the main comparison in the paper. It compiles a small C
file on first use; without a compiler it falls back to a slower NumPy version.

`results/` holds the stored outputs. In `edf_full_selected.csv` the family
names are in Turkish (Kuantum = quantum, İkiz = twin, Doğrusal = linear,
Polinom = polynomial, tam spektrum = full spectrum, izotropik = isotropic).

## Changes since V1.0

- New main comparison with identical inputs for all kernels and the number of
  components selected by cross-validation (`src/equal_input_study.py`). In V1.0
  the classical kernels received unscaled scores and the quantum kernel scaled
  ones, which is not a like-for-like comparison.
- Fixed `t3_twin_robustness.py`, `s_threshold_full.py` and `pc_control_full.py`,
  which referred to a script that was not in the repository.
- Stored outputs added in `results/`.

## Determinism

Train/test splits use `random_state = 1000 + replicate`, and
cross-validation folds use a fixed seed, so every family and preprocessing
pipeline sees identical partitions. On another platform the last
reported digit can differ.

## Notes on the analysis

- **Preprocessing is a hyperparameter.** Five pipelines (raw, SNV, first
  and second Savitzky–Golay derivatives, SNV+second derivative) are crossed
  with the kernel grid and selected by cross-validation. Fixing one pipeline
  favours some kernel families over others; see Section 2.3 of the paper.
- **Classical length-scale grids are anchored to the data**, spanning
  $\bar d\cdot 10^{[-1.5,1.5]}$ around the median pairwise distance. With a
  fixed grid the classical baselines select the grid boundary in every
  split, which changes which family attains the lowest error.
- **The twin kernel has no fitted parameters.** $M$ is read off the
  entanglement graph; only the bandwidth is selected, on the same grid used
  for the quantum kernel.

## Data

Analysis outputs are in `results/`. For Figure 3 pass
`--csv results/s_threshold.csv`.

## Citation

```bibtex
@software{tekeli2026,
  author  = {Tekeli, Erkut},
  title   = {A closed-form classical surrogate for the ZZ quantum feature map (code)},
  year    = {2026},
  doi     = {10.5281/zenodo.21978922}
}
```

## License

Code: MIT. Analysis outputs: CC BY 4.0.

---
