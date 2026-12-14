# A speed limit for the granular Maxwell demon

Code and data for

> K. Doubrovinski, *A speed limit for the granular Maxwell demon, found by certifying reduced models* (2026, submitted), and its Supplemental Material.

A driven granular gas in two compartments connected by a window clusters into one compartment when driving is weak (the "granular Maxwell demon"). Every standard model of this system assumes that exchange through the window grows in proportion to the window size. Particle simulations show that it does not: only fast grains cross, and through a wide window they shuttle back and forth before collisions cool them, so exchange saturates at a rate set by how fast grains become fast. We found this by joining reduced models to particle simulations along a homotopy in the window parameter and checking where each reduced model's qualitative predictions can be certified.

This repository contains everything needed to reproduce the figures and tables of the Letter and the Supplemental Material.

## Repository layout

```
certification/     particle model (DSMC), reduced models R1-R3, closure measurements,
                   checkpoint drift maps and the criticality test (static certificate)
speed_limit/       relaxation, autocorrelation and heat-transport runs, scaling exponents
                   (dynamical certificate), and the Letter's figures
marconi_puglisi/   hard-disk rerun of the Marconi-Puglisi model (C) and its mean-field variants
figures/           output directory for all figure scripts (pre-generated PDFs included)
```

Each folder holds its scripts together with the data they produce, so scripts are run **from inside their own folder**. Scripts that need code from another folder find it automatically.

## Requirements

Python 3.10 or later with NumPy, SciPy and Matplotlib (tested with Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11):

```
pip install -r requirements.txt
```

The hard-disk code needs a C compiler:

```
cd marconi_puglisi && gcc -O3 -o mp mp.c -lm
```

## Quick start: regenerate the figures from the stored data

Takes a few minutes on a laptop, with no new simulations:

```
./reproduce_figures.sh
```

## The models

Units: threshold energy `E_s = 1`, bath relaxation time `tau_b = 1`. Parameters: restitution `alpha = 0.5`, collision constant `lambda = 10.67` (so `kappa = lambda (1 - alpha^2) tau_b / 8 = 1`), window parameter `r = nu tau_b` from 0.1 to 1000.

| Label | Model | Code |
|---|---|---|
| F | particle model: DSMC, inelastic Maxwell kernel, Ornstein-Uhlenbeck bath, threshold exchange (parity rule) | `certification/dsmc.py` |
| R1 | flux model (1 variable) | `certification/reduced.py` |
| R2 | temperature model (3 variables) | `certification/reduced.py` |
| R3 | shared-fast-grain model (7 variables) | `certification/reduced3.py`, `speed_limit/heat_models.py` |

The closures of R3, the cooling rate `k_down(n) = 2.38 + 5.20 n` and the fast-fraction tail correction `psi`, are stored in `certification/closure_params.json`. They were measured in a single compartment with the window closed (`certification/kdown.py`, output `kdown.json`). Nothing in R3 is fitted to two-compartment data.

## From results to scripts

### Static certificate (criticality of the clustering transition)

| Result | Script(s) | Data | Run time |
|---|---|---|---|
| Closure measurements (SM Table S1) | `certification/kdown.py` | `kdown.json`, `closure_params.json` | ~10 min |
| c2 of R2 along r; tricritical point r* ~ 123 | `scan_r.py`, `scan_r2.py`, `rstar.py` | `scan_r.json` | minutes |
| R2 and R3 curves along r | `curves.py`, `scan3c.py` | `curves.json` | minutes |
| Checkpoint drift maps at r = 10, 100, 600 | `diagram2.py` via `campaign.sh` | `diag2_r10.json`, `diag2_r100.json`, `diag2_r600.json` | **~3 h** on 2 cores |
| Branch fits (effective and intrinsic c2), bootstrap | `ckanalysis.py` | `ck2_10_100_600.json` | seconds |
| Global normal-form fit (g3) | `globalfit2.py` (`globalfit.py`: earlier version) | printed | seconds |
| Parity-rule validation | `paritycheck.py`, `paritycheck2.py` | printed | ~20 min |
| Time-scale indicator (crossings per fast excursion) | `shuttle.py` | printed | minutes |
| Figures: test function, branches with inset, drift maps | `figs_paper2.py` | | ~1 min |

### Speed limit (dynamical certificate)

| Result | Script(s) | Data | Run time |
|---|---|---|---|
| Half-lives of an imbalance (Letter Fig. 3a, SM Table S3) | `speed_limit/decay.py` via `run_decay.sh` | `decay_results.json` | ~1 h |
| Stationary autocorrelation rate | `acf.py` via `run_acf.sh`; `acf_analyze.py` | `eps_r*_s*.npy`, `acf_results.json` | ~2 h |
| Heat transport (Letter Fig. 3c,d, SM Table S4) | `heat.py` via `run_heat.sh`; models in `heat_models.py` | `heat_r*_s1.json` | ~2 h |
| Scaling exponents s(r) (Letter Fig. 3b, SM Table S5) | `exponent.py` | `exponent_models.json`, `exponent_dsmc.json` | seconds |
| Letter Figs. 2 and 3 | `fig_prl2.py` | | seconds |
| SM figures: speed, heat, exponents | `fig_speed_heat.py`, `fig_exponent.py` | | ~1 min |

### Marconi-Puglisi rerun (companion paper)

| Result | Script(s) | Data |
|---|---|---|
| Hard-disk DSMC with the original rules: up/down sweeps, long runs, drift bursts | `mp.c` via `job.sh`, `sweeps.sh`, `burst.sh` | `up_*.txt`, `dn_*.txt`, `long_*.txt`, `burst_*.txt`, `fix*_*.txt` |
| Mean-field variants and finite-ramp loop | `mf.py`, `mf_variants.py`, `mf_ramp.py` | `mf_branch.npy` |
| Drift analysis and figure | `drift.py`, `fig.py` | |

`burst.sh` draws seeds from `$RANDOM`, so a rerun gives statistically equivalent rather than identical data.

### Other scripts

The remaining scripts in `certification/` are exploratory or from an earlier, smaller campaign: `cert.py`, `diagram.py` (first campaign, `diag_r*.json`, `ck2_10_100.json`, `cert_10.json`), `c2fit.py`, `gfig.py`, `gfig2.py`, `diagnose.py`, `drift_R2.py`, `dtcheck.py`, `lamscan.py`, `lamslope.py`, `noise.py`, `r2branch.py`, `relax.py`, `scan3.py`, `t_dsmc.py`, `tail.py`. They are kept for completeness; the published numbers come from the scripts in the tables above.

## Reproducing the particle simulations

The long runs are plain scripts, so they can be run in the background or on a cluster. For example:

```
cd certification && bash campaign.sh          # checkpoint drift maps
cd speed_limit && bash run_decay.sh           # half-lives
cd speed_limit && bash run_heat.sh            # heat transport
cd speed_limit && bash run_acf.sh && python3 acf_analyze.py
```

Time steps: `dt = 2e-3` for r <= 10, `1e-3` for r = 30-100, `5e-4` for r >= 300 (set in the run scripts, through an argument or the `DT` environment variable, or in the plan inside `decay.py`). The parity rule makes crossing exact for a grain that stays above threshold during a step; its residual bias was checked against the ordinary rule at `nu dt = 0.1` (`paritycheck*.py`).

## Use of AI tools

The simulation and analysis code, the numerical work and drafts of the text were produced with the assistance of Claude (Anthropic), a large language model, working under the direction of the author. The author designed the study, directed and checked all steps, and takes full responsibility for the content.

## Citation

If you use this code or data, please cite the Letter (see `CITATION.cff`).

## License

MIT (see `LICENSE`).
