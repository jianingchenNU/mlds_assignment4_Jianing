# IEMS 469 Assignment 4: AutoML with a Genetic Algorithm and Bayesian Optimization

Tunes the mini-batch size B in [16, 1024] and the hidden activation (relu, sigmoid, tanh) of a
784-128-10 MLP trained with plain SGD on the digits of a Federated EMNIST subset. The objective is
validation macro-F1 at convergence. Part 1 uses a hand-written GA, Part 2 uses `bayesian-optimization`.

| method | B | act | val F1 (search) | val F1 (seeds 1-5) | test F1 | unique trainings |
|---|---|---|---|---|---|---|
| GA | 173 | relu | 0.9248 | 0.9139 | 0.9435 | 50 |
| BO | 224 | relu | 0.9117 | 0.9112 | 0.9324 | 30 |
| grid reference (T5) | 16 | relu | 0.9553 | 0.9565 | n/a | n/a |

Tests: T1-T5 pass; T6, T7, T8 fail with the reasons given in report/report.pdf.

## Install

Python 3.13 (Windows or Linux), CPU only.

```
pip install -r requirements.txt
```

## Step 1: prepare the data (once)

The course files `data/train_data.npy` and `data/test_data.npy` are object-dtype pickles. The
script `prepare_data.py` lists every class reference in them without running any code, then loads
them with an unpickler that allows only numpy arrays/dtypes/scalars and dict/list. It never calls
`np.load(allow_pickle=True)`. It pools the 100 clients, keeps labels 0-9 and writes numeric
`data/train_X.npy`, `train_y.npy`, `test_X.npy` and `test_y.npy`. All later code loads only these, with
`allow_pickle=False`.

```
python -I prepare_data.py data data
```

Output: 9517 train and 1049 test images, 28x28, float32 in [0, 1] with a white background.
`automl/data.py` inverts the pixels (`x = 1 - x`) for train, val and test alike.

## Full run, in order

```
python run_ga.py                    # GA: mu 12, lam 4, G 15 -> runs/ga/log.jsonl, results/selected.json["ga"]
python run_bo.py                    # BO: init 5, iter 25 -> runs/bo/, results/bo_progress.txt, selected.json["bo"]
python validate/t5_grid.py          # reference grid (T6, T7 and bo_surrogate.png need it)
python final.py --method ga         # retrain on train+val for best_epoch epochs, test F1 (only test access)
python final.py --method bo
python validate/t1_roulette.py
python validate/t2_crossover_age.py
python validate/t3_ga_synthetic.py
python validate/t4_bo_synthetic.py
python validate/t6_seed_noise.py
python validate/t7_gp_vs_grid.py
python validate/t8_convergence.py
python plots.py                     # ga_fitness.png, ga_final_train_f1.png, bo_final_train_f1.png
python extra_plots.py               # ga_lineage.png, bo_surrogate.png
```

Selection uses validation F1 only. Test F1 is computed after both choices are fixed and is never
fed back. Every black-box result is cached in `runs/cache.jsonl`, keyed by
(B, act, seed, lr, patience, min_epochs, max_epochs). GA, BO and the tests share the cache, so a
repeated configuration is never trained twice.

Black box: SGD, lr 0.05, seed 0, stratified 80/20 split (`runs/split.npz`). It stops when val F1
has not improved by more than 1e-3 for 10 epochs, but not before epoch 50 and at most at epoch 200.
The value is the best-epoch val F1. NaN/inf loss gives the value 0.

## Validation tests

Each test prints one result line (PASS, FAIL, or INCONCLUSIVE when its condition ranged over an empty
set), writes a figure or table to `results/` and records the result in `results/summary.json`. Each
test takes `--quick`. Quick mode uses the smoke settings and checks that the code runs; its results are
not evidence.

| test | checks | how it validates |
|---|---|---|
| T1 | roulette selection | chi2 of 1e5 draws vs p_i on the real gen-0 fitness and on all-equal fitness (p > 0.01); selection pressure per generation plotted against its mu/k bound, no threshold |
| T2 | crossover and age-based survival | every child equals its parents' prefix/suffix at the logged cut; cuts uniform on 1..10 (chi2); population size mu; every lifetime exactly mu/lam generations (0 violations) |
| T3 | GA behaviour | same GA on a synthetic landscape with known optimum, 200 seeds: mean improves, last-gen best near f*, windowed beats raw roulette |
| T4 | BO behaviour | same BO on the synthetic landscape, 20 seeds: best >= 0.99 f* in >= 90% of seeds |
| T5 | landscape reference | 7 B x 3 activations with real training: best B <= 128 per activation; sigmoid lowest at B = 1024 |
| T6 | seed noise | choices retrained with seeds 1..5: pooled std < 0.01, winner's curse <= 2 sigma, GA and BO within 2 sigma of the grid max |
| T7 | BO surrogate | GP refit on all BO probes predicts the T5 grid: Spearman rho >= 0.6, >= 70% inside +-2 sd; kernel length scale and cross-activation correlation reported |
| T8 | stopping rule | default stop vs a long run (patience 50, max 1000): \|delta F1\| <= 0.005 for every converged config |

## Expected runtimes

Measured from smoke runs only (3 epochs, CPU, a Windows laptop): about 0.22-0.30 s per epoch at B = 16
and 0.02 s per epoch at B = 1024. The first call in a process is slower (0.47-0.57 s per epoch at B = 16).
Each full black-box call trains for 50 to 200 epochs, so only bounds can be given before the full run.
The lower bound assumes every call stops at epoch 50 at 0.02 s per epoch. The upper bound assumes every
call runs 200 epochs at 0.30 s per epoch. Cache hits make both smaller.

| command | lower bound | upper bound |
|---|---|---|
| run_ga.py (<= 72 trainings) | 1 min | 72 min |
| run_bo.py (<= 30 trainings) | 0.5 min | 30 min |
| t5_grid.py (<= 21 trainings) | 0.5 min | 21 min |
| final.py, each (<= 200 epochs on train+val) | seconds | 1.5 min |
| t6_seed_noise.py (15 trainings) | 0.5 min | 15 min |
| t8_convergence.py (4 long runs, <= 1000 epochs) | seconds | 20 min |
| t1, t2, t3, t7, plots | seconds | seconds |
| t4_bo_synthetic.py (20 BO runs; quick 5 runs took 11 s) | about 45 s | about 45 s |

## Clean smoke outputs

Run this before the full run. It removes all generated results and runs but keeps `runs/split.npz` and
`data/`.

PowerShell:
```
Remove-Item -Force results\selected.json, results\bo_progress.txt, results\summary.json, results\t5_grid.json -ErrorAction Ignore; Remove-Item -Force results\*.png, results\*.md; Remove-Item -Recurse -Force runs\ga, runs\bo, runs\cache.jsonl -ErrorAction Ignore
```

bash:
```
rm -f results/selected.json results/bo_progress.txt results/summary.json results/t5_grid.json results/*.png results/*.md && rm -rf runs/ga runs/bo runs/cache.jsonl
```

## Layout

```
prepare_data.py   object .npy -> numeric arrays (static pickle scan + allow-list unpickler)
automl/           data, model, train, blackbox (cached f), ga, bo
run_ga.py, run_bo.py, final.py, plots.py, extra_plots.py
validate/         t1..t8 and common.py
results/          figures, tables, selected.json, summary.json, bo_progress.txt
```
