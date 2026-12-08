# IEMS 469 — Assignment 4 Report

**Name:** Jianing Chen  
**GitHub username:** jianingchenNU  
**Repository:** mlds_assignment4_Jianing  
**Link:** <https://github.com/jianingchenNU/mlds_assignment4_Jianing>

---

## 1. Setup and how to run

Canvas provides the Assignment 3 data as object-dtype per-client pickles. `prepare_data.py` lists every class reference in the pickle stream without executing it, then loads the files with an unpickler that accepts only numpy arrays, dtypes, scalars, dicts and lists. It pools the 100 clients, keeps labels 0 to 9 and writes numeric arrays: 9517 training and 1049 test images. All later code loads these with `allow_pickle=False`. The images have a white background: 88% of input pixels are exactly 1 (log: share 0.8795, mean pixel 0.9610). They are inverted with x = 1 − x (mean 0.0390 after), the same for train, validation and test.

Model: MLP 784-128-10 with one hidden layer whose activation is tuned. Training: plain SGD, lr 0.05, cross-entropy, batch size B, reshuffled each epoch, last partial batch kept. Split: stratified 80/20 of the training file (7613 train, 1904 validation), seed 0, saved once and shared by GA, BO and all tests. Metric: macro-F1 with the fixed label set 0 to 9 and zero_division = 0, so an unpredicted class counts as 0.

Black box f(B, act): the best validation F1 over epochs. Training stops when validation F1 has not improved by more than 1e-3 for 10 epochs, but not before epoch 50 and not after epoch 200. Every search call uses seed 0, so f is deterministic and every result is cached; GA, BO and the tests share the cache. Only `final.py` loads test data, once per method (asserted). Commands, in order (details in README):

```
python -I prepare_data.py data data
python run_ga.py
python run_bo.py
python validate/t5_grid.py
python final.py --method ga
python final.py --method bo
python validate/t1_roulette.py
python validate/t2_crossover_age.py
python validate/t3_ga_synthetic.py
python validate/t4_bo_synthetic.py
python validate/t6_seed_noise.py
python validate/t7_gp_vs_grid.py
python validate/t8_convergence.py
python plots.py
python extra_plots.py
```

## 2. Part 1: Genetic Algorithm

### 2.1 Implementation

A genome has 11 loci: 10 bits for B (most significant first, v in 0..1023, B = 16 + round(v · 1008 / 1023)) and one categorical locus for the activation (0 relu, 1 sigmoid, 2 tanh). Every genome is valid. Parents are chosen by roulette wheel on windowed fitness f′ = f − min f + 1e-3 · (max f − min f); equal fitnesses give uniform selection. One-point crossover is applied with p_c = 0.9 and a cut uniform in 1..10. Mutation flips each bit with p_m = 1/11 and redraws the activation among the other two values with the same probability. Survivor selection is age-based: μ = 12, λ = 4 children per generation, all ages +1, the 4 oldest are removed, gen-0 ties are broken by a seeded random order. Every individual lives 3 generations and there is no elitism. G = 15 generations gives 72 black-box calls; the cache reduced them to 50 unique trainings.

### 2.2 Results

<div class="row">
<figure><img src="../results/ga_fitness.png"><figcaption>Figure 1. Average and highest population fitness per generation.</figcaption></figure>
<figure><img src="../results/ga_final_train_f1.png"><figcaption>Figure 2. Training F1 per epoch, final retrain of (173, relu) on train + validation.</figcaption></figure>
</div>

The population mean rises from 0.8333 at generation 0 to 0.8994 at generation 15. The maximum drops from 0.9129 to 0.9087 at generation 1: the two best gen-0 members, (180, relu) 0.9129 and (174, relu) 0.9128, were removed by age and no child of generation 1 scored above 0.8904. The best individual of the last generation is **B = 173, relu, validation F1 0.9248**. It was born in generation 14 and is also the best individual of the whole run.

The final model is retrained on all 9517 training images for 117 epochs (the best epoch of its search run) with the same seed and lr. Training F1 rises from 0.4422 to 0.9623. It drops in 41 of 116 epoch-to-epoch steps, by up to 0.1484 at epoch 108, while the mean training loss keeps falling: with lr 0.05 and no decay, the last steps of an epoch can move the decision boundary for many training points. **Test F1 = 0.9435.**

### 2.3 Non-standard plot

<figure class="full"><img src="../results/ga_lineage.png"><figcaption>Figure 3. GA lineage: one bar per individual from birth to removal; y = B, color = activation, shade = fitness.</figcaption></figure>

<figure class="single"><img src="../results/t1_pressure.png"><figcaption>Figure 4. Selection pressure s = μ · max p per generation, raw and windowed, with the bound μ/k.</figcaption></figure>

Figure 3 shows the age-based turnover (every bar after generation 0 spans 3 generations; copies of the same B are stacked) and where the population concentrates: the last generation has 9 relu, 2 tanh and 1 sigmoid member with B from 172 to 991, and no B below 97 was sampled in any generation.

### 2.4 Edge cases

| Case | Handling | Evidence |
|---|---|---|
| B encoding | 10-bit linear code, no invalid genomes | 1024 codes → 1009 values in [16, 1024], 1 or 2 codes per B (T2) |
| Activation locus | categorical; mutation redraws among the other two | 0 decode violations over 60 children (T2) |
| Duplicate genomes | deterministic black box, disk cache | 72 calls, 50 unique trainings |
| Fitness crowding near 1 | windowed roulette | raw s 1.018 to 1.096, windowed 1.175 to 2.477 (T1) |
| All-equal fitness | uniform selection | χ² p = 0.322 windowed, 0.795 raw (T1b) |
| Gen-0 age ties | seeded random removal order | 0 gen-0 lifetime violations, 4 removed per generation (T2) |
| Best individual dies | report the best of the last generation | gen-0 best 0.9129 removed at generation 1 |
| Non-convergence | flag converged = False, keep the value | 9 of 50 GA trainings stopped at epoch 200 |
| Flat start | min_epochs = 50 | (948, sigmoid) still stopped at epoch 54 with 0.4211 (best epoch 44); in T5 (1024, sigmoid) reaches 0.7940 only at best epoch 198 of the 200-epoch cap. min_epochs reduces but does not remove early stops on a flat start |
| Divergence | NaN/inf loss → value 0 | 0 diverged runs |
| Final retrain without validation | train for the search run's best_epoch | 117 epochs, n = 9517 |
| Test isolation | `load_test()` only from `final.py`, asserted | test loads = 1 |

### 2.5 Tests

| Test | Prediction | Measured | Pass | Command |
|---|---|---|---|---|
| T1 roulette | (a) draws on gen-0 fitness match p_i, (b) all-equal → uniform: χ² p > 0.01 | (a) p = 0.102; (b) p = 0.322 windowed, 0.795 raw | PASS | `python validate/t1_roulette.py` |
| T2 crossover, age | 0 violations; cut χ² p > 0.01 | 0 violations (60 children, 16 generations, lifetime 3); p = 0.647 | PASS | `python validate/t2_crossover_age.py` |
| T3 GA on f_syn, 200 seeds | (a) mean gen 15 > gen 0 in ≥ 95%; (b) last-gen best ≥ 0.95 f* in ≥ 75%; (c) windowed final mean > raw | (a) 99.5% (raw 99.0%); (b) 86.0% (raw 72.0%); (c) 0.7525 vs 0.6902; random search 72 draws: 100.0% | PASS | `python validate/t3_ga_synthetic.py` |

T1(c) has no threshold (fixed before the full run). Raw s ranges from 1.018 to 1.096, so roulette on raw F1 is close to uniform selection; the windowed median is 1.413 (Figure 4).

## 3. Part 2: Bayesian Optimization

### 3.1 Implementation

`bayes_opt` 3.4.0 with typed bounds {"B": (16, 1024, int), "act": ("relu", "sigmoid", "tanh")}, random_state 0, init_points 5 and n_iter 25. Everything else is the package default: UCB acquisition with κ = 2.576 and a GP with a Matérn 5/2 kernel on [B, one-hot activation]. `allow_duplicate_points=True` lets the acquisition propose a point already probed after rounding; the cache would answer it without training. The real run had 0 duplicates; on f_syn (T4) there were 0 to 4 per run.

### 3.2 Progress output and result

```
UserWarning: Non-float parameters are experimental and may not work as expected. Exercise caution when using them and please report any issues you encounter.
|   iter    |  target   |     B     |    act    |
-------------------------------------------------
| 1         | 0.8325101 | 700       | sigmoid   |
| 2         | 0.8845378 | 208       | sigmoid   |
| 3         | 0.8326368 | 739       | sigmoid   |
| 4         | 0.8978726 | 770       | relu      |
| 5         | 0.8836509 | 615       | tanh      |
| 6         | 0.8703735 | 770       | tanh      |
| 7         | 0.8978726 | 771       | relu      |
| 8         | 0.8978726 | 775       | relu      |
| 9         | 0.8223914 | 778       | sigmoid   |
| 10        | 0.8217874 | 773       | sigmoid   |
| 11        | 0.8978726 | 776       | relu      |
| 12        | 0.8978726 | 768       | relu      |
| 13        | 0.8217874 | 767       | sigmoid   |
| 14        | 0.8978726 | 769       | relu      |
| 15        | 0.8865541 | 210       | sigmoid   |
| 16        | 0.9086045 | 212       | relu      |
| 17        | 0.8923989 | 212       | tanh      |
| 18        | 0.9117128 | 214       | relu      |
| 19        | 0.8827902 | 213       | sigmoid   |
| 20        | 0.9102343 | 216       | relu      |
| 21        | 0.8955864 | 215       | tanh      |
| 22        | 0.8860198 | 218       | sigmoid   |
| 23        | 0.8841108 | 611       | tanh      |
| 24        | 0.8840880 | 607       | tanh      |
| 25        | 0.8728591 | 216       | sigmoid   |
| 26        | 0.9107343 | 220       | relu      |
| 27        | 0.8923500 | 221       | tanh      |
| 28        | 0.9111410 | 222       | relu      |
| 29        | 0.9117387 | 224       | relu      |
| 30        | 0.8723925 | 223       | sigmoid   |
=================================================
```

The final hyperparameters are **B = 224, relu, validation F1 0.9117** (probe 29; probe 18, (214, relu), scored 0.9117128, lower in the 7th digit). Retrained on train + validation for 93 epochs, training F1 rises from 0.4782 to 0.9426, with drops of at most 0.0018. **Test F1 = 0.9324.**

<figure class="single"><img src="../results/bo_final_train_f1.png"><figcaption>Figure 5. Training F1 per epoch, final retrain of (224, relu).</figcaption></figure>

<figure class="full"><img src="../results/bo_surrogate.png"><figcaption>Figure 6. GP refit on all 30 probes: mean ± 2 sd per activation, probes numbered, T5 grid as ×.</figcaption></figure>

### 3.3 Non-standard plot

Figure 6 shows the package's GP refit on all 30 probes. Away from the probes it returns the same flat mean and band for every activation and every B; it bends only within a few units of B of a probe. The T5 grid crosses (measured separately) rise toward small B for all three activations and lie above the band there. The GP has no information at small B because no probe was below B = 208. For B from 762 to 845 the 7613 training images give 10 batches per epoch, and with the same seed and shuffle order the batches nearly coincide, so B = 768 to 776 train almost the same model.

### 3.4 Edge cases

| Case | Handling | Evidence |
|---|---|---|
| Integer B, categorical activation | typed bounds | all 30 probes integer B and a valid activation; package warning kept in the progress output |
| Repeated points after rounding | `allow_duplicate_points=True` plus cache | 0 duplicates in the real run; 0 to 4 per run on f_syn, 42 in 20 runs (T4) |
| Flat region near B = 770 | values reported as measured | 6 relu probes at B 768 to 776 return the same F1 to 7 digits, 0.8978726 |
| Non-convergence | flag converged = False | 11 of 30 BO trainings stopped at epoch 200 |
| Divergence | NaN/inf loss → value 0 | 0 diverged runs |
| GA and BO choose the same configuration | `final.py` checks and states it | not triggered: (173, relu) vs (224, relu) |
| Test isolation | `load_test()` only from `final.py`, asserted | test loads = 1 |

### 3.5 Tests

| Test | Prediction | Measured | Pass | Command |
|---|---|---|---|---|
| T4 BO on f_syn, 20 seeds | best ≥ 0.99 f* in ≥ 90% of seeds | 100% (min 0.9700); random search 30 draws: 25.8% (analytic) | PASS | `python validate/t4_bo_synthetic.py` |
| T7 GP vs T5 grid | Spearman ρ ≥ 0.6; ≥ 70% of grid points inside mean ± 2 sd | ρ undefined (constant GP mean); 62% inside; length scale 1.402; activation correlation 0.5190 | FAIL | `python validate/t7_gp_vs_grid.py` |

T7 fails. The fitted length scale is 1.402, close to √2, the one-hot distance between two activations. B enters the kernel unscaled (16 to 1024), so two points a few units of B apart are almost uncorrelated, the GP mean returns to the same prior value at all 21 grid points and ρ is undefined. Coverage is 62%. The probes are clustered: 10 in B 767 to 778, 15 in B 207 to 224, 5 elsewhere, none below 208. The kernel concern was written into the T7 docstring before the full run; the thresholds were not changed.

## 4. Shared validation

| Test | Prediction | Measured | Pass | Command |
|---|---|---|---|---|
| T5 grid, 7 B × 3 activations | (a) best grid B ≤ 128 for each activation; (b) sigmoid lowest at B = 1024 | (a) best B = 16 for all three; (b) sigmoid 0.7940, relu 0.8726, tanh 0.8725 | PASS | `python validate/t5_grid.py` |
| T6 seed noise, seeds 1 to 5 | (a) σ < 0.01; (b) seed-0 F1 − seed mean ≤ 2σ; (c) GA, BO ≥ grid max − 2σ | (a) σ = 0.0048; (b) GA +0.0110, BO +0.0006 vs 0.0096; (c) GA 0.9248, BO 0.9117 vs 0.9457 | FAIL | `python validate/t6_seed_noise.py` |
| T8 stopping rule | \|ΔF1\| ≤ 0.005 for every converged config (long run: patience 50, max 1000) | (16, relu) +0.0021; (1024, relu) +0.0387; (173, relu) +0.0255; not converged: (1024, sigmoid) +0.0917 | FAIL | `python validate/t8_convergence.py` |

| B | relu | sigmoid | tanh |
|---|---|---|---|
| 16 | 0.9553 | 0.9412 | 0.9513 |
| 32 | 0.9475 | 0.9016 | 0.9473 |
| 64 | 0.9430 | 0.8930 | 0.9447 |
| 128 | 0.9295 | 0.8920 | 0.8939 |
| 256 | 0.9103 | 0.8617 | 0.8845 |
| 512 | 0.9085 | 0.8500 | 0.8841 |
| 1024 | 0.8726 | 0.7940 | 0.8725 |

T5 (table above, validation F1): for relu, F1 decreases monotonically with B, and B = 16 is best for all three activations. 2 of 21 grid runs stopped at epoch 200.

T6(b) fails for the GA: its seed-0 value is 0.0110 above its mean over seeds 1 to 5, more than 2σ = 0.0096. The GA reports the maximum of 50 noisy evaluations, so its value is biased upward; BO's excess is 0.0006. T6(c) fails: the GA choice is 0.0305 and the BO choice 0.0436 below the grid best, (16, relu) 0.9553. Neither search sampled that region. The GA's smallest B was 97; with the linear code, B < 100 has 85 of 1024 codes (8.3%). BO's smallest B was 208. On fresh seeds the GA and BO choices differ by 0.0027, less than 2σ.

T8 fails: two configurations marked converged still gained 0.0387 (1024, relu) and 0.0255 (173, relu) under the long run. Patience 10 with a 1e-3 threshold works as a training budget, not as a test of convergence. Under the long run (173, relu) reaches 0.9503, still below (16, relu) at 0.9574.

## 5. GA vs BO

| | GA | BO |
|---|---|---|
| Chosen (B, activation) | (173, relu) | (224, relu) |
| Validation F1, search (seed 0) | 0.9248 | 0.9117 |
| Mean validation F1, seeds 1 to 5 | 0.9139 | 0.9112 |
| Test F1 | 0.9435 | 0.9324 |
| Black-box calls / unique trainings | 72 / 50 | 30 / 30 |
| Final retrain epochs | 117 | 93 |

- Both methods chose relu with B between 173 and 224. On fresh seeds the two choices differ by 0.0027 (T6), less than 2σ = 0.0096, so the 0.0111 test-F1 gap is not evidence that one configuration is better.
- GA, pro: it needs no model of the landscape. On f_syn its last-generation best reached 0.95 f* in 86.0% of 200 seeds with windowed roulette (T3). Con: raw roulette on F1 gives almost no selection pressure (raw s ≤ 1.096, T1), and the reported value is the maximum of noisy evaluations (+0.0110 winner's curse, T6).
- BO, pro: 30 trainings instead of 50. On f_syn it found 0.99 f* in 100% of 20 seeds, against 25.8% for 30 random draws (T4). Con: with package defaults the surrogate does not generalize between probes on the real data (length scale 1.402, ρ undefined, 62% coverage, T7). BO spent 10 probes in B 767 to 778 and 15 in B 207 to 224.
- Both missed the best region: the T5 grid best (16, relu) 0.9553 is 0.0305 above the GA choice and 0.0436 above the BO choice (T6c). Neither search sampled B below 97.
- The synthetic landscape is easy: 72 random draws reached 0.95 f* in 100.0% of seeds (T3), so T3 and T4 show that the code works, not that the methods beat random search.

## 6. Given 3 more months

- Search log2(B) in both methods, so B from 16 to 100 gets about the same share of the search space as B from 160 to 1024.
- Give the BO kernel a scaled B input and separate length scales per dimension, or fit one GP per activation, and check it with T7.
- Use the mean over 3 or more seeds as fitness to remove the winner's curse seen in T6(b).
- Validate the stopping rule on more configurations, or compare configurations at a fixed epoch budget, since T8 found gains of up to 0.0387 after "convergence".
- Repeat GA and BO with 20 or more seeds each on the real black box and compare the distributions of chosen configurations and test F1.
