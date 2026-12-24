# Benchmarking SAG, SAGA, L-BFGS, and LIBLINEAR for Logistic Regression on Cancer Clinical Trial Eligibility Criteria

Code, per-run results, and the files behind every table and figure of the manuscript

> T. Raflesia, Jasmir, Fachruddin, S. Abadi, and D. Toresa, "Benchmarking Stochastic Average Gradient, SAGA, Limited-Memory Broyden–Fletcher–Goldfarb–Shanno, and LIBLINEAR: Logistic Regression on Cancer Clinical Trial Eligibility Criteria," *Jurnal Teknik Informatika (JUTIF)*, under review.

The study compares four scikit-learn 1.6.1 solvers for L2-regularized logistic regression on one million cancer clinical trial eligibility statements (539,214 TF-IDF features, 99.993% sparse). The solvers are `sag`, `saga`, `lbfgs`, and `liblinear`. Each configuration was run on a single thread with five repeats, at C ∈ {5, 50, 60}, with float64 and float32 input. Training time is reported together with the relative objective gap to a reference optimum.

---

## Directory map

```
Research-Paper-Jutif-Benchmarking-Solvers/
├── README.md
├── LICENSE
├── requirements.txt
│
├── notebook/
│   └── Paper2_Solver_Selection_Round2.ipynb    # the complete pipeline (Google Colab)
│
├── results/
│   ├── results.jsonl                # one JSON record per fit (main + supplementary runs)
│   ├── DATA_STATS.json              # corpus and matrix statistics, data-file SHA-256, TF-IDF settings
│   ├── ENV.json                     # Python and library versions, CPU, RAM of the run
│   ├── RUN_MANIFEST.json            # list of produced files
│   └── supplementary_tables.xlsx    # all supplementary tables in one workbook
│
├── tables/                          # every table as CSV; *_publication = rounded as printed,
│   │                                #                     *_raw = unrounded values
│   ├── table4_main_publication.csv / table4_main_raw.csv
│   ├── table5_objective_publication.csv / table5_objective_raw.csv
│   ├── F_star.csv                   # reference optimum F* per C
│   ├── main_bootstrap_ci.csv        # bootstrap 95% intervals of F1 differences (main split)
│   ├── main_mcnemar.csv             # exact McNemar tests (main split)
│   ├── STATS_tests.csv              # p̂ and Holm-adjusted exact Mann-Whitney tests
│   ├── default_step_sizes.csv       # automatic step sizes of SAG and SAGA
│   ├── S_tol_ladder_*.csv           # L-BFGS tolerance ladder and reference fits
│   ├── S_uncapped_*.csv             # L-BFGS and liblinear with iteration limit 10^6
│   ├── S_dtype_check.csv            # float32 vs float64 coefficient check
│   ├── S_traj_float64_*.csv         # SAG/SAGA float64 continuation (seed 42)
│   ├── S_traj_float64_seeds_*.csv   # SAG/SAGA float64 continuation (five seeds)
│   ├── S_traj_float32_seeds_*.csv   # SAG/SAGA float32 continuation (three seeds)
│   ├── S_traj_float32_uncapped_*.csv
│   ├── S_step_diag_*.csv            # step-size diagnostic at C = 50
│   ├── S_preprocessing_f1_*.csv     # preprocessing comparison
│   ├── S_dedup_*.csv                # DA / DB / DC deduplication variants
│   ├── S_leakage_seen_unseen_*.csv  # test records seen / not seen in training
│   ├── S_group_split_*.csv          # split grouped by criterion text (+ bootstrap CI, McNemar)
│   ├── S_c_sweep_*.csv              # regularization grid on a validation split
│   ├── S_memory_*.csv               # peak memory
│   └── S_threads_*.csv              # one vs two threads
│
├── trajectories/                    # objective at each checkpoint of the continuation runs
│   ├── TRAJ64_float64_<solver>_C<C>_s<seed>.csv
│   ├── TRAJ32_float32_<solver>_C<C>_s<seed>.csv
│   └── STEPDIAG_<precision>_<solver>_C50_x<step factor>.csv
│
├── predictions/                     # test-set predictions (.npy), basis of the McNemar tests
│   ├── MAIN_<precision>_<solver>_C<C>_r<repeat>.npy
│   ├── GROUP_<precision>_<solver>_C<C>.npy
│   └── REF_float64_lbfgs_C<C>.npy   # predictions of the reference fits
│
└── figures/
    ├── figure1_research_flow.png / .drawio / .py   # Figure 1
    ├── fig_objective_vs_time.png / .pdf            # Figure 2
    └── fig_training_time, fig_iterations, fig_f1_bootstrap_ci, fig_peak_memory (.png/.pdf)
                                                    # additional figures, not in the manuscript
```

Files ending in `_publication.csv` hold the values rounded as printed in the manuscript. Files ending in `_raw.csv` hold the same values without rounding.

---

## Where each table and figure comes from

| Manuscript | File(s) | Notebook section |
|---|---|---|
| Table 1–3 | — (literature and method description) | — |
| Table 4 | `tables/table4_main_*.csv` | 7. Evaluation |
| Table 5 | `tables/table5_objective_*.csv`, `tables/F_star.csv` | 7. Evaluation |
| Table 6 | `tables/S_preprocessing_f1_*`, `S_dedup_*`, `S_group_split_*`, `S_leakage_seen_unseen_*` | 8. Supplementary analyses |
| Table 7 | `tables/STATS_tests.csv` | 9. Statistical tests |
| Table 8 | `tables/S_tol_ladder_*.csv` (+ main rows of Table 4) | 8. Supplementary analyses |
| Table 9 | `tables/S_traj_float64_seeds_*.csv`, `trajectories/TRAJ64_*` | 8. Supplementary analyses |
| Table 10 | `tables/S_uncapped_*.csv` | 8. Supplementary analyses |
| Precision check (Section 3.6) | `tables/S_dtype_check.csv` | 8. Supplementary analyses |
| Table 11 | `tables/S_traj_float32_seeds_*.csv`, `trajectories/TRAJ32_*` | 8. Supplementary analyses |
| Step-size diagnostic (Section 3.6) | `tables/S_step_diag_*.csv`, `trajectories/STEPDIAG_*` | 8. Supplementary analyses |
| Table 12 | `tables/S_c_sweep_*.csv` | 8. Supplementary analyses |
| Table 13 | `tables/S_memory_*.csv` | 8. Supplementary analyses |
| Table 14 | `tables/S_threads_*.csv` | 8. Supplementary analyses |
| Bootstrap CI and McNemar (Section 3.1) | `tables/main_bootstrap_ci.csv`, `tables/main_mcnemar.csv`, `predictions/MAIN_*` | 7. Evaluation |
| Grouped split tests (Section 3.3) | `tables/S_group_split_bootstrap_ci.csv`, `S_group_split_mcnemar.csv`, `predictions/GROUP_*` | 8. Supplementary analyses |
| Figure 1 | `figures/figure1_research_flow.*` | — (drawn separately) |
| Figure 2 | `figures/fig_objective_vs_time.*` | 10. Figures and run manifest |
| Corpus statistics (Sections 2.1, 2.3) | `results/DATA_STATS.json` | 2. Data acquisition, 5. Feature engineering |
| Environment (Sections 2.8, 3) | `results/ENV.json` | 1. Setup |

---

## Data

The dataset is **not** redistributed here. Download `labeledEligibilitySample1000000.csv` (the 1,000,000-statement subsample) from Kaggle:

- https://www.kaggle.com/datasets/auriml/eligibilityforcancerclinicaltrials (licence CC BY-NC-SA 4.0)
- Original corpus: A. Bustos and A. Pertusa, "Learning eligibility in cancer clinical trials using deep neural networks," *Applied Sciences*, vol. 8, no. 7, p. 1206, 2018, doi: 10.3390/app8071206.

The file used has SHA-256 `75e78865d61bff4067ee1ddc49f7752e432b177d993b714bdd33a908c775004a`. The notebook computes this hash and stores it in `results/DATA_STATS.json`.

---

## How to run

1. Open `notebook/Paper2_Solver_Selection_Round2.ipynb` in Google Colab (CPU runtime).
2. Put the data file in your Google Drive. In section **0. Configuration**, set `DRIVE_ROOT`, `DATA_FILE`, and `OUT_DIR` to your own paths.
3. Run the sections in order:

| Section | Purpose |
|---|---|
| 0. Configuration | Sets the thread limit (all `*_NUM_THREADS = 1`), C grid, tolerance, iteration limit, repeats, and supplementary switches |
| 1. Setup | Imports libraries, enforces one thread with `threadpoolctl`, writes `ENV.json`, and opens the result store (`results.jsonl`) |
| 2. Data acquisition | Loads the data and computes `DATA_STATS.json` |
| 3. Preprocessing | Cleans the text (placeholder tokens; NLTK stop words without negations and connectives) |
| 4. Data partitioning | Stratified 95:5 hold-out split, seed 42 |
| 5. Feature engineering | TF-IDF (1,2)-grams fitted on the training records only; float64 and float32 matrices |
| 6. Solver benchmark | 4 solvers × 2 precisions × 3 C × 5 repeats = 120 fits |
| 7. Evaluation | Tables 4 and 5, F*, bootstrap intervals, McNemar tests |
| 8. Supplementary analyses | Each block can be switched off in `RUN` (section 0) |
| 9. Statistical tests | p̂ and Holm-adjusted exact Mann-Whitney tests |
| 10. Figures and run manifest | Figures and `RUN_MANIFEST.json` |

Every completed fit is stored under a unique key in `results.jsonl`. An interrupted Colab session therefore resumes without refitting completed configurations. The full run, including the float32 continuation runs, spans several Colab sessions.

### Environment of the reported run
Taken from `results/ENV.json`: Python 3.13.18, scikit-learn 1.6.1, NumPy 2.4.6, SciPy 1.16.3, pandas 2.2.3, on a Google Colab VM with an Intel Xeon CPU at 2.20 GHz, two cores (one thread used unless stated), and 13.61 GB RAM.

The float32 findings depend on scikit-learn 1.6.1, in which the SAG/SAGA scale factor is held in the input precision (`sklearn/linear_model/_sag_fast.pyx.tp`). Other versions may behave differently.

---

## Notes

- Timing values depend on the machine and session. The float64 fits ran in one session. The float32 fits span several sessions, and their times are reported descriptively only (manuscript, Section 3.4).
- `cache/` and `state/` folders created by the notebook (TF-IDF matrices of about 0.7 GB and internal checkpoints) are not included. They are regenerated when the notebook runs.

## Licence

Code: MIT (see `LICENSE`). Result files: CC BY 4.0. The dataset keeps its original licence (CC BY-NC-SA 4.0) and is not included.

## Contact

Tristianto Raflesia — tristiantoraflesia@gmail.com
