 An AI-Based Analysis of Central Bank Climate Discourse


## Pipeline

```bash
cd code
python preprocess.py            # 1. corpus, institution mapping, sentence split, six-frame climate lexicon
python build_dataset.py         # 2. bank x quarter multi-view temporal heterogeneous graph + targets + rolling-origin folds
python analysis_descriptive.py  # 3. Figs 3-7, corpus table, NMF narratives, peer-diffusion panel regressions
python run_benchmarks.py        # 4a. optimiser benchmark (Table 8)
python run_hpo.py "OLC-ChOA (proposed)" 24   # 4b. HPO (repeat for "ChOA", "PSO", "GWO", "Random search")
python run_main.py main         # 5a. 13 baselines + TERRA-Net, rolling-origin, DM tests, bootstrap CIs
python run_main.py ablation     # 5b. ablation
python run_main.py sensitivity  # 5c. sensitivity (k, L)
python run_main.py hpotest      # 5d. test performance of each optimiser's configuration
python run_main.py interpret    # 5e. attention read-outs and permutation importance
python make_result_figures.py   # 6. Figs 8-11
python collect_results.py       # 7. gathers every number for the manuscript
cd ../paper && node build_paper.js   # 8. builds the .docx (requires the npm package "docx")
```

Key modules: `autograd.py` (reverse-mode automatic differentiation on NumPy, gradient-checked), `models.py`
(TERRA-Net: TAA + CVAF + FH-RGAT + multi-task heads; MLP, GRU, T-GCN, GCN, GAT, GATv2, HAN, Transformer baselines;
all ablation switches), `train.py` (training, metrics), `harness.py` (rolling-origin evaluation, deep ensembles),
`optimizers.py` (Random search, PSO, GWO, ChOA and the proposed OLC-ChOA; benchmark functions),
`baselines_ml.py` (persistence, trailing mean, ridge/logit, random forest, histogram GBM).

Software used: Python 3.13, NumPy 2.5, pandas 3.0, scikit-learn 1.9, SciPy 1.18, networkx 3.7, matplotlib 3.11; Node 22 with docx for the manuscript. Runs on a CPU (about 3–4 core-hours for all experiments).

## Notes on honesty of results

All results are produced by the code in this folder on the real BIS data; nothing is simulated. The proposed
TERRA-Net is significantly better than naive benchmarks and has the lowest MAE, but it is statistically tied with
random forests and graph-attention baselines on RMSE and is not the best model for the intensification task —
this is reported in full in the paper.
