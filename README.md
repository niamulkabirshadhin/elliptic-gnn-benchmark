# Fair and reproducible comparison of GNNs on balanced and imbalanced data for AML (Elliptic dataset)

Code and results for the paper *A Fair and Reproducible Comparison of Graph Neural Networks on Balanced and Imbalanced Data for Anti-Money Laundering on the Elliptic Dataset* (Md. Niamul Kabir Shadin, Daffodil International University).

The experiments compare a Random Forest with a GCN, GAT and GraphSAGE on the Elliptic Bitcoin dataset under a **temporal split** (time steps 1-34 for training, 35-49 for testing) and report **illicit-class** precision, recall, F1 and PR-AUC.

## What is in this repository

| Path | Content |
|---|---|
| `notebooks/elliptic_full_experiment.ipynb` | Main experiment: five training regimes, four models, five seeds, and the temporal-versus-random split check. Writes `results_all_runs.csv`, `run_config.json` and three LaTeX tables. |
| `notebooks/elliptic_step5_gnnexplainer.ipynb` | Trains one GCN (class-weighted loss) and explains one correctly detected, one missed and one falsely flagged illicit node with GNNExplainer. |
| `results/results_all_runs.csv` | Raw results of the final run used in the paper (100 rows). |
| `figures/` | The three GNNExplainer figures used in the paper. |

## Training regimes

| ID | Training set | Loss |
|---|---|---|
| R1 | original (imbalanced) | cross-entropy |
| R2 | original (imbalanced) | class-weighted cross-entropy |
| R3 | original (imbalanced) | focal loss (gamma = 2) with class weights |
| R4 | undersampled | cross-entropy |
| R5 | oversampled | cross-entropy |

Resampling is applied to the training nodes only. The test set always keeps its natural class ratio.

## How to run (Google Colab)

1. Open [colab.research.google.com](https://colab.research.google.com) and choose **File > Upload notebook**.
2. Upload `notebooks/elliptic_full_experiment.ipynb`.
3. Choose **Runtime > Change runtime type > GPU**.
4. Run the cells from top to bottom. To test quickly, set `SEEDS = [0]` in the settings cell first, then use `SEEDS = [0, 1, 2, 3, 4]` for the full run.
5. The last cell downloads `results_all_runs.csv`, `run_config.json` and the three `.tex` tables.

The Elliptic dataset is **not** stored in this repository. PyTorch Geometric downloads it automatically (`torch_geometric.datasets.EllipticBitcoinDataset`).

## Columns of `results_all_runs.csv`

`experiment`, `setting`, `model`, `loss`, `seed`, `precision`, `recall`, `f1`, `pr_auc`, `accuracy`, `weighted_f1`, `epochs_run`.
Precision, recall, F1 and PR-AUC refer to the illicit class. `setting` is `imbalanced`, `under`, `over` (training regimes) or `random` (random-split check).

## Reproducibility notes

- Seeds 0-4 are fixed, but GPU operations in PyTorch Geometric are not bit-for-bit deterministic, so single runs can differ slightly between executions.
- GNNs are trained on the full graph (transductive), so test-period connections are visible during training. See the limitations section of the paper.
- Hyperparameters are defaults and were not tuned. They are listed in `run_config.json` written by the notebook.

## Citation

`TODO: add the paper reference or DOI after publication.`

## License

MIT, see `LICENSE`.
