# Neighborhood methods and biopsy prediction

Both this comparison and `../label_prediction` predict separate biopsies, keeping
each biopsy's original outcome. Validation holds out a whole person (`PatientID`):
none of that person's biopsies or FOVs can enter training. Different biopsies from
one person may have different outcomes.

The main result is **correct biopsies / total biopsies in each group**. Each group
contributes 50% to balanced accuracy. For example, 8/10 responders and 3/5
non-responders give (80% + 60%)/2 = 70%, without discarding any biopsies.
AUC is also reported from held-out positive-group scores.

## Methods

| Method / loader | Author code used | Prepared output | Prediction input |
|---|---|---|---|
| Rules / `rules_ours.py` | Our rule results and shared `prediction_search.rule_table` | Existing rule CSVs | Mean rule lift over each biopsy's FOVs |
| Cell composition / `compare_predictions.py` | No neighborhood method | No preparation file | Cell-type fractions per biopsy |
| Squidpy / `run_squidpy_palla.py` | `spatial_neighbors`, `nhood_enrichment` | `squidpy_palla.csv`: pair z-scores per image | Pair scores averaged over each biopsy's FOVs |
| CellCharter / `run_cellcharter_varrone.py` | `remove_long_links`, `TRVAE`, `aggregate_neighbors`, `ClusterAutoK.fit/predict`; Scanpy scaling | `cellcharter_varrone.h5ad`: scaled markers and image graphs | Cell fractions in learned niches per biopsy |
| Cellular neighborhoods / `run_cellular_neighborhoods_schurch.py` | Authors' notebook recipe using nearest neighbors and MiniBatchKMeans | `cellular_neighborhoods_schurch.csv`: cell-type counts in each 10-cell window | Cell fractions in 10 learned neighborhoods per biopsy |
| CytoCommunity / `run_cytocommunity_hu.py` | Authors' sparse pooling and an adaptation of their supervised network | `cytocommunity_hu.csv`: biopsy scores; `cytocommunity_hu_cells.csv`: first-repeat regions | Native network: one-hot cell types and spatial graph edges |
| TrimNN: size-3 motifs / `run_trimnn_yu.py` | Authors' `csv2gml`, `patternlist`, and exact VF2 counter | `trimnn_yu.csv`: triangle counts per image | Rank scores for the 29 motifs most frequent in training images, averaged per biopsy |

Squidpy uses its default six-nearest-neighbor graph for these continuous coordinates.
Its edges need not be reciprocal, so A→B and B→A scores can differ and remain separate
features. Neighborhood enrichment returns z-scores against shuffled cell labels,
not per-pattern p-values or FDR-adjusted p-values.

CellCharter retains its proteomics pipeline: image-wise marker scaling,
10-dimensional trVAE, three neighbor layers, and stability-based selection among
2–15 niches. Its encoder and clustering learn from training people only. Clinical
outcomes are never supplied to these models. Projection uses the encoder's mean
in evaluation mode, avoiding random latent samples.

Schürch's authors provide a notebook rather than a package API. We follow its
10-cell counting and clustering recipe. CytoCommunity's tutorial loads demo data
during import, so its architecture and training loop are adapted; its pooling
function is imported unchanged from the pinned author commit.

The triangle analysis is the authors' exact small-motif enumeration component,
**not the full TrimNN neural workflow** or a special mode for small cohorts.

## Evaluation

All methods producing features use the same **lasso logistic regression**, with
class balancing and a fixed L1 penalty (`C=1` by default). Imputation, scaling and model
weights are learned again in each fold. There is no classifier or rule-setting search. CellCharter
therefore needs one encoder/niche fit per held-out person, reused across biopsies.

Our fixed rule configuration includes attraction and avoidance, pairwise and
high-order rules up to three items, **mean lift**, and a **30% training-biopsy prevalence**
cutoff. Prevalence is measured across both training outcome groups together; the
test person's biopsies never enter it. This configuration belongs only to the
comparison. The original `../label_prediction` retains its rule-setting grid,
ridge/lasso penalty tuning, random forest and Azulay PCA/SVM model. Both workflows
share biopsy/person validation and rule-table preparation. Feature values and
biopsy presence are prepared once, then reused across folds, models, prevalence
cutoffs and label shuffles. Only rule-column selection depends on training-biopsy
prevalence in each fold.
Motif selection and all learned niche models likewise use only training people.

For `mean bounded conviction`, each FOV's conviction `c` becomes `(c - 1) / (c + 1)`
before averaging over the biopsy's FOVs. Zero maps to -1, independence to 0, and
infinity to 1; an absent rule contributes 0. Conviction no longer uses a fitted
infinity cap. The comparison still defaults to mean lift.

CytoCommunity keeps its own supervised predictor and loss. It learns using training
outcomes, averages predictions across each biopsy's FOVs and ten seeds, and holds
out all biopsies from the test person. Region numbers belong to individual fold
models and should not be interpreted as matching regions across folds.

Each completed method/prediction pair is saved immediately to separate files:

- `prediction_<method>_<prediction>_biopsies.csv`: biopsy, PatientID, groups, score and correctness.
- `prediction_<method>_<prediction>_scores.csv`: group correct/total counts, percentages, balanced accuracy and AUC.
- `prediction_<method>_<prediction>_features.csv`: held-out biopsy features; empty for CytoCommunity.
- `prediction_<method>_<prediction>_cells.csv`: Schürch and CellCharter only; each held-out cell's niche from the fold that held out its person.

Separate `--methods` runs do not overwrite other methods. Base results are saved
before optional permutation testing; its p-value is added when the test completes.
An interrupted method still needs to be rerun. A new run of the same method and
prediction intentionally replaces that pair's files.

## Method notebooks

`notebooks/` has one notebook per method. Each shows what preparation saved: the
authors' pipeline next to ours (from `notebooks/method_steps.csv`), one example image,
what the method found in it, and the biopsy table prediction will use. Their
"From prediction" sections read the `prediction_*` files once `compare_predictions`
has run. Shared code is in `comparison_vis.py`. The CellCharter notebook needs `anndata`.

## Configuration

Edit the ordinary Python constants at the top of each method's file:

| Method | File | Main constants |
|---|---|---|
| Our rules | `rules_ours.py` | `KINDS`, `MAX_ITEMS`, `FEATURE`, `MIN_PREVALENCE`, `MAX_FDR` |
| Squidpy | `run_squidpy_palla.py` | `GRAPH_PARAMS`, `N_PERMUTATIONS`, `NORMALIZATION`, `RANDOM_STATE` |
| CellCharter | `run_cellcharter_varrone.py` | `MARKERS`, `SCALE_MARKERS`, `GRAPH_PARAMS`, `LONG_LINK_PERCENTILE`, `TRVAE_PARAMS`, `TRVAE_TRAIN_PARAMS`, `NEIGHBOR_LAYERS`, `CLUSTER_COUNTS`, `CLUSTER_MAX_RUNS`, `CLUSTER_CONVERGENCE_TOL`, `RANDOM_STATE` |
| Schürch | `run_cellular_neighborhoods_schurch.py` | `WINDOW`, `N_NEIGHBORHOODS`, `N_INIT`, `RANDOM_STATE` |
| CytoCommunity | `run_cytocommunity_hu.py` | `N_REGIONS=10`, `N_REPEATS`, `N_EPOCHS`, `EMBEDDING`, `BETA`, `N_NEIGHBORS`, `BATCH_SIZE`, `LEARNING_RATE`, batch-based rates, `RANDOM_STATE` |
| TrimNN triangles | `run_trimnn_yu.py` | `TOP_MOTIFS`, `PRUNE_EDGES`, `RANK_METHOD`, `WORKERS` |

Comparison lasso parameters and the prediction threshold are constants in
`compare_predictions.py`; its imputer and fixed classifier are independent of the
original prediction search. These are evaluation choices, separate from each
author's neighborhood parameters. Changing a preparation parameter requires
preparing that method's input again.

CellCharter retains the authors' stability-based niche-count selection. Its
configurable candidate range is currently 2–15, with up to 10 repeated fits per
count and stability convergence tolerance 0.01. These fits use training people
only, without clinical labels. The range is our benchmark choice; the authors do
not prescribe one universal range or niche count for every dataset.

## Running

For the existing local `venv`, run setup once from the repository folder using Bash:

```bash
bash result_summary/comparison/run_method.sh setup --venv ./venv
```

This installs into that venv and does not use Conda. In Windows PowerShell, then run:

```powershell
.\venv\Scripts\python.exe result_summary/comparison/run_cellcharter_varrone.py
.\venv\Scripts\python.exe result_summary/comparison/compare_predictions.py --methods cellcharter
```

On the cluster, run setup once from the repository folder:

```bash
bash result_summary/comparison/run_method.sh setup
```

The launcher sources
`/sci/labs/miri.adler/rachel.broner/miniforge3/etc/profile.d/conda.sh`
before creating or activating `comparison_env`. To use another Conda installation,
set `CONDA_SH` to its `etc/profile.d/conda.sh` file before setup and job submission.

Wait for setup to finish before submitting parallel jobs. Setup creates the Python
3.12 environment, installs dependencies and downloads pinned author code. It pins
scikit-learn to 1.10.0, which still supports the chosen liblinear lasso solver.
Analysis jobs only activate the prepared environment; they do not install packages
or download code.

CellCharter 0.3.10 is paired with **TorchGMM 0.1.5**. TorchGMM 0.2 removed the
Lightning module this CellCharter version imports. Setup pins both versions and
checks the CellCharter/proteomics imports before finishing. For an existing
environment with this import error, run:

```bash
source /sci/labs/miri.adler/rachel.broner/miniforge3/etc/profile.d/conda.sh
conda activate comparison_env
python -m pip install "cellcharter[proteomics]==0.3.10" "torchgmm==0.1.5"
python -m pip check
python -c "import anndata; anndata.read = anndata.read_h5ad; from scarches.models import TRVAE; print('CellCharter import OK')"
```

After the import check succeeds, rerun the CellCharter preparation job.

Logs are written in the project folder, with output and errors together:

- Setup: `slurm_setup.out` (also shown in the terminal).
- Squidpy preparation: `slurm_squidpy_palla.out`.
- Squidpy prediction: `slurm_prediction_squidpy.out`.
- Multiple selected predictors: e.g. `slurm_prediction_rules_squidpy.out`.
- All predictors: `slurm_prediction_all.out`.

The other methods follow the same naming rule. Logs contain no Slurm job ID in
their filenames. Each rerun overwrites that target's previous log; Python output
is unbuffered so progress is visible while the job runs. For example:

```bash
tail -f slurm_squidpy_palla.out
```

Run the preparation scripts, then `compare_predictions.py`, through `run_method.sh`.
For a subset, use `compare_predictions --methods rules squidpy`. The methods retain
their documented neighborhoods. Muscle and unannotated cells are excluded.

Setup installs a CUDA-enabled PyTorch build that also runs on CPU, even when setup
itself runs without an allocated GPU. CytoCommunity and CellCharter use CUDA when
PyTorch reports it is available, otherwise CPU. The launcher prints the selected device.
On a cluster, request a GPU with
`sbatch --gpus=1 result_summary/comparison/run_method.sh SCRIPT`.

`--permutations N` repeats fitting with the same fixed configuration under shuffled
outcomes. Whole person blocks are exchanged only among people with matching
biopsy counts, preserving labels within each block and the outcome-group totals.
No prediction p-value is reported unless this test is requested.

`data_helper.py` is left to the separate data-copy update. No clinical analyses or
result files have been generated as part of these code changes. Old results keep
their historical names and must be rerun to obtain corrected biopsy outputs.

Author sources: [CellCharter](https://cellcharter.readthedocs.io/en/stable/notebooks/codex_mouse_spleen.html),
[Schürch](https://github.com/nolanlab/NeighborhoodCoordination),
[CytoCommunity](https://github.com/huBioinfo/CytoCommunity),
[TrimNN](https://github.com/yuyang-0825/TrimNN).
