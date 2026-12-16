# Beyond Two-Tower, Back to Local: Reproducing and Benchmarking ContextGNN for Top-K Recommendation

This repository accompanies the paper **Beyond Two-Tower, Back to Local: Reproducing and Benchmarking ContextGNN for Top-K Recommendation**, accepted at the European Conference on Information Retrieval (ECIR 2027).

Its purpose is to support the reproducibility of the experimental results reported in the paper by documenting the code origin and software requirements, describing the data format and preprocessing workflow, explaining how to configure and launch experiments, and providing access to the corresponding experiment logs and aggregated results.

## Code Origin

This repository is based on a modified version of [Rel-DeepLearning-RecSys](https://github.com/danielemalitesta/Rel-DeepLearning-RecSys/tree/recsys), which integrates ContextGNN into the [Elliot](https://github.com/sisinflab/elliot) evaluation framework for static top-K recommendation.

That implementation is derived from the original [ContextGNN](https://github.com/kumo-ai/ContextGNN) repository, specifically the [`xinwei_add_static_data_and_model_v1`](https://github.com/kumo-ai/ContextGNN/tree/xinwei_add_static_data_and_model_v1) branch, and uses the reduced version of Elliot adopted in [Graph-RSs-Reproducibility](https://github.com/sisinflab/Graph-RSs-Reproducibility).

We gratefully acknowledge the authors of these projects for making their implementations publicly available.

## License

The original contributions of this project are released under the [MIT License](LICENSE). Third-party code retains its original licensing terms and copyright notices:

- [ContextGNN](https://github.com/kumo-ai/ContextGNN): [MIT License](LICENSES/ContextGNN.txt).
- [Rel-DeepLearning-RecSys](https://github.com/danielemalitesta/Rel-DeepLearning-RecSys): [MIT License](LICENSES/Rel-DeepLearning-RecSys.txt).
- [Elliot](https://github.com/sisinflab/elliot): [Apache License 2.0](LICENSES/Elliot.txt).

These software licenses do not grant rights to the third-party datasets. The included benchmark splits and processed interaction files originate from the sources listed in the [data documentation](data/README.md); their use and redistribution remain subject to the applicable original terms.

## Requirements

The Python dependencies required to run the code can be installed from the provided [`requirements.txt`](requirements.txt) file:

```bash
pip install -r requirements.txt
```

The provided requirements are configured for the PyTorch/PyG CUDA 12.1 wheels, including PyTorch `2.4.0+cu121`, Torchvision `0.19.0+cu121`, Torchaudio `2.4.0+cu121`, RelBench `1.1.0`, and Hyperopt `0.2.5`. The supplied Kaggle notebook uses Python `3.10.12` and documents the installation procedure used there. Systems with a different CUDA setup may require adapting the PyTorch and PyTorch Geometric installation commands accordingly. A CUDA-capable GPU is recommended. Run the commands from the repository root in a dedicated Python environment.

## Reproducing the Experiments

The experimental analysis in the paper is organized into different blocks. Each block is implemented in the corresponding repository branch, but the execution workflow is the same across branches: after selecting the branch and the [desired YAML configuration file](#3-configure-the-experiment), experiments are launched through the same [training script](start_experiments.py).

Clone the repository and select the branch corresponding to the desired experimental block before editing the configuration:

```bash
git clone https://github.com/sisinflab/ContextGNN-TopK-Reproducibility.git
cd ContextGNN-TopK-Reproducibility
git checkout <branch_name>
```

The Kaggle notebook, curated logs, and aggregated results are available on `main`; the experimental branches contain the code, data, and configurations needed for their respective experiments. Refer to the [main README](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/blob/main/README.md) while working on an experimental branch.

### 1. Recommendation data format

For each dataset, the expected data directory is:

```bash
data/<dataset_name>/
```

For example, for Amazon-Book:

```bash
data/amazon-book/
```

The [preprocessing script](map_rel_bench.py) expects the following raw files:

- `user_list.txt`: user mapping file with columns `org_id` and `remap_id`;
- `item_list.txt`: item mapping file with columns `org_id` and `remap_id`;
- `train.txt`: training interactions, one user per row, followed by the interacted item IDs;
- `test.txt`: test interactions, with the same format as `train.txt`.

All interaction files are expected to use the remapped numerical IDs. The repository already includes the three datasets used in the paper, **Amazon-Book**, **Yelp2018**, and **Gowalla**, in the format required to run the provided experiments. Use these exact dataset identifiers in commands and configuration filenames:

| Dataset | Identifier |
| --- | --- |
| Amazon-Book | `amazon-book` |
| Yelp2018 | `yelp-2018` |
| Gowalla | `gowalla` |

See the [dataset provenance documentation](data/README.md) for the original benchmark sources.

### 2. Prepare the data for Elliot and RelBench

For **Amazon-Book**, **Yelp2018**, and **Gowalla**, this data-preparation step has already been performed in the repository. Run it only to regenerate the processed files from the raw recommendation data or to prepare a different dataset.

The raw files can be converted into the format required by Elliot and RelBench with:

```bash
python map_rel_bench.py --dataset <dataset_name>
```

For example, for Amazon-Book:

```bash
python map_rel_bench.py --dataset amazon-book
```

This step creates the Elliot interaction files used for evaluation, including `train_elliot.tsv`, `val_elliot.tsv`, and `test_elliot.tsv`, together with the RelBench-style tables required by ContextGNN. The files `src_df.tsv`, `dst_df.tsv`, `target_df.tsv`, `train_df.tsv`, `val_df.tsv`, and `test_df.tsv` are Parquet files despite their `.tsv` extension; the `*_elliot.tsv` files are tab-separated text. Keep their original names and formats.

The script also builds the validation split from the training data through frequency-aware leave-one-out at the user level, using a fixed preprocessing seed (`42`), applies cold-user and cold-item filtering, and assigns synthetic pseudo-timestamps only to satisfy the RelBench input format. No temporal information is introduced in the classical top-K recommendation setting.

### 3. Configure the experiment

Experiments are controlled by YAML files stored in:

```bash
config_files/
```

The launcher expects ContextGNN configuration files named as:

```bash
contextgnn_<dataset_name>.yml
```

For example, for Amazon-Book:

```bash
config_files/contextgnn_amazon-book.yml
```

Edit the relevant settings under `experiment.models.external.ContextGNN` in the YAML file of the selected branch, using the experimental grids below. In particular, set `seed` in the YAML for each training run (it is not a command-line argument). The launcher runs one configured experiment at a time; repeat the launch with the required settings and seeds to reproduce a grid.

### 4. Run the experiment

Once the desired branch and YAML file have been selected, an experiment can be launched with:

```bash
python start_experiments.py --dataset <dataset_name> --model contextgnn
```

For example, for Amazon-Book:

```bash
python start_experiments.py --dataset amazon-book --model contextgnn
```

This command runs the Elliot experiment defined in:

```bash
config_files/contextgnn_amazon-book.yml
```

The baseline YAML files enable `save_weights`, `save_resume`, and `restore`. For a new training run, keep a separate, clean output state so that an existing checkpoint does not resume a different experiment. To resume an interrupted run, retain the corresponding configuration and checkpoints. Generated experiment outputs are stored under `results/`, including training checkpoints under `results/<dataset_name>/weights/`. Preserve the logs and configuration for each run separately.

## Experimental Branches, Grids, and Results

The experiments reported in the paper are organized into separate repository branches. To switch to a specific branch, run:

```bash
git checkout <branch_name>
```

Experimental blocks and branches, ordered as in the paper:

| RQ  | Branch                 | Experimental block                         | Datasets reported               |
| --- | ---------------------- | ------------------------------------------ | ------------------------------- |
| RQ1 | [`main`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/main)                 | Reproduced baseline                        | Amazon-Book, Yelp2018, Gowalla  |
| RQ2 | [`structural-analysis`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/structural-analysis)  | Neighbor sampling and GNN depth            | Amazon-Book, Yelp2018           |
| RQ3 | [`structural-analysis`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/structural-analysis)  | Input-feature ablations                    | Amazon-Book, Gowalla            |
| RQ4 | [`main`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/main)                 | GNN backbones                              | Yelp2018, Gowalla               |
| RQ5 | [`fusion-gate`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/fusion-gate)          | Learned fusion gates                       | Amazon-Book, Yelp2018           |
| RQ6 | [`contrastive-learning`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/contrastive-learning) | Graph contrastive learning                 | Yelp2018, Gowalla               |
| RQ6 | [`hard-negatives`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/hard-negatives)       | BCE training and hard negative mining      | Amazon-Book, Gowalla            |
| RQ7 | [`low-degree-analysis`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/low-degree-analysis)  | User-degree-stratified evaluation          | Amazon-Book, Gowalla            |

The original baseline configurations are stored in `config_files/` on the `main` branch. The grids below report only the hyperparameters that must be changed with respect to those baseline YAML files in order to reproduce each experimental block. Unless explicitly stated otherwise, all other settings, including data split, gradient accumulation, early stopping, and Full, Global, and Local evaluation setup, follow the baseline configuration.

### Baseline results

**Branch:** [`main`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/main)

The baseline runs use the original dataset-specific YAML files in `config_files/` without requiring an additional hyperparameter grid in this README.

**Multi-seed protocol:** direct multi-seed evaluation with `seed ∈ {0,1,2,3,4}`.

Aggregated ranking results: [`experiment_results/baseline.md`](experiment_results/baseline.md).

### Candidate-set / neighbor-sampling grid

**Branch:** [`structural-analysis`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/structural-analysis)

| Hyperparameter                   | Values                                                        |
| -------------------------------- | ------------------------------------------------------------- |
| `feature_type`                   | `const_original`                                              |
| `n_layers`                       | `2`, `4`                                                      |
| `neigh`, 2 layers                | `(4,4)`, `(8,8)`, `(16,16)`                                   |
| `neigh`, 4 layers                | `(4,4,4,4)`, `(8,8,8,8)`, plus the baseline-width setting     |
| Baseline-width `neigh`, 4 layers | Amazon-Book: `(16,16,8,8)`; Yelp2018: `(16,16,16,16)` |

**Multi-seed protocol:** direct multi-seed evaluation with `seed ∈ {0,1,2,3,4}`.

Aggregated ranking results: [`experiment_results/structure.md`](experiment_results/structure.md).

### Feature-ablation grid

**Branch:** [`structural-analysis`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/structural-analysis)

| Hyperparameter | Values                                   |
| -------------- | ---------------------------------------- |
| `feature_type` | `const_unified`, `random`, `informative` |

For `feature_type=informative`, the additional fixed `Node2Vec` hyperparameters are `embedding_dim=16`, `walk_length=20`, `context_size=10`, `walks_per_node=10`, `num_negative_samples=1`, `p=1.0`, and `q=1.0`. These values correspond to the branch defaults and therefore do not need to be explicitly specified in the YAML configuration.

**Multi-seed protocol:** direct multi-seed evaluation with `seed ∈ {0,1,2,3,4}` for the feature-ablation variants (`const_unified`, `random`, and `informative`) reported in the paper table.

Aggregated ranking results: [`experiment_results/structure.md`](experiment_results/structure.md).

### GNN-backbone grid

**Branch:** [`main`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/main)

| Hyperparameter    | Values                                                        |
| ----------------- | ------------------------------------------------------------- |
| `gnn`             | `LightGCN`, `NGCF`                                            |
| `lr`              | `0.0001`, `0.0005`, `0.001`, `0.005`, `0.01`                  |
| `n_layers`        | `1`, `2`, `3`, `4`                                            |
| `neigh`, 1 layer  | `(16,)`                                                       |
| `neigh`, 2 layers | `(16,16)`                                                     |
| `neigh`, 3 layers | Yelp2018/Gowalla: `(16,16,16)`                              |
| `neigh`, 4 layers | Yelp2018/Gowalla: `(16,16,16,16)`                           |

**Multi-seed protocol:** seed-0 screening for `LightGCN` and `NGCF`, followed by training the selected best configuration with `seed ∈ {1,2,3,4}` and reusing its seed-0 screening run for the final five-seed evaluation. The `GraphSAGE` baseline row reported in the paper table is reused from the five-seed baseline evaluation.

Aggregated ranking results: [`experiment_results/backbone.md`](experiment_results/backbone.md).

### Fusion-gate grid

**Branch:** [`fusion-gate`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/fusion-gate)

| Hyperparameter        | Values                                                  |
| --------------------- | ------------------------------------------------------- |
| `fusion_gate_version` | `v1`, `v2`, `v3`                                        |
| `lambda_entropy`      | `1e-5`                                                  |
| `gate_temperature`    | `1.0` (used only when `fusion_gate_version=v3`)         |

**Multi-seed protocol:** direct multi-seed learned-gate evaluation with `seed ∈ {0,1,2,3,4}`.

Aggregated learned-gate ranking results: [`experiment_results/fusion.md`](experiment_results/fusion.md).

### Contrastive-learning grid

**Branch:** [`contrastive-learning`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/contrastive-learning)

| Method        | Hyperparameters                                                            |
| ------------- | -------------------------------------------------------------------------- |
| SGL-style     | `cl_method=sgl`, `lambda_cl ∈ {0.01, 0.05}`, `edge_drop_p ∈ {0.05, 0.20}`  |
| XSimGCL-style | `cl_method=xsimgcl`, `lambda_cl ∈ {0.01, 0.05}`, `xsim_eps ∈ {0.05, 0.20}` |
| Common CL     | `tau_cl=0.2`, `cl_layer=2`, `cl_scope=user_item`, `cl_normalize=True`      |

**Multi-seed protocol:** seed-0 screening for SGL and XSimGCL, followed by training the selected best configuration with `seed ∈ {1,2,3,4}` and reusing its seed-0 screening run for the final five-seed evaluation.

Aggregated ranking results: [`experiment_results/contrastive.md`](experiment_results/contrastive.md).

### Hard negative mining grid

**Branch:** [`hard-negatives`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/hard-negatives)

| Training regime                   | Hyperparameters                                                                                             |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| BCE uniform                       | `loss=bce`, `negative_sampling_strategy=uniform`                                                            |
| Global model-aware hard negatives | `loss=bce`, `negative_sampling_strategy=global_model_aware`, `hard_ratio ∈ {0.25, 0.75}`, `warmup_epochs=5` |
| Local model-aware hard negatives  | `loss=bce`, `negative_sampling_strategy=local_model_aware`, `hard_ratio ∈ {0.25, 0.75}`, `warmup_epochs=5`  |

The branch uses internal mining pool limits `global_hard_pool_topk=50` and `local_hard_pool_topk=20`. Model-aware hard negative mining starts after a five-epoch warmup. The best checkpoint is selected using the same validation criterion as the reproduced baseline.

**Multi-seed protocol:** seed-0 screening for global model-aware and local model-aware negative sampling, followed by training the selected best configuration with `seed ∈ {1,2,3,4}` and reusing its seed-0 screening run for the final five-seed evaluation. The BCE-uniform reference is evaluated directly with `seed ∈ {0,1,2,3,4}`.

Aggregated ranking results: [`experiment_results/negatives.md`](experiment_results/negatives.md).

### Low-degree-user analysis

**Branch:** [`low-degree-analysis`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/tree/low-degree-analysis)

This analysis uses the original dataset-specific baseline training configurations and evaluates performance at `K=20` after stratifying test users by their degree in the training interaction graph. The first and third degree quartiles (`q25` and `q75`) define the `low`, `medium`, and `high` user-degree groups. This is a degree-stratified evaluation of warm users under the existing protocol and should not be interpreted as a cold-start evaluation.

No additional training hyperparameter is introduced for this block; the dedicated branch adds the user-degree-stratified evaluation and logging required by the analysis.

**Multi-seed protocol:** direct multi-seed evaluation with `seed ∈ {0,1,2,3,4}`.

Aggregated ranking results: [`experiment_results/low_degree_users.md`](experiment_results/low_degree_users.md).

## Optional: Pretrained Checkpoints for Fixed-Gate Inference

The `fusion-gate` branch also supports inference-only evaluation with fixed gate values using learned-gate checkpoints. The checkpoints for this optional evaluation are distributed separately as the GitHub release asset [`best-weights.zip`](https://github.com/sisinflab/ContextGNN-TopK-Reproducibility/releases/download/v1.0.0/best-weights.zip). Extract the archive and place the required checkpoint files directly in `results/weights/` in the repository root. In the corresponding YAML, set `fixed_gates: True` and `fixed_gates_weights_name` to the checkpoint filename (not an absolute path), keeping the model settings consistent with the checkpoint. These are inference-only evaluations and are not required for the model-training runs described above.

## Experiment Logs and Result Aggregation

The plain-text experiment logs used for the results reported in the paper and the aggregated result files are stored in [`experiment_logs/`](experiment_logs/).

The directory is organized by experimental block and dataset, so that the raw logs corresponding to each group of experiments can be inspected separately.

The analyses and datasets reported in the paper account for **297 model-training runs**, including preliminary configuration screening and final multi-seed evaluations. The repository also retains supplementary logs and diagnostic results; these are not part of this paper-specific count.

The repository also provides the script [`summarize_experiments.py`](summarize_experiments.py).

This script reads the `.txt` log files stored in `experiment_logs/` and computes the mean and standard deviation of the reported ranking metrics, Recall@20 and nDCG@20, across the evaluation seeds. The aggregated Markdown result files are stored separately in [`experiment_results/`](experiment_results/).

The script accepts the following experiment-block identifiers as input:

| Argument      | Block                                           |
| ------------- | ----------------------------------------------- |
| `baseline`         | Reproduced ContextGNN baseline                  |
| `structure`        | Neighbor-sampling and feature-ablation analysis |
| `backbone`         | GNN-backbone analysis                           |
| `fusion`           | Fusion-gate analysis                            |
| `contrastive`      | Contrastive-learning analysis                   |
| `negatives`        | Hard negative mining analysis                   |
| `low_degree_users` | Low-degree-user analysis                        |
| `k_sensitivity`    | Supplementary sensitivity to ranking cutoff K  |

For example, to aggregate the logs for the reproduced ContextGNN baseline, run:

```bash
python summarize_experiments.py baseline
```

The command prints the aggregated results to standard output.

The script is designed to work with the specific log files provided in `experiment_logs/`; the `experiment_logs/` directory, the `experiment_results/` directory, and `summarize_experiments.py` are available only in the `main` branch.

## Optional: Running Experiments on Kaggle

For users who do not have access to a local machine or server with a suitable GPU setup, the repository also provides the notebook [`run_experiments_kaggle.ipynb`](run_experiments_kaggle.ipynb).

The notebook is intended as a practical way to run the experiments in a free Kaggle environment, while handling the Python and dependency versions required by the project. It is available only in the `main` branch.

Follow the Markdown instructions in the notebook: enable internet access and select the **GPU P100** accelerator, select the desired branch and dataset in the indicated code cells, and adapt the corresponding YAML template to the experimental settings and seed. The templates overwrite the selected configuration files and initially contain baseline settings; use the branch-specific settings and the grids above for other experiments.

The notebook also supports resuming an interrupted Kaggle session from a previous saved notebook output. Attach only the output of the run to be resumed (repository directory and `output.log`), keeping its branch, dataset, seed, training configuration, and checkpoint settings unchanged. For each independent run, start a new, clean Kaggle session and do not attach previous outputs. Do not rerun the clone cell if the repository directory already exists in the working directory.

## Contributors

| Author | Affiliation | Email |
| --- | --- | --- |
| Cosimo Curri ★ | Politecnico di Bari, Bari, Italy | `c.curri@studenti.poliba.it` |
| Selma Jawhari Idrissi ★ | Politecnico di Bari, Bari, Italy | `s.jawhariidrissi@studenti.poliba.it` |
| Daniele Malitesta ★ | LUISS Guido Carli University, Rome, Italy | `dmalitesta@luiss.it` |
| Alejandro Ariza-Casabona | University of Barcelona, CLiC-UBICS, Barcelona, Spain | `alejandro.ariza14@ub.edu` |
| Nikos Kanakaris ★★ | Amazon Web Services, Seattle, United States | `nikosk@amazon.com` |
| Tommaso Di Noia | Politecnico di Bari, Bari, Italy | `tommaso.dinoia@poliba.it` |
| Fedelucio Narducci | Politecnico di Bari, Bari, Italy | `fedelucio.narducci@poliba.it` |

★ These authors contributed equally.  
★★ The work does not relate to the author's position at Amazon.