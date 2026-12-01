# makemore, reimplemented

A character-level language model that learns to generate new names. We rebuilt it from
Andrej Karpathy's first three *makemore* lectures, tracked every experiment with MLflow, and
added two extensions: a longer context and a single transformer block.

| Lecture | What it adds | Where |
|---|---|---|
| 1. *The spelled-out intro to language modeling* | bigram model by counting, then as a one-layer neural net | `notebooks/01_bigram.ipynb`, `BigramCounts`, `BigramNN` |
| 2. *MLP* | character embeddings, a hidden layer, minibatches, learning-rate search, train/dev/test split | `notebooks/02_mlp.ipynb`, `MLP` |
| 3. *Activations & Gradients, BatchNorm* | fixing the initialisation, Kaiming init, BatchNorm from scratch, diagnostics for deep nets | `notebooks/03_activations_batchnorm.ipynb`, `MLP(init=...)`, `DeepMLP`, `BatchNorm1d` |
| Extensions | 8-character context, one self-attention block | `ext_context8`, `ext_transformer` |

## Setup

```bash
conda create -n makemore python=3.13 -y && conda activate makemore
pip install -r requirements.txt
python tests/test_makemore.py          # 6 correctness checks, ~20 s
```

Tested with Python 3.13, torch 2.15.0, mlflow 3.18.0 and matplotlib 3.11.2 on a CPU. Every
model is small enough that no GPU is needed.

## Run

```bash
python train.py --list                 # all experiments
python train.py mlp_batchnorm          # one experiment (~2 min on a laptop CPU)
python train.py --all                  # everything (17 runs), ~45 min
python train.py mlp --set hidden=300 --set steps=50000 --run-name mlp_h300   # change settings
```

Each run is reproducible from its name and seed. It logs the following to MLflow:
- every setting as a parameter,
- the training loss (1,000-step means) and dev loss during training,
- the final train, dev and test loss,
- the generated samples, the loss-curve and diagnostic plots, and the weights.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db       # then open http://127.0.0.1:5000
```

The repo includes `mlflow.db` from our runs, so the UI shows every run's parameters and
metrics straight after cloning. Each run's plots, samples and weights are in `outputs/` and
`weights/` (MLflow's own copies in `mlruns/` are not committed).

## Demo: generate names

```bash
python sample.py weights/mlp_batchnorm.pt -n 20
python sample.py weights/ext_transformer.pt --prefix ka      # names starting with "ka"
python sample.py --compare                                   # every model, same seed
```

## Weights format

`weights/<experiment>.pt` holds a plain PyTorch `state_dict`. Next to it are the model name,
its constructor arguments, the vocabulary and the final metrics. It contains no pickled
Python classes, so it loads with `torch.load(path, weights_only=True)`. That makes it safe to
open a file from a teammate, and any of the files can be rebuilt into a model with
`makemore.train.load_checkpoint`. Each file is also logged as an MLflow artifact of its run.

## Layout

```
makemore/
  data.py          vocabulary, 80/10/10 split, (context -> next char) dataset
  models.py        every model, with Linear, BatchNorm1d and Tanh written by hand
  train.py         one training loop for all models, evaluation, sampling, checkpoints
  diagnostics.py   lecture 3 plots: tanh activations and gradients, update:data ratio
  experiments.py   the named experiments and the MLflow runner
train.py           CLI: run experiments
sample.py          CLI: demo, generate names
notebooks/         01-03 one per lecture, 04 recomputes every number in the report (all executed)
tests/             correctness checks (BatchNorm vs PyTorch, init loss, save/load, ...)
weights/           trained checkpoints
outputs/           per-run samples, plots, raw loss curves, results.json summary
report/            the written report
```

## Results

Dev loss (mean cross-entropy, nats, where a uniform guess scores 3.30), 200k steps unless noted.
The full write-up is in [report/report.pdf](report/report.pdf).

| Experiment | Params | Dev | Test | Lecture's dev |
|---|---|---|---|---|
| `bigram_counts` | 729 counts | 2.453 | 2.458 | |
| `bigram_nn` (200 full-batch steps) | 729 | 2.463 | 2.469 | |
| `mlp` (lecture 2) | 11,897 | 2.170 | 2.163 | 2.17 |
| `mlp_fix_logits` | 11,897 | 2.131 | 2.133 | 2.13 |
| `mlp_fix_tanh` | 11,897 | 2.103 | 2.101 | 2.10 |
| `mlp_kaiming` | 11,897 | 2.107 | 2.105 | 2.10 |
| `mlp_batchnorm` | 12,097 | 2.107 | 2.107 | 2.10 |
| `deep_tanh` (5 layers) | 46,497 | 2.088 | 2.090 | |
| `deep_batchnorm` (5 layers) | 47,024 | 2.081 | 2.080 | |
| `abl_deep_bn_gain1` (Karpathy's gain 1.0) | 47,024 | 2.081 | 2.082 | |
| `abl_deep_bn_decay150k` (Karpathy's lr drop at 150k) | 47,024 | 2.077 | 2.077 | |
| `abl_deep_tanh_gain1` (gain 1.0, no BatchNorm) | 46,497 | 2.088 | 2.088 | |
| `ext_batch8` / `ext_batch128` / `ext_batch512` | 11,897 | 2.165 / 2.097 / 2.100 | 2.161 / 2.098 / 2.103 | |
| `ext_context8` | 22,097 | 2.037 | 2.031 | |
| `ext_transformer` | 54,107 | **1.993** | 1.996 | |

## Working as a team

- Branch per piece of work (`git switch -c lecture3-batchnorm`), open a pull request, and
  have one teammate review it before merging into `main`.
- Run `python tests/test_makemore.py` before you push.
- Give your MLflow runs a `--run-name` with your initials when experimenting, so the team's
  runs stay distinguishable in the shared UI.

## Credit

Based on Andrej Karpathy's *Neural Networks: Zero to Hero* lectures and the `makemore`
repository. The code here is our own reimplementation, structured differently from the
lecture notebooks. `data/names.txt` is the dataset from the lectures.
