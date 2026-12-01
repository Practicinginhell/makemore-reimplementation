"""Named experiments from the three lectures, and a runner that tracks each one in MLflow.

Each entry fixes the model and its training schedule, so `python train.py mlp_kaiming`
reproduces one step of lecture 3. `--set key=value` changes any single setting on top of that.
"""

import json
import time
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # the runner only writes image files

import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import torch  # noqa: E402

from .data import Vocab, build_dataset, load_words, split_words  # noqa: E402
from .diagnostics import plot_loss, plot_tanh, plot_update_ratios, tanh_stats  # noqa: E402
from .models import Tanh, build_model  # noqa: E402
from .train import evaluate, sample, save_checkpoint, train  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 2147483647  # the generator seed used throughout the lectures

# Lecture 2's schedule: 200k minibatch steps of 32, lr 0.1, dropped to 0.01 halfway.
SGD_200K = dict(steps=200_000, batch_size=32, lr=0.1, lr_decay_step=100_000, lr_after=0.01)
MLP_BASE = dict(block_size=3, emb_dim=10, hidden=200)
DEEP_BASE = dict(block_size=3, emb_dim=10, hidden=100, n_layers=5)

EXPERIMENTS = {
    "bigram_counts": dict(
        lecture=1, model="bigram_counts", model_kwargs=dict(smoothing=1.0), train=None,
        description="Count table with add-one smoothing.",
    ),
    "bigram_nn": dict(
        lecture=1, model="bigram_nn", model_kwargs={},
        train=dict(steps=200, batch_size=None, lr=50.0, l2=0.01),
        description="One linear layer, full-batch gradient descent, small L2 penalty.",
    ),
    "mlp": dict(
        lecture=2, model="mlp", model_kwargs=dict(MLP_BASE, init="naive"), train=SGD_200K,
        description="Bengio-style MLP: 3-char context, 10-d embeddings, 200 tanh units.",
    ),
    "mlp_fix_logits": dict(
        lecture=3, model="mlp", model_kwargs=dict(MLP_BASE, init="fix_logits"), train=SGD_200K,
        description="Lecture 3 fix 1: small output weights, so the first loss is ~3.3 not ~27.",
    ),
    "mlp_fix_tanh": dict(
        lecture=3, model="mlp", model_kwargs=dict(MLP_BASE, init="fix_tanh"), train=SGD_200K,
        description="Fix 2: hidden weights x0.2 so tanh starts unsaturated.",
    ),
    "mlp_kaiming": dict(
        lecture=3, model="mlp", model_kwargs=dict(MLP_BASE, init="kaiming"), train=SGD_200K,
        description="Fix 3: hidden weights scaled by (5/3)/sqrt(fan_in), not a hand-picked 0.2.",
    ),
    "mlp_batchnorm": dict(
        lecture=3, model="mlp", model_kwargs=dict(MLP_BASE, init="kaiming", batchnorm=True),
        train=SGD_200K, description="Fix 4: BatchNorm on the hidden pre-activations.",
    ),
    "deep_tanh": dict(
        lecture=3, model="deep_mlp", model_kwargs=dict(DEEP_BASE, batchnorm=False),
        train=dict(SGD_200K, ud_every=100),
        description="5 hidden layers of 100 tanh units, Kaiming gain 5/3, no BatchNorm.",
    ),
    "deep_batchnorm": dict(
        lecture=3, model="deep_mlp", model_kwargs=dict(DEEP_BASE, batchnorm=True),
        train=dict(SGD_200K, ud_every=100),
        description="Same deep net with BatchNorm after every linear layer.",
    ),
    # Ablations against the settings in Karpathy's lecture-3 notebook, which only ran the deep
    # net as a diagnostic: his gain of 1.0 (ours 5/3) and his lr drop at 150k (ours 100k).
    "abl_deep_tanh_gain1": dict(
        lecture="ablation", model="deep_mlp",
        model_kwargs=dict(DEEP_BASE, batchnorm=False, gain=1.0),
        train=dict(SGD_200K, ud_every=100),
        description="Ablation: deep_tanh with gain 1.0 instead of 5/3.",
    ),
    "abl_deep_bn_gain1": dict(
        lecture="ablation", model="deep_mlp",
        model_kwargs=dict(DEEP_BASE, batchnorm=True, gain=1.0),
        train=dict(SGD_200K, ud_every=100),
        description="Ablation: deep_batchnorm with Karpathy's gain 1.0 instead of 5/3.",
    ),
    "abl_deep_bn_decay150k": dict(
        lecture="ablation", model="deep_mlp", model_kwargs=dict(DEEP_BASE, batchnorm=True),
        train=dict(SGD_200K, lr_decay_step=150_000, ud_every=100),
        description="Ablation: deep_batchnorm with Karpathy's lr drop at 150k instead of 100k.",
    ),
    "ext_context8": dict(
        lecture="extension", model="mlp",
        model_kwargs=dict(MLP_BASE, block_size=8, init="kaiming", batchnorm=True),
        train=SGD_200K, description="Extension: 8 characters of context instead of 3.",
    ),
    # Extension: batch size. The Kaiming MLP (no BatchNorm, so the batch only changes the
    # gradient estimate) at the same 200k steps as its batch-32 run.
    **{f"ext_batch{b}": dict(
        lecture="extension", model="mlp", model_kwargs=dict(MLP_BASE, init="kaiming"),
        train=dict(SGD_200K, batch_size=b),
        description=f"Extension: mlp_kaiming with minibatches of {b} instead of 32.",
    ) for b in (8, 128, 512)},
    "ext_transformer": dict(
        lecture="extension", model="transformer",
        model_kwargs=dict(block_size=8, d_model=64, n_heads=4),
        train=dict(steps=200_000, batch_size=32, lr=1e-3, lr_decay_step=100_000, lr_after=1e-4,
                   optimizer="adamw"),
        description="Extension: one self-attention block over 8 characters, AdamW.",
    ),
}


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """Put each override where it belongs (model or training settings). Fail on unknown keys."""
    cfg = deepcopy(cfg)
    for key, value in overrides.items():
        if cfg["train"] is not None and key in cfg["train"] | {"ud_every": 0, "l2": 0.0}:
            cfg["train"][key] = value
        elif key in cfg["model_kwargs"] or key in ("batchnorm", "init", "gain"):
            cfg["model_kwargs"][key] = value
        else:
            raise ValueError(f"--set {key}: not a setting of this experiment")
    return cfg


def _setup_mlflow():
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    if mlflow.get_experiment_by_name("makemore") is None:
        mlflow.create_experiment("makemore", artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment("makemore")


def _save_fig(fig, path: Path):
    if fig is not None:
        fig.savefig(path, dpi=120)
        plt.close(fig)
        mlflow.log_artifact(str(path))


def run(name: str, overrides: dict | None = None, seed: int = SEED, run_name: str | None = None):
    if name not in EXPERIMENTS:
        raise ValueError(f"unknown experiment {name!r}, choose from {', '.join(EXPERIMENTS)}")
    cfg = apply_overrides(EXPERIMENTS[name], overrides or {})
    run_name = run_name or name
    out = ROOT / "outputs" / run_name
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)  # nn.Embedding / nn.Linear (transformer) draw from the global RNG
    g = torch.Generator().manual_seed(seed)
    words = load_words()
    vocab = Vocab.from_words(words)
    splits = dict(zip(("train", "dev", "test"), split_words(words)))
    block = cfg["model_kwargs"].get("block_size", 1)
    data = {s: build_dataset(w, vocab, block) for s, w in splits.items()}
    model = build_model(cfg["model"], len(vocab), g=g, **cfg["model_kwargs"])
    n_params = sum(p.numel() for p in model.parameters())

    _setup_mlflow()
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags({"lecture": str(cfg["lecture"]), "description": cfg["description"],
                         "experiment_key": name})
        mlflow.log_params({"model": cfg["model"], "seed": seed, "n_params": n_params,
                           **cfg["model_kwargs"], **(cfg["train"] or {})})
        if any(isinstance(m, Tanh) for m in model.modules()):
            _save_fig(plot_tanh(tanh_stats(model, *(t[:500] for t in data["train"])), "init:"),
                      out / "tanh_at_init.png")

        start = time.time()
        history = None
        if cfg["train"] is None:
            model.fit(*data["train"])
        else:
            tc = cfg["train"]
            log_every = max(1, min(1000, tc["steps"] // 100))
            eval_every = max(1, tc["steps"] // 20)
            window = []

            def on_step(step, loss, lr):
                window.append(loss)
                if (step + 1) % log_every == 0:
                    mlflow.log_metrics({"train_loss": sum(window) / len(window), "lr": lr},
                                       step=step + 1)
                    window.clear()
                if (step + 1) % eval_every == 0:
                    mlflow.log_metric("dev_loss", evaluate(model, *data["dev"]), step=step + 1)

            history = train(model, *data["train"], g=g, on_step=on_step, **tc)
            # The loss of the very first minibatch: lecture 3's "27 instead of 3.29" number.
            mlflow.log_metric("initial_loss", history["loss"][0])
        seconds = time.time() - start

        final = {f"{s}_loss": evaluate(model, *data[s]) for s in data}
        mlflow.log_metrics({**final, "train_seconds": seconds})
        names = sample(model, vocab, n=20, g=torch.Generator().manual_seed(seed + 10))
        (out / "samples.txt").write_text("\n".join(names) + "\n")
        mlflow.log_artifact(str(out / "samples.txt"))
        if history is not None:
            _save_fig(plot_loss(history["loss"], title=run_name), out / "loss_curve.png")
            _save_fig(plot_update_ratios(history), out / "update_ratio.png")
        if any(isinstance(m, Tanh) for m in model.modules()):
            _save_fig(plot_tanh(tanh_stats(model, *(t[:500] for t in data["train"])), "trained:"),
                      out / "tanh_trained.png")

        ckpt = ROOT / "weights" / f"{run_name}.pt"
        save_checkpoint(ckpt, model, vocab, cfg["model"], cfg["model_kwargs"],
                        experiment=name, metrics=final)
        mlflow.log_artifact(str(ckpt))
        if history is not None:  # keep the raw curve for the report's combined plot
            torch.save(torch.tensor(history["loss"]), out / "losses.pt")

    summary = {"experiment": name, "lecture": cfg["lecture"], "description": cfg["description"],
               "n_params": n_params,
               "initial_loss": history["loss"][0] if history is not None else None,
               **final, "train_seconds": round(seconds, 1),
               "samples": names[:10]}
    results_path = ROOT / "outputs" / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    results[run_name] = summary
    results_path.write_text(json.dumps(results, indent=2))
    return summary
