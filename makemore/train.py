"""One training loop, evaluation, sampling, and saving/loading weights for every model."""

from pathlib import Path

import torch
import torch.nn.functional as F

from .data import Vocab
from .models import build_model


@torch.no_grad()
def evaluate(model, X, Y) -> float:
    """Mean cross-entropy over a whole split, in eval mode (BatchNorm uses running stats)."""
    was_training = model.training
    model.eval()
    loss = F.cross_entropy(model(X), Y).item()
    model.train(was_training)
    return loss


def train(
    model,
    X,
    Y,
    steps: int,
    lr: float,
    batch_size: int | None = 32,
    lr_decay_step: int | None = None,
    lr_after: float | None = None,
    l2: float = 0.0,
    optimizer: str = "sgd",
    ud_every: int = 0,
    g=None,
    on_step=None,
):
    """Minibatch gradient descent. Returns per-step losses and update:data ratios.

    batch_size=None trains on the full set each step (the bigram network does this).
    lr drops to lr_after at lr_decay_step, the step-decay schedule from lecture 2.
    l2 adds l2 * mean(W**2) for every weight matrix. In lecture 1 that plays the role of
    count smoothing. optimizer "sgd" is the plain `p -= lr * grad` of the lectures, and "adamw"
    is used by the transformer extension.

    Every `ud_every` steps we record log10(std(update) / std(param)) for each weight matrix,
    the lecture 3 health check: around -3 is a good rate, far below means learning too slowly.
    """
    if optimizer not in ("sgd", "adamw"):
        raise ValueError(f"optimizer must be 'sgd' or 'adamw', got {optimizer!r}")
    params = list(model.parameters())
    weights = [(n, p) for n, p in model.named_parameters() if p.ndim == 2]
    opt = torch.optim.AdamW(params, lr=lr) if optimizer == "adamw" else None
    history = {"loss": [], "ud": [], "ud_names": [n for n, _ in weights]}
    model.train()
    for step in range(steps):
        if batch_size:
            ix = torch.randint(0, len(X), (batch_size,), generator=g)
            Xb, Yb = X[ix], Y[ix]
        else:
            Xb, Yb = X, Y
        loss = F.cross_entropy(model(Xb), Yb)
        if l2:
            loss = loss + l2 * sum((p**2).mean() for _, p in weights)

        for p in params:
            p.grad = None
        loss.backward()

        cur_lr = lr if lr_decay_step is None or step < lr_decay_step else lr_after
        track = ud_every and step % ud_every == 0
        before = [p.detach().clone() for _, p in weights] if track else None
        if opt is None:
            with torch.no_grad():
                for p in params:
                    p -= cur_lr * p.grad
        else:
            for group in opt.param_groups:
                group["lr"] = cur_lr
            opt.step()
        if track:
            history["ud"].append(
                (step, [((p - b).std() / p.std()).log10().item() for (_, p), b in
                        zip(weights, before)])
            )
        history["loss"].append(loss.item())
        if on_step is not None:
            on_step(step, loss.item(), cur_lr)
    return history


@torch.no_grad()
def sample(model, vocab: Vocab, n: int = 10, prefix: str = "", g=None, max_len: int = 30):
    """Generate names one character at a time until the model emits the END token.

    `prefix` forces the first characters ("ka" -> names starting with ka). Sampling runs in
    eval mode: with BatchNorm in training mode, a batch of one example has zero variance and
    the output is garbage (lecture 5 hits exactly this bug).
    """
    was_training = model.training
    model.eval()
    block = model.block_size
    names = []
    for _ in range(n):
        ids = vocab.encode(prefix)
        context = ([0] * block + ids)[-block:]
        while len(ids) < max_len:
            probs = F.softmax(model(torch.tensor([context])), dim=1)
            ix = torch.multinomial(probs, 1, generator=g).item()
            if ix == 0:
                break
            ids.append(ix)
            context = context[1:] + [ix]
        names.append(vocab.decode(ids))
    model.train(was_training)
    return names


def save_checkpoint(path: Path, model, vocab: Vocab, model_name: str, model_kwargs: dict, **extra):
    """Save weights as a plain state_dict plus everything needed to rebuild the model.

    Only tensors, numbers and strings are stored (no pickled classes), so the file loads with
    torch.load(weights_only=True): safe to open from a teammate or the internet.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model_name,
            "model_kwargs": model_kwargs,
            "vocab": vocab.itos,
            "state_dict": model.state_dict(),
            **extra,
        },
        path,
    )


def load_checkpoint(path: Path):
    ckpt = torch.load(path, weights_only=True)
    vocab = Vocab(ckpt["vocab"])
    model = build_model(ckpt["model"], len(vocab), **ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, vocab, ckpt
