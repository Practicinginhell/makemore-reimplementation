"""Lecture 3 health checks as plots: loss curve, tanh activations/gradients, update:data ratios."""

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from .models import Tanh


def plot_loss(losses: list[float], window: int = 1000, title: str = "training loss"):
    """Per-step minibatch loss is noisy, so plot the mean of each `window` steps instead."""
    window = max(1, min(window, len(losses) // 50 or 1))
    t = torch.tensor(losses[: len(losses) // window * window]).view(-1, window).mean(1)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(torch.arange(len(t)) * window, t)
    ax.set(xlabel="step", ylabel=f"loss (mean of {window} steps)", title=title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def tanh_stats(model, X, Y):
    """One forward/backward pass. Per Tanh layer: mean, std, % saturated (|t| > 0.97), grads.

    Saturated units sit on tanh's flat tails, where the local gradient 1 - t**2 is ~0, so
    almost nothing flows back through them.
    """
    # A training-mode pass moves BatchNorm's running averages. Put them back afterwards so a
    # diagnostic never changes the model that gets saved.
    saved = {n: b.clone() for n, b in model.named_buffers()}
    model.train()
    logits = model(X)
    tanhs = [m for m in model.modules() if isinstance(m, Tanh)]
    for t in tanhs:
        t.out.retain_grad()
    for p in model.parameters():
        p.grad = None
    F.cross_entropy(logits, Y).backward()
    stats = []
    for i, t in enumerate(tanhs):
        out, grad = t.out.detach(), t.out.grad
        stats.append(
            {
                "layer": i,
                "mean": out.mean().item(),
                "std": out.std().item(),
                "saturated_pct": (out.abs() > 0.97).float().mean().item() * 100,
                "grad_std": grad.std().item(),
                "out": out,
                "grad": grad,
            }
        )
    for p in model.parameters():
        p.grad = None
    with torch.no_grad():
        for n, b in model.named_buffers():
            b.copy_(saved[n])
    return stats


def plot_tanh(stats, title: str = ""):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    for s in stats:
        for ax, key in zip(axes, ("out", "grad")):
            hy, hx = torch.histogram(s[key].flatten(), density=True)
            ax.plot(hx[:-1], hy, label=f"layer {s['layer']}")
    axes[0].set_title(f"{title} tanh activations")
    axes[1].set_title(f"{title} gradients at tanh outputs")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_update_ratios(history, title: str = "update : data ratio"):
    """log10(std(update)/std(weight)) per weight matrix over training. -3 is the guide line."""
    if not history["ud"]:
        return None
    steps = [s for s, _ in history["ud"]]
    ratios = torch.tensor([r for _, r in history["ud"]])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for j, name in enumerate(history["ud_names"]):
        ax.plot(steps, ratios[:, j], label=name, lw=1)
    ax.axhline(-3, color="k", ls="--", lw=1)
    ax.set(xlabel="step", ylabel="log10 ratio", title=title)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return fig
