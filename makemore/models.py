"""Every model from the three makemore lectures, plus one transformer block as an extension.

All models share one interface: `forward(X)` takes a (batch, block_size) tensor of character ids
and returns (batch, vocab_size) logits for the next character. That lets one training loop,
one evaluation function and one sampler serve all of them.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def _randn(*shape, g=None):
    return torch.randn(*shape, generator=g)


# --------------------------------------------------------------------------------------------
# Part 1: bigram models
# --------------------------------------------------------------------------------------------


class BigramCounts(nn.Module):
    """Count how often each character follows each other one, then normalise rows.

    There is nothing to train by gradient descent: `fit` fills the count table N.
    `smoothing` adds fake counts so no bigram has probability zero (which would give an
    infinite loss on a name containing it).
    """

    def __init__(self, vocab_size: int, smoothing: float = 1.0, g=None):
        super().__init__()
        self.block_size = 1
        self.smoothing = smoothing
        self.register_buffer("N", torch.zeros(vocab_size, vocab_size))

    def fit(self, X, Y):
        self.N.zero_()
        self.N.index_put_((X[:, 0], Y), torch.ones(len(Y)), accumulate=True)

    def forward(self, X):
        P = self.N + self.smoothing
        # keepdim=True keeps P.sum as a (V, 1) column, so each ROW is divided by its own sum.
        # Without it the (V,) sum broadcasts as a row and every COLUMN gets divided instead.
        P = P / P.sum(1, keepdim=True)
        return P[X[:, 0]].log()  # log-probabilities work as logits: softmax(log p) = p


class BigramNN(nn.Module):
    """A single linear layer, no bias: logits = one_hot(x) @ W.

    Indexing W[x] picks the same row the one-hot matmul would, without building the one-hot.
    After training, exp(W) row-normalised is (almost) the smoothed count table, which is why
    the two bigram models reach the same loss.
    """

    def __init__(self, vocab_size: int, g=None):
        super().__init__()
        self.block_size = 1
        self.W = nn.Parameter(_randn(vocab_size, vocab_size, g=g))

    def forward(self, X):
        return self.W[X[:, 0]]


# --------------------------------------------------------------------------------------------
# Parts 2 and 3: the Bengio et al. (2003) style MLP, and the fixes to its initialisation
# --------------------------------------------------------------------------------------------

INITS = ("naive", "fix_logits", "fix_tanh", "kaiming")


class MLP(nn.Module):
    """Embed each context character, concatenate, one tanh hidden layer, then logits.

    `init` reproduces the sequence in lecture 3:
      naive       plain randn everywhere (lecture 2). The first loss is ~27 instead of ~3.3.
      fix_logits  output layer scaled down so the starting prediction is close to uniform.
      fix_tanh    also shrink the hidden pre-activations so tanh is not saturated (0.2, by hand).
      kaiming     replace the hand-picked 0.2 with gain / sqrt(fan_in), gain = 5/3 for tanh.
    `batchnorm` normalises the hidden pre-activations, so their bias then does nothing (BatchNorm
    subtracts the mean), so it is dropped.
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 3,
        emb_dim: int = 10,
        hidden: int = 200,
        init: str = "naive",
        batchnorm: bool = False,
        g=None,
    ):
        super().__init__()
        if init not in INITS:
            raise ValueError(f"init must be one of {INITS}, got {init!r}")
        self.block_size = block_size
        fan_in = block_size * emb_dim
        C = _randn(vocab_size, emb_dim, g=g)
        W1, b1 = _randn(fan_in, hidden, g=g), _randn(hidden, g=g)
        W2, b2 = _randn(hidden, vocab_size, g=g), _randn(vocab_size, g=g)
        if init != "naive":
            W2, b2 = W2 * 0.01, b2 * 0  # small logits -> near-uniform first prediction
        if init == "fix_tanh":
            W1, b1 = W1 * 0.2, b1 * 0.01
        if init == "kaiming":
            W1, b1 = W1 * (5 / 3) / math.sqrt(fan_in), b1 * 0.01
        self.C, self.W1, self.W2, self.b2 = (nn.Parameter(t) for t in (C, W1, W2, b2))
        self.b1 = None if batchnorm else nn.Parameter(b1)
        self.bn = BatchNorm1d(hidden) if batchnorm else None

    def forward(self, X):
        emb = self.C[X]  # (B, block_size, emb_dim)
        h = emb.view(emb.shape[0], -1) @ self.W1  # view = concatenation without a copy
        h = self.bn(h) if self.bn is not None else h + self.b1
        return torch.tanh(h) @ self.W2 + self.b2


# --------------------------------------------------------------------------------------------
# Part 3, second half: hand-written layers and a deeper network
# --------------------------------------------------------------------------------------------


class Linear(nn.Module):
    """x @ W + b, with W ~ N(0, 1/fan_in) so the output keeps roughly unit variance."""

    def __init__(self, fan_in: int, fan_out: int, bias: bool = True, g=None):
        super().__init__()
        self.weight = nn.Parameter(_randn(fan_in, fan_out, g=g) / math.sqrt(fan_in))
        self.bias = nn.Parameter(torch.zeros(fan_out)) if bias else None

    def forward(self, x):
        out = x @ self.weight
        return out + self.bias if self.bias is not None else out


class BatchNorm1d(nn.Module):
    """Normalise each feature over the batch, then scale by gamma and shift by beta.

    Training uses the batch's own mean and variance. Evaluation and sampling use running
    averages, because a single example has no batch to normalise over. The running averages
    are updated outside autograd (they are buffers, not parameters).

    Like torch.nn.BatchNorm1d, the batch is normalised with the biased variance (divide by n)
    but the running variance stores the unbiased one (n - 1). Lecture 4 calls this train/test
    mismatch a bug. We keep it so tests can check this layer against PyTorch's exactly.
    """

    def __init__(self, dim: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        self.register_buffer("running_mean", torch.zeros(dim))
        self.register_buffer("running_var", torch.ones(dim))

    def forward(self, x):
        if self.training:
            mean, var = x.mean(0), x.var(0, correction=0)
            with torch.no_grad():
                self.running_mean.lerp_(mean, self.momentum)
                self.running_var.lerp_(x.var(0, correction=1), self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta


class Tanh(nn.Module):
    """tanh that keeps its last output, so diagnostics can plot activations and gradients."""

    def forward(self, x):
        self.out = torch.tanh(x)
        return self.out


class DeepMLP(nn.Module):
    """The "PyTorch-ified" network of lecture 3: n_layers of Linear (-> BatchNorm) -> Tanh.

    `gain` multiplies the hidden Linear weights. 5/3 offsets the shrinking that tanh does.
    Lecture 3 shows that without BatchNorm, gain 1 makes activations vanish layer by layer and
    gain 3 saturates them. The last layer is scaled by 0.1 so the first prediction is not
    confidently wrong (through gamma when it is followed by BatchNorm).
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 3,
        emb_dim: int = 10,
        hidden: int = 100,
        n_layers: int = 5,
        batchnorm: bool = True,
        gain: float = 5 / 3,
        g=None,
    ):
        super().__init__()
        self.block_size = block_size
        self.C = nn.Parameter(_randn(vocab_size, emb_dim, g=g))
        layers, fan_in = [], block_size * emb_dim
        for _ in range(n_layers):
            layers.append(Linear(fan_in, hidden, bias=not batchnorm, g=g))
            if batchnorm:
                layers.append(BatchNorm1d(hidden))
            layers.append(Tanh())
            fan_in = hidden
        layers.append(Linear(fan_in, vocab_size, bias=not batchnorm, g=g))  # BN cancels a bias
        if batchnorm:
            layers.append(BatchNorm1d(vocab_size))
        with torch.no_grad():
            for layer in layers[:-2]:
                if isinstance(layer, Linear):
                    layer.weight *= gain
            if batchnorm:
                layers[-1].gamma *= 0.1
            else:
                layers[-1].weight *= 0.1
        self.layers = nn.ModuleList(layers)

    def forward(self, X):
        x = self.C[X].flatten(1)
        for layer in self.layers:
            x = layer(x)
        return x


# --------------------------------------------------------------------------------------------
# Extension: one transformer block over the context window
# --------------------------------------------------------------------------------------------


class TinyTransformer(nn.Module):
    """Token + position embeddings, one pre-norm self-attention block, predict from the last slot.

    Every context position is already in the past, so no causal mask is needed: each example
    predicts exactly one next character, like the MLPs. Built-in nn layers are fine here. The
    attention itself is written out so the mechanism stays visible.
    """

    def __init__(self, vocab_size: int, block_size: int = 8, d_model: int = 64, n_heads: int = 4,
                 g=None):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.block_size, self.n_heads = block_size, n_heads
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(block_size, d_model)
        self.ln1, self.ln2, self.ln_f = (nn.LayerNorm(d_model) for _ in range(3))
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model)
        )
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, X):
        B, T = X.shape
        x = self.tok(X) + self.pos(torch.arange(T))
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, -1).permute(2, 0, 3, 1, 4)
        att = F.softmax(q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]), dim=-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, T, -1))
        x = x + self.mlp(self.ln2(x))
        return self.head(self.ln_f(x[:, -1]))


MODELS = {
    "bigram_counts": BigramCounts,
    "bigram_nn": BigramNN,
    "mlp": MLP,
    "deep_mlp": DeepMLP,
    "transformer": TinyTransformer,
}


def build_model(name: str, vocab_size: int, g=None, **kwargs) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, choose from {sorted(MODELS)}")
    return MODELS[name](vocab_size, g=g, **kwargs)
