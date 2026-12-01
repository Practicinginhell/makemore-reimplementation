"""Correctness checks. Run with `python tests/test_makemore.py` (or pytest, if installed)."""

import math
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from makemore.data import Vocab, build_dataset, load_words, split_words  # noqa: E402
from makemore.models import MODELS, BatchNorm1d, build_model  # noqa: E402
from makemore.train import evaluate, load_checkpoint, sample, save_checkpoint, train  # noqa: E402

WORDS = load_words()
VOCAB = Vocab.from_words(WORDS)


def test_vocab_and_dataset():
    assert len(VOCAB) == 27 and VOCAB.itos[0] == "." and VOCAB.itos[1] == "a"
    X, Y = build_dataset(["emma"], VOCAB, block_size=3)
    assert [VOCAB.decode(x) for x in X.tolist()] == ["...", "..e", ".em", "emm", "mma"]
    assert VOCAB.decode(Y.tolist()) == "emma."


def test_split_is_disjoint_and_complete():
    tr, dev, te = split_words(WORDS)
    assert len(tr) + len(dev) + len(te) == len(WORDS)
    assert len(tr) == int(0.8 * len(WORDS))
    assert split_words(WORDS) == (tr, dev, te)  # same seed, same split


def test_batchnorm_matches_pytorch():
    """Our hand-written BatchNorm1d must equal torch.nn.BatchNorm1d in train and eval mode."""
    torch.manual_seed(0)
    ours, ref = BatchNorm1d(8), torch.nn.BatchNorm1d(8)
    for _ in range(5):
        x = torch.randn(32, 8) * 3 + 1
        torch.testing.assert_close(ours(x), ref(x))
    torch.testing.assert_close(ours.running_mean, ref.running_mean)
    torch.testing.assert_close(ours.running_var, ref.running_var)
    ours.eval(), ref.eval()
    x = torch.randn(4, 8)
    torch.testing.assert_close(ours(x), ref(x))


def test_fixed_init_starts_near_uniform_loss():
    """Lecture 3: with the logit fix the first loss is ~ -log(1/27) = 3.30, not ~27."""
    X, Y = build_dataset(WORDS[:2000], VOCAB, block_size=3)
    g = torch.Generator().manual_seed(1)
    naive = F.cross_entropy(build_model("mlp", 27, g=g, init="naive")(X), Y).item()
    fixed = F.cross_entropy(build_model("mlp", 27, g=g, init="kaiming")(X), Y).item()
    assert naive > 10
    assert abs(fixed - math.log(27)) < 0.1


def test_bigram_nn_learns_the_count_table():
    """Lecture 1: gradient descent on one linear layer reaches the counting model's loss."""
    X, Y = build_dataset(WORDS[:5000], VOCAB, block_size=1)
    counts = build_model("bigram_counts", 27)
    counts.fit(X, Y)
    nn_model = build_model("bigram_nn", 27, g=torch.Generator().manual_seed(1))
    train(nn_model, X, Y, steps=300, lr=50.0, batch_size=None)
    assert abs(evaluate(nn_model, X, Y) - evaluate(counts, X, Y)) < 0.03


def test_every_model_trains_saves_loads_and_samples():
    X, Y = build_dataset(WORDS[:500], VOCAB, block_size=8)
    for name in MODELS:
        kwargs = {} if name.startswith("bigram") else {"block_size": 8}
        model = build_model(name, 27, g=torch.Generator().manual_seed(0), **kwargs)
        Xi = X[:, -model.block_size:]
        if name == "bigram_counts":
            model.fit(Xi, Y)
        else:
            before = evaluate(model, Xi, Y)
            train(model, Xi, Y, steps=30, lr=1e-2 if name == "transformer" else 0.1,
                  optimizer="adamw" if name == "transformer" else "sgd")
            assert evaluate(model, Xi, Y) < before, name
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.pt"
            save_checkpoint(path, model, VOCAB, name, kwargs)
            loaded, vocab, _ = load_checkpoint(path)
        torch.testing.assert_close(evaluate(loaded, Xi, Y), evaluate(model, Xi, Y))
        names = sample(loaded, vocab, n=3, prefix="ka", g=torch.Generator().manual_seed(0))
        assert all(n.startswith("ka") and "." not in n for n in names), (name, names)


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} tests passed")
