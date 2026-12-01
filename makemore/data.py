"""Names dataset: vocabulary, train/dev/test split and (context -> next character) examples."""

import random
from pathlib import Path

import torch

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "names.txt"
END = "."  # a single token marks both the start and the end of a name


def load_words(path: Path = DATA_PATH) -> list[str]:
    return Path(path).read_text().split()


class Vocab:
    """Maps characters to integer ids. Id 0 is always the END token '.'."""

    def __init__(self, itos: list[str]):
        self.itos = list(itos)
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}

    @classmethod
    def from_words(cls, words: list[str]) -> "Vocab":
        return cls([END] + sorted(set("".join(words))))

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids)


def split_words(words: list[str], seed: int = 42) -> tuple[list[str], list[str], list[str]]:
    """Shuffle once with a fixed seed, then cut 80% train / 10% dev / 10% test.

    Train fits the parameters, dev picks hyperparameters, test is looked at once at the end.
    """
    words = words[:]
    random.Random(seed).shuffle(words)
    n1, n2 = int(0.8 * len(words)), int(0.9 * len(words))
    return words[:n1], words[n1:n2], words[n2:]


def build_dataset(words: list[str], vocab: Vocab, block_size: int):
    """Turn every name into (previous `block_size` characters -> next character) pairs.

    "emma" with block_size 3 gives  ... -> e,  ..e -> m,  .em -> m,  emm -> a,  mma -> .
    The context starts as all END tokens, which is how the model knows a name is starting.
    """
    xs, ys = [], []
    for word in words:
        context = [0] * block_size
        for idx in vocab.encode(word + END):
            xs.append(context)
            ys.append(idx)
            context = context[1:] + [idx]
    return torch.tensor(xs), torch.tensor(ys)
