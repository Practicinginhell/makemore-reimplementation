# makemore: reimplementing a character-level language model

<p class="small">Minh Nhat Nguyen and Divine Christopher, <b>equal contribution</b> · 2026F-AML-3103-OTT01
Neural Networks and Deep Learning · December 2026 · Code: [github.com/Practicinginhell/makemore-reimplementation](https://github.com/Practicinginhell/makemore-reimplementation)</p>

<p class="small">Every number in this report is printed by an executed notebook in
<code>notebooks/</code>: 01 to 03 follow the lectures step by step, and 04 recomputes each result from
the saved weights and the MLflow runs.</p>

## 1. Goal

We reimplemented the first three lectures of Andrej Karpathy's *makemore* series. The result is
a model that reads names one character at a time and generates new ones. We wrote all of the
code ourselves, in a structure different from the lecture notebooks:

- a small Python package that holds the data handling, every model, one training loop and the
  diagnostics,
- a command-line runner that logs every experiment to MLflow,
- one notebook per lecture that walks through the reasoning.

The dataset is the lectures' list of 32,033 names. We split the names 80/10/10 into
train/dev/test with a fixed seed: 182,625 / 22,655 / 22,866 next-character examples.

## 2. Implementation

**Lecture 1: bigram models.** The bigram model predicts the next character from the current
one. We built it twice:

- by counting all 27×27 character pairs, with add-one smoothing,
- as one linear layer on one-hot inputs, trained by full-batch gradient descent with a small
  L2 penalty.

The two reach the same loss (2.453 and 2.463 on dev). That is expected: the penalty does the
job of the fake counts, and the trained network's `exp(W)`, normalised, is within 0.065 of the
count table everywhere.

**Lecture 2: MLP.** Each of the previous 3 characters is looked up in a learned
10-dimensional embedding table. The three vectors are concatenated with a no-copy `view` and
passed through 200 tanh units to 27 logits. Training details:

- loss: `F.cross_entropy`, which is fused and numerically stable,
- 200k minibatch steps of 32, learning rate 0.1, dropped to 0.01 halfway,
- the learning-rate sweep (notebook 02) had its lowest smoothed loss at about
  10<sup>−0.8</sup> ≈ 0.16. We kept the lecture's 0.1, just below it.

**Lecture 3: activations, gradients, BatchNorm.** We wrote `Linear`, `BatchNorm1d` and `Tanh`
by hand. A test checks that our BatchNorm matches `torch.nn.BatchNorm1d` in training and
evaluation mode, running statistics included. The MLP takes an `init` option that reproduces
the lecture's four fixes in order:

1. Scale the output layer down, so the first prediction is near uniform.
2. Shrink the hidden weights so tanh starts unsaturated.
3. Replace the hand-picked factor with Kaiming's gain/√fan_in, using gain 5/3.
4. Add BatchNorm.

`DeepMLP` stacks 5 hidden layers of 100 units, with or without BatchNorm. Diagnostics plot
the tanh activations, the gradients reaching them, and each weight's update:data ratio.

**Extensions.**

- *Longer context:* the same MLP with BatchNorm, reading 8 characters instead of 3.
- *Transformer:* token and position embeddings, one pre-norm block with 4 attention heads
  (written out by hand) and an MLP, trained with AdamW.
- *Batch size:* the Kaiming MLP trained with minibatches of 8, 128 and 512 instead of 32.

**Tracking and weights.** `python train.py <experiment>` logs the following to MLflow (SQLite
store):
- every setting,
- the training loss (1,000-step means) and dev loss during training,
- the final losses, the samples, the plots and the weights.

Weights are saved as a plain `state_dict` with the model name, its arguments and the
vocabulary. No pickled classes are included, so the files load with
`torch.load(weights_only=True)`.

## 3. Results

| Experiment | Params | Step-0 loss | Train | Dev | Test | Lecture's dev |
|---|---|---|---|---|---|---|
| Bigram, counts | 729 counts | n/a | 2.455 | 2.453 | 2.458 | |
| Bigram, neural net | 729 | 3.77 | 2.465 | 2.463 | 2.469 | |
| MLP, naive init | 11,897 | **27.88** | 2.126 | 2.170 | 2.163 | 2.17 |
| + output-layer fix | 11,897 | 3.32 | 2.070 | 2.131 | 2.133 | 2.13 |
| + tanh fix (×0.2) | 11,897 | 3.31 | 2.036 | 2.103 | 2.101 | 2.10 |
| + Kaiming init | 11,897 | 3.32 | 2.038 | 2.107 | 2.105 | 2.10 |
| + BatchNorm | 12,097 | 3.31 | 2.069 | 2.107 | 2.107 | 2.10 |
| 5 layers, no BatchNorm | 46,497 | 3.30 | 1.966 | 2.088 | 2.090 | |
| 5 layers, BatchNorm | 47,024 | 3.29 | 2.014 | 2.081 | 2.080 | |
| *Ext.: context 8* | 22,097 | 3.30 | 1.942 | 2.037 | 2.031 | |
| *Ext.: transformer block* | 54,107 | 3.60 | 1.839 | **1.993** | 1.996 | |

<p class="small">Dev loss is the mean cross-entropy in nats, and −log(1/27) = 3.30 is a uniform
guess. We chose the models by dev loss and evaluated the test split once, at the end. Each
run took at most 4.1 minutes on a laptop CPU. Source: notebook 04.</p>

![Training loss curves](figures/loss_curves.png)

Our lecture-2 and lecture-3 runs match the dev losses Karpathy reports to within 0.01. The
plot shows the main effect of fixing the initialisation. With naive init, the first loss is
27.9: the logits have a standard deviation of 12.7, so the model is confidently wrong. The
first few thousand steps then go into just shrinking them (the "hockey stick"). With small
output weights, training starts at 3.3 and every step is useful.

**Samples** (seed fixed, first 10):

- *bigram:* careah, ami, hlelikimri, reety, skandene, rahnen, deliyrc, kaqui, nelenia, chaiivin
- *MLP + BatchNorm:* carmahzari, hari, kimrex, taty, salaysie, rahnee, den, art, kaeli, nellara
- *transformer:* carmah, ambrielle, jarri, theya, kanslee, rahmen, delsy, charlei, nellara, chaily

We also drew 500 samples per model (notebook 04). The MLPs and the transformer reproduced an
existing training name 17 to 26% of the time. The rest were new, with a mean length of 5.9 to 6.5
characters against 6.1 for real names. The bigram reproduced a training name 9% of the time.

## 4. What the architectural choices did

- **A bad start cost the shallow MLP 0.067, but the deep net recovered from a bad gain.** The
  init fixes moved the MLP's dev loss from 2.170 to 2.103. Under the naive init, 64% of its
  hidden units started saturated, and the ×0.2 fix brought that down to 2% (notebook 03). In the
  5-layer network the gain changes the signal at the start (notebook 03): with gain 1 the
  activation standard deviation fell from 0.63 to 0.32 by layer 5, with gain 3, 41 to 49% of units
  saturated, and with 5/3 it stayed near 0.66. After 200k steps, though, gain 1 and gain 5/3
  ended at the same dev loss (section 5).
- **BatchNorm removes the sensitivity to the gain.** With BatchNorm, gains 0.2
  and 5/3 gave identical activation statistics (notebook 03). In this small model it did not lower the loss
  (2.107 with or without), and it costs a coupling between the examples in a batch. Because of
  that coupling, the model must be in evaluation mode, using the running statistics, to sample
  one name at a time.
- **The update:data ratio is a good learning-rate check.** In the deep BatchNorm net, at
  lr 0.1 the hidden weights moved about 10<sup>−2.5</sup> of their size per step, and at lr 0.001,
  about 10<sup>−5</sup> (notebook 04).
- **Context was the real bottleneck.** Making the network deeper bought 0.03 (2.107 → 2.081).
  Reading 8 characters instead of 3 bought 0.07 (→ 2.037), with half the parameters of the
  deep net. The transformer block, which can weigh each of the 8 positions differently,
  reached 1.993, the best result. It also shows the largest gap between train and dev loss (0.15), the first
  sign of overfitting in our runs.

## 5. Where we departed from Karpathy's notebooks

We kept his data split, model sizes and learning rates, and changed the following on purpose.
Each change was tested where it could be (notebook 04). Every result below is from our own runs, including those using his settings.

| Change | His notebook | Ours | Result |
|---|---|---|---|
| Lecture 1 evaluation | all 32,033 names | held-out dev split | counts: 2.453 dev |
| Minibatch sampling | unseeded | seeded generator | every run is reproducible |
| BatchNorm variance in training | divide by n − 1 | divide by n, as PyTorch | equals `torch.nn.BatchNorm1d` exactly (test) |
| 5-layer nets | stopped after 1 step (diagnostics only) | trained 200k steps | 2.088 (no BN), 2.081 (BN) |
| Gain, 5-layer BN net | 1.0 | 5/3 | 2.081 with either gain |
| Gain, 5-layer net without BN | diagnostics only, not trained | 5/3 | 2.088 with gain 1.0 or 5/3 |
| Learning-rate drop, deep net | at 150k steps | at 100k steps | his setting: 2.077, ours: 2.081 |

**Extension: batch size.** The Kaiming MLP, 200k steps each (notebook 04):

| Batch | 8 | 32 | 128 | 512 |
|---|---|---|---|---|
| Dev loss | 2.165 | 2.107 | **2.097** | 2.100 |
| Training time | 25 s | 30 s | 39 s | 79 s |

At a fixed number of steps a larger batch sees more examples, so 128 beat 32 by 0.010. Going
to 512 cost twice the time of 128 and gained nothing more. Batch 8 was too noisy (2.165).

## 6. Debugging notes

- **Silent broadcasting bug.** Dividing the count table by `P.sum(1)` without `keepdim=True`
  normalises the columns instead of the rows. The code runs fine. We check that the row sums
  are 1.
- **The diagnostics changed the model.** Our first version ran the diagnostic forward pass in
  training mode just before saving, which moved BatchNorm's running averages. The diagnostics
  now save and restore the model's buffers.
- **The step-0 loss was measured in the wrong mode.** Measuring it in evaluation mode used
  BatchNorm's empty running statistics. We now log the loss of the first training minibatch,
  which is the number the lecture refers to.
- **A useless bias.** Our deep BatchNorm network first kept a bias on its last linear layer,
  which the BatchNorm after it cancels. Comparing our code with Karpathy's notebook caught it.
  We removed it (47,051 → 47,024 parameters), retrained, and the dev loss stayed at 2.081.

## References

A. Karpathy, *Neural Networks: Zero to Hero*: "The spelled-out intro to language modeling:
building makemore", "Building makemore Part 2: MLP", "Building makemore Part 3: Activations &
Gradients, BatchNorm" (2022).
