"""Build report/report.pdf from report/report.md (figures are regenerated from outputs/).

    python report/build_report.py

Needs mistune (installed with nbconvert) and Google Chrome for the HTML -> PDF step.
"""

import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mistune  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CURVES = {
    "mlp": "MLP, naive init (lecture 2)",
    "mlp_fix_logits": "+ output layer fix",
    "mlp_kaiming": "+ Kaiming init",
    "mlp_batchnorm": "+ BatchNorm",
    "ext_context8": "context 8 (extension)",
    "ext_transformer": "transformer block (extension)",
}

CSS = """
@page { size: A4; margin: 11mm 15mm; }
body { font: 9.4pt/1.33 Georgia, 'Times New Roman', serif; color: #111; }
h1 { font-size: 17pt; margin: 0 0 2pt; } h2 { font-size: 11.5pt; margin: 9pt 0 2pt; }
h3 { font-size: 10.5pt; margin: 8pt 0 2pt; }
p, li { margin: 2pt 0; } ul { padding-left: 16pt; }
table { border-collapse: collapse; font-size: 8.6pt; margin: 5pt 0; width: 100%; }
th, td { border-bottom: 1px solid #ccc; padding: 2pt 5pt; text-align: left; }
th { border-bottom: 1.5px solid #333; }
code { font: 8.6pt Menlo, monospace; }
img { width: 100%; margin: 4pt 0; }
.small { font-size: 8.6pt; color: #444; }
"""


def loss_figure(path: Path):
    fig, ax = plt.subplots(figsize=(8, 2.35))
    for name, label in CURVES.items():
        t = torch.load(ROOT / "outputs" / name / "losses.pt")
        t = t[: len(t) // 1000 * 1000].view(-1, 1000).mean(1)
        ax.plot(range(0, len(t) * 1000, 1000), t, label=label, lw=1.3)
    ax.set(ylim=(1.75, 3.0), xlabel="training step",
           ylabel="train loss (1,000-step mean)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    figs = HERE / "figures"
    figs.mkdir(exist_ok=True)
    loss_figure(figs / "loss_curves.png")
    html = mistune.html((HERE / "report.md").read_text())
    page = HERE / "report.html"
    page.write_text(f"<!doctype html><meta charset='utf-8'><style>{CSS}</style>{html}")
    if not Path(CHROME).exists():
        sys.exit(f"wrote {page}; Chrome not found, print it to PDF from a browser instead")
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={HERE / 'report.pdf'}", page.as_uri()],
                   check=True, capture_output=True)
    print("wrote", HERE / "report.pdf")


if __name__ == "__main__":
    main()
