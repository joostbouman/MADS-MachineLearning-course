"""Dropout zien werken: hetzelfde netwerk, drie keer getraind met dropout 0.0, 0.2 en 0.5.

De data: 25 punten op een sinus, met ruis erop. Het netwerk is veel te groot voor 25
punten (twee lagen van 256), dus het kán elk punt onthouden, ruis en al. Dat is
overfitting. De vraag is wat dropout daaraan doet.

Boven zie je de functie die elk netwerk geleerd heeft, onder de loss per epoch:
- train loss: hoe goed het de 25 punten raakt;
- validatie loss: hoe dicht het bij de echte sinus zit, over het hele bereik.
  Dat is wat we willen: het patroon, niet de ruis.

`nn.Dropout` is dezelfde laag die in `Dense(..., dropout=...)` van `designs.py` zit.

    uv run notebooks/4_language/exercises/dropout_demo.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

N_POINTS, NOISE = 25, 0.3
HIDDEN = 256
EPOCHS = 3000
DROPOUTS = [0.0, 0.2, 0.5]


def make_data():
    g = torch.Generator().manual_seed(3)
    x = torch.rand(N_POINTS, 1, generator=g) * 6 - 3
    y = torch.sin(x) + NOISE * torch.randn(N_POINTS, 1, generator=g)
    x_valid = torch.linspace(-3, 3, 400)[:, None]
    return (x, y), (x_valid, torch.sin(x_valid))


def make_model(dropout: float) -> nn.Module:
    torch.manual_seed(0)  # dezelfde startgewichten: alleen de dropout verschilt
    return nn.Sequential(
        nn.Linear(1, HIDDEN), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(HIDDEN, HIDDEN), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(HIDDEN, 1),
    )  # fmt: skip


def train(model: nn.Module, data):
    (x, y), (x_valid, y_valid) = data
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    mse = nn.MSELoss()
    curves = {"train": [], "valid": []}
    for _ in range(EPOCHS):
        model.train()  # dropout AAN: elke stap valt een ander deel van de neuronen weg
        optimizer.zero_grad()
        mse(model(x), y).backward()
        optimizer.step()

        model.eval()  # dropout UIT, om te meten
        with torch.no_grad():
            curves["train"].append(mse(model(x), y).item())
            curves["valid"].append(mse(model(x_valid), y_valid).item())
    return curves


def main() -> None:
    data = make_data()
    (x, y), (x_valid, y_valid) = data
    fig, axes = plt.subplots(2, len(DROPOUTS), figsize=(13, 7), sharey="row")
    for col, p in enumerate(DROPOUTS):
        model = make_model(p)
        c = train(model, data)
        model.eval()
        with torch.no_grad():
            fitted = model(x_valid)

        top = axes[0, col]
        top.plot(x_valid, y_valid, color="grey", ls="--", label="echte sinus")
        top.scatter(x, y, color="black", s=15, zorder=3, label="25 trainingspunten")
        top.plot(x_valid, fitted, color="C3", lw=2, label="wat het netwerk leerde")
        top.set_title(f"dropout = {p}")
        top.set_ylim(-2, 2)

        bottom = axes[1, col]
        bottom.plot(c["train"], label="train loss")
        bottom.plot(c["valid"], label="validatie loss")
        bottom.axhline(NOISE**2, color="grey", ls=":", lw=1, label="niveau van de ruis")
        bottom.set_yscale("log")
        bottom.set_xlabel("epoch")

        best = min(range(EPOCHS), key=c["valid"].__getitem__)
        print(
            f"dropout {p}: train loss eind {c['train'][-1]:.3f} | validatie loss "
            f"beste {c['valid'][best]:.3f} (epoch {best}), eind {c['valid'][-1]:.3f}"
        )
    axes[0, 0].legend(loc="lower right", fontsize=8)
    axes[1, 0].legend(loc="upper right", fontsize=8)
    axes[1, 0].set_ylabel("MSE (log-schaal)")
    fig.suptitle("Hetzelfde netwerk, dezelfde data; alleen de dropout verschilt")
    fig.tight_layout()
    out = Path(__file__).with_name("dropout_demo.png")
    fig.savefig(out, dpi=130)
    print(f"plaatje: {out}")


if __name__ == "__main__":
    main()
