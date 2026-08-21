"""Grafico statico market IV contro SABR IV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_smile(
    input_path: str = "data/options_calibrated.parquet",
    output_path: str = "data/sabr_smile.png",
) -> None:
    source = Path(input_path)
    if not source.exists():
        raise FileNotFoundError(f"File non trovato: {source}")

    options = pd.read_parquet(source).sort_values("strike")
    if options.empty:
        raise RuntimeError("Nessun dato disponibile per il grafico.")

    fig, ax = plt.subplots(figsize=(10, 6))
    for option_type, color in (("call", "tab:blue"), ("put", "tab:orange")):
        side = options[options["option_type"] == option_type]
        ax.scatter(
            side["strike"],
            100 * side["market_iv"],
            s=18,
            alpha=0.7,
            color=color,
            label=f"Market {option_type}",
        )

    model = options.groupby("strike", as_index=False)["sabr_iv"].mean()
    ax.plot(model["strike"], 100 * model["sabr_iv"], "k-", linewidth=2, label="SABR")
    fitted = options[options["calibration_used"]]
    rmse = (fitted["sabr_error"].pow(2).mean()) ** 0.5
    symbol = options["symbol"].iloc[0]
    expiry = options["expiration"].iloc[0].strftime("%Y-%m-%d")
    ax.set(
        title=f"{symbol} volatility smile — {expiry} — RMSE {rmse:.2%}",
        xlabel="Strike",
        ylabel="Implied volatility (%)",
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    if "agg" not in plt.get_backend().lower():
        plt.show()
    print(f"Grafico salvato in: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/options_calibrated.parquet")
    parser.add_argument("--output", default="data/sabr_smile.png")
    args = parser.parse_args()
    plot_smile(args.input, args.output)
