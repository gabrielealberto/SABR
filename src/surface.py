"""Visualizzazioni statiche e interattive della superficie SABR."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.interpolate import PchipInterpolator

from .sabr import sabr_iv

MATPLOTLIB_VIEW = {"elev": 26, "azim": 55}
PLOTLY_CAMERA = {"eye": {"x": -1.55, "y": -1.45, "z": 1.05}}


def _isotonic_columns(values: np.ndarray) -> np.ndarray:
    """Proiezione L2 monotona per colonna con pool-adjacent-violators."""
    projected = np.empty_like(values, dtype=float)
    for column in range(values.shape[1]):
        levels: list[float] = []
        weights: list[int] = []
        starts: list[int] = []
        ends: list[int] = []
        for index, value in enumerate(values[:, column]):
            levels.append(float(value))
            weights.append(1)
            starts.append(index)
            ends.append(index)
            while len(levels) > 1 and levels[-2] > levels[-1]:
                weight = weights[-2] + weights[-1]
                level = (weights[-2] * levels[-2] + weights[-1] * levels[-1]) / weight
                levels[-2:] = [level]
                weights[-2:] = [weight]
                starts[-2:] = [starts[-2]]
                ends[-2:] = [ends[-1]]
        for level, start, end in zip(levels, starts, ends):
            projected[start : end + 1, column] = level
    return projected


def _surface_data(input_path: str | Path) -> tuple[str, np.ndarray, ...]:
    data = pd.read_parquet(input_path)
    required = {
        "symbol", "expiration", "calibration_used", "market_iv", "sabr_iv",
        "strike", "forward", "T", "alpha", "beta", "rho", "nu",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Colonne mancanti: {', '.join(sorted(missing))}")
    data = data[data["calibration_used"]].dropna(subset=["market_iv", "sabr_iv"])
    if len(data) < 3:
        raise RuntimeError("Dati insufficienti per la superficie.")
    if data["symbol"].nunique() != 1:
        raise ValueError("La superficie può contenere un solo ticker")

    symbol = data["symbol"].iloc[0]
    market_x = (data["strike"] / data["forward"]).to_numpy()
    market_y = data["T"].to_numpy()
    market_z = 100.0 * data["market_iv"].to_numpy()
    lower, upper = max(0.85, market_x.min()), min(1.15, market_x.max())
    if lower >= upper:
        raise RuntimeError("Intervallo di moneyness insufficiente per la superficie.")
    x_grid = np.linspace(lower, upper, 100)
    surface_x, surface_y, surface_z = [], [], []
    for _, group in data.groupby("expiration", sort=True):
        row = group.iloc[0]
        surface_x.append(x_grid)
        surface_y.append(np.full_like(x_grid, row["T"]))
        surface_z.append(
            100.0
            * sabr_iv(
                row["forward"],
                row["forward"] * x_grid,
                row["T"],
                row["alpha"],
                row["beta"],
                row["rho"],
                row["nu"],
            )
        )
    return (
        symbol,
        market_x,
        market_y,
        market_z,
        np.asarray(surface_x),
        np.asarray(surface_y),
        np.asarray(surface_z),
    )


def _smooth_surface_data(
    input_path: str | Path,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Interpola in T la varianza totale delle slice senza estrapolare.

    La regressione isotona è la minima correzione L2 che rende non decrescente
    la varianza totale a K/F costante. È una convenzione di visualizzazione,
    non una dinamica SABR multi-scadenza.
    """
    symbol, _, _, _, slice_x, slice_t, slice_iv = _surface_data(input_path)
    times = slice_t[:, 0]
    order = np.argsort(times)
    times, slice_iv = times[order], slice_iv[order] / 100.0
    if len(times) < 2 or np.any(np.diff(times) <= 0.0):
        raise RuntimeError("Servono almeno due maturity distinte per interpolare la superficie.")

    total_variance = _isotonic_columns(slice_iv**2 * times[:, None])
    dense_t = np.linspace(times[0], times[-1], 120)
    dense_variance = PchipInterpolator(times, total_variance, axis=0)(dense_t)
    dense_iv = 100.0 * np.sqrt(np.maximum(dense_variance, 0.0) / dense_t[:, None])
    x = np.tile(slice_x[0], (len(dense_t), 1))
    maturity = np.broadcast_to(dense_t[:, None], x.shape)
    return symbol, x, maturity, dense_iv


def _save_static(
    symbol: str,
    x: np.ndarray,
    maturity: np.ndarray,
    volatility: np.ndarray,
    output_path: str | Path,
    title: str,
    market: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> None:
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")
    surface = ax.plot_surface(
        x, maturity, volatility, cmap="viridis", alpha=0.85, linewidth=0, antialiased=True
    )
    if market is not None:
        market_x, market_t, market_iv = market
        ax.scatter(
            market_x, market_t, market_iv, c=market_iv, cmap="plasma",
            s=10, alpha=0.5, label="Market IV",
        )
        ax.legend(loc="upper left")
    ax.set(xlabel="Strike / Forward", ylabel="Maturity (years)", zlabel="IV (%)")
    ax.set_title(f"{symbol} {title}")
    ax.view_init(**MATPLOTLIB_VIEW)
    ax.set_box_aspect((1.35, 1.0, 0.8))
    fig.colorbar(surface, ax=ax, shrink=0.65, pad=0.1, label="SABR IV (%)")
    fig.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=200)
    if "agg" not in plt.get_backend().lower():
        plt.show()
    plt.close(fig)
    print(f"Superficie salvata in: {destination}")


def _save_interactive(
    symbol: str,
    x: np.ndarray,
    maturity: np.ndarray,
    volatility: np.ndarray,
    output_path: str | Path,
    title: str,
    market: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> None:
    traces = [
        go.Surface(
            x=x, y=maturity, z=volatility, colorscale="Viridis", opacity=0.85,
            colorbar={"title": "SABR IV (%)"}, name="SABR",
            hovertemplate=(
                "Moneyness: %{x:.3f}<br>T: %{y:.3f}<br>IV: %{z:.2f}%<extra></extra>"
            ),
        )
    ]
    if market is not None:
        market_x, market_t, market_iv = market
        traces.append(
            go.Scatter3d(
                x=market_x, y=market_t, z=market_iv, mode="markers",
                marker={"size": 3, "color": market_iv, "colorscale": "Plasma"},
                name="Market IV",
                hovertemplate=(
                    "Moneyness: %{x:.3f}<br>T: %{y:.3f}<br>IV: %{z:.2f}%<extra></extra>"
                ),
            )
        )
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"{symbol} {title}", template="plotly_white",
        scene={
            "xaxis_title": "Strike / Forward",
            "yaxis_title": "Maturity (years)",
            "zaxis_title": "Implied volatility (%)",
            "camera": PLOTLY_CAMERA,
        },
        margin={"l": 0, "r": 0, "t": 45, "b": 0},
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(destination, include_plotlyjs=True, auto_open=False)
    print(f"Superficie interattiva salvata in: {destination}")


def plot_surface(input_path: str | Path, output_path: str | Path = "data/sabr_surface.png") -> None:
    """Superficie delle slice SABR con marker di mercato."""
    symbol, mx, mt, mv, x, maturity, volatility = _surface_data(input_path)
    _save_static(symbol, x, maturity, volatility, output_path, "SABR volatility slices", (mx, mt, mv))


def plot_surface_interactive(
    input_path: str | Path, output_path: str | Path = "data/sabr_surface.html"
) -> None:
    """Superficie ruotabile delle slice SABR con marker di mercato."""
    symbol, mx, mt, mv, x, maturity, volatility = _surface_data(input_path)
    _save_interactive(
        symbol, x, maturity, volatility, output_path, "SABR volatility slices", (mx, mt, mv)
    )


def plot_surface_smooth(
    input_path: str | Path, output_path: str | Path = "data/sabr_surface_smooth.png"
) -> None:
    """Superficie continua senza marker di mercato."""
    symbol, x, maturity, volatility = _smooth_surface_data(input_path)
    _save_static(symbol, x, maturity, volatility, output_path, "continuous SABR surface")


def plot_surface_smooth_interactive(
    input_path: str | Path, output_path: str | Path = "data/sabr_surface_smooth.html"
) -> None:
    """Superficie continua ruotabile senza marker di mercato."""
    symbol, x, maturity, volatility = _smooth_surface_data(input_path)
    _save_interactive(symbol, x, maturity, volatility, output_path, "continuous SABR surface")
