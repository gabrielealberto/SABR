"""Orchestratore della pipeline SABR."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.black_scholes import add_implied_volatility
from src.calibrate import calibrate
from src.download_data import download_and_clean
from src.multi_expiry import download_expirations
from src.plot import plot_smile
from src.surface import (
    plot_surface,
    plot_surface_interactive,
    plot_surface_smooth,
    plot_surface_smooth_interactive,
)


def run(
    symbol: str = "^SPX",
    output_dir: str = "data",
    beta: float = 0.5,
    rate: float | None = None,
) -> None:
    """Esegue l'intera pipeline per un ticker."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    clean_path = output / "options_clean.parquet"
    iv_path = output / "options_iv.parquet"
    calibrated_path = output / "options_calibrated.parquet"
    parameters_path = output / "sabr_parameters.parquet"
    plot_path = output / "sabr_smile.png"

    print(f"\n[1/4] Download e pulizia: {symbol}")
    clean = download_and_clean(symbol=symbol, rate=rate, output=str(clean_path))
    print(f"  {len(clean)} contratti, scadenza {clean['expiration'].iloc[0].date()}")

    print("[2/4] Calcolo implied volatility")
    iv = add_implied_volatility(str(clean_path), str(iv_path))
    print(f"  {len(iv)} IV valide")

    print("[3/4] Calibrazione SABR")
    calibrated, summary, rmse = calibrate(str(iv_path), str(calibrated_path), beta)
    summary.to_parquet(parameters_path, index=False)
    params = summary.iloc[0]
    print(f"  alpha={params['alpha']:.6f}, beta={params['beta']:.6f}, "
          f"rho={params['rho']:.6f}, nu={params['nu']:.6f}")
    print(f"  RMSE={rmse:.4%} su {calibrated['calibration_used'].sum()} contratti")
    print(f"  Price RMSE={calibrated['price_rmse'].iloc[0]:.4f}")

    print("[4/4] Grafico")
    plot_smile(str(calibrated_path), str(plot_path))
    print(f"\nCompletato: {plot_path}")


def run_all(
    symbol: str = "^SPX",
    output_dir: str = "data",
    beta: float = 0.5,
    rate: float | None = None,
) -> None:
    """Esegue la pipeline su tutte le scadenze tra 30 e 180 giorni."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    clean_path = output / "options_clean_all.parquet"
    iv_path = output / "options_iv_all.parquet"
    calibrated_path = output / "options_calibrated_all.parquet"
    parameters_path = output / "sabr_parameters_all.parquet"
    surface_path = output / "sabr_surface.png"
    interactive_path = output / "sabr_surface.html"
    smooth_path = output / "sabr_surface_smooth.png"
    smooth_interactive_path = output / "sabr_surface_smooth.html"

    print(f"\n[1/4] Download multi-scadenza: {symbol}")
    clean = download_expirations(symbol=symbol, rate=rate, output=str(clean_path))
    print(f"  {len(clean)} contratti, {clean['expiration'].nunique()} scadenze")
    print("[2/4] Calcolo implied volatility")
    iv = add_implied_volatility(str(clean_path), str(iv_path))
    print(f"  {len(iv)} IV valide")
    print("[3/4] Calibrazione SABR per scadenza")
    calibrated, summary, rmse = calibrate(str(iv_path), str(calibrated_path), beta)
    summary.to_parquet(parameters_path, index=False)
    print(f"  {len(summary)} scadenze, RMSE globale={rmse:.4%}")
    price_rmse = np.sqrt(
        np.average(summary["price_rmse"] ** 2, weights=summary["n_used"])
    )
    print(f"  Price RMSE globale={price_rmse:.4f}")
    spread_rmse = np.sqrt(
        np.average(summary["spread_rmse"] ** 2, weights=summary["n_used"])
    )
    print(f"  RMSE normalizzato per half-spread={spread_rmse:.4f}")
    inside = np.average(summary["inside_spread_pct"], weights=summary["n_used"])
    print(f"  Prezzi SABR dentro bid/ask={inside:.1%}")
    print(
        f"  Parametri sui bounds={summary['parameter_at_bound'].sum()}, "
        f"max cond(J)={summary['jacobian_condition'].max():.1f}"
    )
    print("[4/4] Superficie 3D")
    plot_surface(str(calibrated_path), str(surface_path))
    plot_surface_interactive(str(calibrated_path), str(interactive_path))
    plot_surface_smooth(str(calibrated_path), str(smooth_path))
    plot_surface_smooth_interactive(str(calibrated_path), str(smooth_interactive_path))
    print(f"\nCompletato: {surface_path}")
    print(f"Ruotabile nel browser: {interactive_path}")
    print(f"Continua senza marker: {smooth_path}")
    print(f"Continua e ruotabile: {smooth_interactive_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="^SPX", help="Ticker Yahoo Finance")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--rate", type=float, default=None, help="Tasso continuo flat")
    parser.add_argument("--all-expirations", action="store_true")
    args = parser.parse_args()
    (run_all if args.all_expirations else run)(
        args.symbol, args.output_dir, args.beta, args.rate
    )
