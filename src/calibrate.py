"""Calibra i parametri SABR sulla market smile di una scadenza."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

try:
    from .black_scholes import black_price
    from .sabr import sabr_iv
except ImportError:  # esecuzione diretta: python src/calibrate.py
    from black_scholes import black_price
    from sabr import sabr_iv


def check_static_arbitrage(
    strikes: np.ndarray, call_prices: np.ndarray, discount_factor: float
) -> bool:
    """Controlla vertical-spread bounds e convessità su una griglia equispaziata."""
    strikes = np.asarray(strikes, float)
    call_prices = np.asarray(call_prices, float)
    spacing = np.diff(strikes)
    if (
        strikes.ndim != 1
        or strikes.shape != call_prices.shape
        or len(strikes) < 3
        or not np.all(np.isfinite(call_prices))
        or np.any(spacing <= 0.0)
        or not np.allclose(spacing, spacing[0])
        or discount_factor <= 0.0
    ):
        raise ValueError("Griglia o prezzi non validi per il controllo di arbitraggio")
    slopes = np.diff(call_prices) / spacing
    tolerance = 1e-10
    return bool(
        np.all(slopes <= tolerance)
        and np.all(slopes >= -discount_factor - tolerance)
        and np.all(np.diff(slopes) >= -tolerance)
    )


def calibrate(
    input_path: str = "data/options_iv.parquet",
    output_path: str = "data/options_calibrated.parquet",
    beta: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Calibra SABR e restituisce dati arricchiti, parametri e RMSE."""
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta deve essere compreso tra 0 e 1")
    source = Path(input_path)
    if not source.exists():
        raise FileNotFoundError(f"File non trovato: {source}")

    required = {
        "expiration", "forward", "strike", "T", "market_iv", "discount_factor",
        "mid", "bid", "ask", "option_type",
    }
    raw = pd.read_parquet(source)
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Colonne mancanti: {', '.join(sorted(missing))}")
    options = raw.dropna(subset=list(required)).copy()
    if options.empty:
        raise RuntimeError("Nessun dato valido per la calibrazione.")

    groups = list(options.groupby("expiration", sort=True))
    calibrated = []
    summaries = []
    for expiration, group in groups:
        fitted, params, rmse = _fit_smile(group, beta)
        calibrated.append(fitted)
        summaries.append(
            {
                "expiration": expiration,
                **params,
                "rmse": rmse,
                "price_rmse": float(fitted["price_rmse"].iloc[0]),
                "static_arbitrage_ok": bool(fitted["static_arbitrage_ok"].iloc[0]),
                "spread_rmse": float(fitted["spread_rmse"].iloc[0]),
                "jacobian_condition": float(fitted["jacobian_condition"].iloc[0]),
                "parameter_at_bound": bool(fitted["parameter_at_bound"].iloc[0]),
                "inside_spread_pct": float(fitted["inside_spread_pct"].iloc[0]),
                "asymptotic_scale": float(fitted["asymptotic_scale"].iloc[0]),
                "n_used": int(fitted["calibration_used"].sum()),
            }
        )
    options = pd.concat(calibrated, ignore_index=True)
    summary = pd.DataFrame(summaries)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    options.to_parquet(destination, index=False)
    global_rmse = float(
        np.sqrt(np.average(summary["rmse"] ** 2, weights=summary["n_used"]))
    )
    return options, summary, global_rmse


def _fit_smile(options: pd.DataFrame, beta: float) -> tuple[pd.DataFrame, dict[str, float], float]:
    """Calibra una scadenza direttamente sui prezzi mid."""
    options = options.copy()
    if not set(options["option_type"]).issubset({"call", "put"}):
        raise ValueError("option_type deve contenere soltanto call o put")
    for column in ("forward", "T", "discount_factor"):
        values = options[column].dropna().to_numpy(float)
        if not len(values) or not np.allclose(values, values[0], rtol=1e-10, atol=1e-12):
            raise ValueError(f"{column} deve essere costante per scadenza")
    forward = float(options["forward"].iloc[0])
    options["calibration_used"] = (
        options["strike"].between(0.8 * forward, 1.2 * forward)
        & (((options["option_type"] == "put") & (options["strike"] < forward))
           | ((options["option_type"] == "call") & (options["strike"] >= forward)))
    )
    fit = options[options["calibration_used"]].copy()
    if len(fit) < 10:
        raise RuntimeError("Troppi pochi contratti OTM per calibrare SABR.")
    strikes = fit["strike"].to_numpy(float)
    maturities = fit["T"].to_numpy(float)
    market_iv = fit["market_iv"].to_numpy(float)
    discount = fit["discount_factor"].to_numpy(float)
    market_price = fit["mid"].to_numpy(float)
    option_types = fit["option_type"].to_numpy()
    price_scale = np.maximum(
        0.5 * (fit["ask"] - fit["bid"]).to_numpy(float),
        1e-5 * forward,
    )
    atm_index = np.argmin(np.abs(np.log(strikes / forward)))
    atm_iv = float(market_iv[atm_index])
    alpha_hat0 = atm_iv

    def black_prices(volatility: np.ndarray) -> np.ndarray:
        return black_price(
            forward, strikes, maturities, discount, volatility, option_types
        )

    def residuals(params: np.ndarray) -> np.ndarray:
        alpha_hat, rho, nu = params
        alpha = alpha_hat * forward ** (1.0 - beta)
        model_iv = sabr_iv(forward, strikes, maturities, alpha, beta, rho, nu)
        return (black_prices(model_iv) - market_price) / price_scale

    starts = (
        [alpha_hat0, -0.7, 0.5],
        [alpha_hat0, -0.3, 1.0],
        [alpha_hat0, 0.0, 2.0],
        [alpha_hat0, 0.3, 1.0],
    )
    lower = np.array([1e-4, -0.999, 0.0])
    upper = np.array([3.0, 0.999, 5.0])
    results = [
        least_squares(
            residuals,
            x0=start,
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=1.0,
            x_scale="jac",
            max_nfev=5000,
        )
        for start in starts
    ]
    successful = [
        candidate for candidate in results if candidate.success and np.isfinite(candidate.cost)
    ]
    if not successful:
        raise RuntimeError("La calibrazione SABR non è convergente.")
    result = min(successful, key=lambda item: item.cost)
    alpha_hat, rho, nu = result.x
    alpha = alpha_hat * forward ** (1.0 - beta)
    options["sabr_iv"] = sabr_iv(
        forward,
        options["strike"].to_numpy(float),
        options["T"].to_numpy(float),
        alpha,
        beta,
        rho,
        nu,
    )
    options["sabr_error"] = options["sabr_iv"] - options["market_iv"]
    options["sabr_price"] = black_price(
        forward,
        options["strike"].to_numpy(float),
        options["T"].to_numpy(float),
        options["discount_factor"].to_numpy(float),
        options["sabr_iv"].to_numpy(float),
        options["option_type"].to_numpy(),
    )
    options["price_error"] = options["sabr_price"] - options["mid"]
    grid_strikes = np.linspace(0.8 * forward, 1.2 * forward, 401)
    grid_iv = sabr_iv(
        forward, grid_strikes, maturities[0], alpha, beta, rho, nu
    )
    grid_calls = black_price(
        forward, grid_strikes, maturities[0], discount[0], grid_iv, "call"
    )
    static_arbitrage_ok = check_static_arbitrage(grid_strikes, grid_calls, discount[0])
    if not static_arbitrage_ok:
        raise RuntimeError("La smile SABR calibrata viola l'arbitraggio statico nel dominio 80%-120%")
    rmse = float(np.sqrt(np.mean(options.loc[options["calibration_used"], "sabr_error"] ** 2)))
    price_rmse = float(
        np.sqrt(np.mean(options.loc[options["calibration_used"], "price_error"] ** 2))
    )
    standardized_error = (
        options.loc[options["calibration_used"], "price_error"].to_numpy() / price_scale
    )
    spread_rmse = float(np.sqrt(np.mean(standardized_error**2)))
    used = options["calibration_used"]
    inside_spread_pct = float(
        ((options.loc[used, "sabr_price"] >= options.loc[used, "bid"])
         & (options.loc[used, "sabr_price"] <= options.loc[used, "ask"])).mean()
    )
    singular_values = np.linalg.svd(result.jac, compute_uv=False)
    jacobian_condition = float(
        singular_values[0] / singular_values[-1] if singular_values[-1] > 0 else np.inf
    )
    parameter_at_bound = bool(
        np.any(np.isclose(result.x, lower, rtol=0.0, atol=1e-5))
        or np.any(np.isclose(result.x, upper, rtol=0.0, atol=1e-5))
    )
    params = {"alpha": float(alpha), "beta": beta, "rho": float(rho), "nu": float(nu)}

    for name, value in params.items():
        options[name] = value
    options["rmse"] = rmse
    options["price_rmse"] = price_rmse
    options["price_error_half_spread"] = np.nan
    options.loc[used, "price_error_half_spread"] = standardized_error
    options["spread_rmse"] = spread_rmse
    options["inside_spread_pct"] = inside_spread_pct
    options["static_arbitrage_ok"] = static_arbitrage_ok
    options["jacobian_condition"] = jacobian_condition
    options["parameter_at_bound"] = parameter_at_bound
    options["optimizer_nfev"] = result.nfev
    options["asymptotic_scale"] = max(alpha_hat, nu) * np.sqrt(maturities[0])
    return options, params, rmse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/options_iv.parquet")
    parser.add_argument("--output", default="data/options_calibrated.parquet")
    parser.add_argument("--beta", type=float, default=0.5)
    args = parser.parse_args()

    options, summary, rmse = calibrate(args.input, args.output, args.beta)
    print(f"Contratti calibrati: {len(options)}")
    print(summary.to_string(index=False))
    print(f"RMSE globale: {rmse:.4%}")
    print(f"Salvato in: {args.output}")


if __name__ == "__main__":
    main()
