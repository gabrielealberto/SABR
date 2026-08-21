"""Calcola la implied volatility Black-Scholes dalla option chain pulita."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr


def black_price(
    forward: float | np.ndarray,
    strike: float | np.ndarray,
    maturity: float | np.ndarray,
    discount_factor: float | np.ndarray,
    volatility: float | np.ndarray,
    option_type: str | np.ndarray,
) -> float | np.ndarray:
    """Prezzo Black-76 europeo, scalare o vettoriale."""
    forward = np.asarray(forward, dtype=float)
    strike = np.asarray(strike, dtype=float)
    maturity = np.asarray(maturity, dtype=float)
    discount = np.asarray(discount_factor, dtype=float)
    volatility = np.asarray(volatility, dtype=float)
    if np.any(forward <= 0) or np.any(strike <= 0) or np.any(maturity <= 0):
        raise ValueError("Forward, strike e maturity devono essere positivi")
    if np.any(volatility <= 0) or np.any(discount <= 0):
        raise ValueError("Volatilita e discount factor devono essere positivi")
    d1 = (np.log(forward / strike) + 0.5 * volatility**2 * maturity) / (
        volatility * np.sqrt(maturity)
    )
    d2 = d1 - volatility * np.sqrt(maturity)
    call = discount * (forward * ndtr(d1) - strike * ndtr(d2))
    put = discount * (strike * ndtr(-d2) - forward * ndtr(-d1))
    types = np.asarray(option_type)
    if np.any(~np.isin(types, ["call", "put"])):
        raise ValueError("Tipo di opzione non riconosciuto")
    result = np.where(types == "call", call, put)
    return float(result) if result.ndim == 0 else result


def implied_volatility(
    price: float,
    forward: float,
    strike: float,
    maturity: float,
    option_type: str,
    discount_factor: float,
) -> float:
    """Inverte il prezzo Black-76 usando il metodo di Brent."""
    if option_type not in {"call", "put"}:
        raise ValueError(f"Tipo di opzione non riconosciuto: {option_type}")

    if maturity <= 0 or forward <= 0 or strike <= 0:
        return np.nan
    discount = float(discount_factor)
    if not np.isfinite(discount) or discount <= 0:
        return np.nan
    discount_strike = strike * discount
    lower = (
        max(discount * (forward - strike), 0.0)
        if option_type == "call"
        else max(discount * (strike - forward), 0.0)
    )
    upper = discount * forward if option_type == "call" else discount_strike
    if not np.isfinite(price) or price <= lower or price >= upper:
        return np.nan

    def error(volatility: float) -> float:
        return black_price(
            forward, strike, maturity, discount, volatility, option_type
        ) - price

    try:
        return float(brentq(error, 1e-6, 5.0))
    except ValueError:
        return np.nan


def implied_volatility_vectorized(
    price: np.ndarray,
    forward: np.ndarray,
    strike: np.ndarray,
    maturity: np.ndarray,
    option_type: np.ndarray,
    discount_factor: np.ndarray,
) -> np.ndarray:
    """Inversione Black-76 vettoriale tramite bisezione monotona."""
    price, forward, strike, maturity, discount = np.broadcast_arrays(
        np.asarray(price, float),
        np.asarray(forward, float),
        np.asarray(strike, float),
        np.asarray(maturity, float),
        np.asarray(discount_factor, float),
    )
    option_type = np.broadcast_to(np.asarray(option_type), price.shape)
    if np.any(~np.isin(option_type, ["call", "put"])):
        raise ValueError("Tipo di opzione non riconosciuto")
    intrinsic = discount * np.where(
        option_type == "call",
        np.maximum(forward - strike, 0.0),
        np.maximum(strike - forward, 0.0),
    )
    upper_price = discount * np.where(option_type == "call", forward, strike)
    valid = (
        np.isfinite(price)
        & np.isfinite(forward)
        & np.isfinite(strike)
        & np.isfinite(maturity)
        & np.isfinite(discount)
        & (forward > 0.0)
        & (strike > 0.0)
        & (maturity > 0.0)
        & (discount > 0.0)
        & (price > intrinsic)
        & (price < upper_price)
    )
    result = np.full(price.shape, np.nan)
    if not valid.any():
        return result

    target = price[valid]
    fwd = forward[valid]
    strikes = strike[valid]
    times = maturity[valid]
    discounts = discount[valid]
    types = option_type[valid]
    indices = np.flatnonzero(valid)
    max_volatility = 10.0
    bracketed = black_price(
        fwd, strikes, times, discounts, np.full(target.shape, max_volatility), types
    ) >= target
    target, fwd, strikes, times, discounts, types = (
        array[bracketed]
        for array in (target, fwd, strikes, times, discounts, types)
    )
    indices = indices[bracketed]
    if not len(indices):
        return result
    low = np.full(target.shape, 1e-8)
    high = np.full(target.shape, max_volatility)
    for _ in range(50):
        middle = 0.5 * (low + high)
        model = black_price(fwd, strikes, times, discounts, middle, types)
        below = model < target
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    result.flat[indices] = 0.5 * (low + high)
    return result


def add_implied_volatility(
    input_path: str = "data/options_clean.parquet",
    output_path: str = "data/options_iv.parquet",
) -> pd.DataFrame:
    """Aggiunge ``market_iv`` e salva la chain arricchita."""
    source = Path(input_path)
    if not source.exists():
        raise FileNotFoundError(f"File non trovato: {source}")

    options = pd.read_parquet(source).copy()
    required = {"mid", "forward", "strike", "T", "option_type", "discount_factor"}
    missing = required.difference(options.columns)
    if missing:
        raise ValueError(f"Colonne mancanti: {', '.join(sorted(missing))}")
    options["market_iv"] = implied_volatility_vectorized(
        options["mid"].to_numpy(),
        options["forward"].to_numpy(),
        options["strike"].to_numpy(),
        options["T"].to_numpy(),
        options["option_type"].to_numpy(),
        options["discount_factor"].to_numpy(),
    )
    options = options.dropna(subset=["market_iv"]).reset_index(drop=True)
    if options.empty:
        raise RuntimeError("Nessuna implied volatility calcolabile.")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    options.to_parquet(destination, index=False)
    return options


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/options_clean.parquet")
    parser.add_argument("--output", default="data/options_iv.parquet")
    args = parser.parse_args()

    options = add_implied_volatility(args.input, args.output)
    print(f"Contratti con IV valida: {len(options)}")
    print(f"IV media: {options['market_iv'].mean():.2%}")
    print(f"Salvato in: {args.output}")


if __name__ == "__main__":
    main()
