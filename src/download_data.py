"""Scarica e pulisce una option chain da Yahoo Finance."""

from __future__ import annotations

import argparse
from datetime import date, datetime
from pathlib import Path
import warnings
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf


def current_market_date() -> date:
    """Data civile del mercato USA, usata come valuation date."""
    return datetime.now(ZoneInfo("America/New_York")).date()


def choose_expiration(
    expirations: tuple[str, ...],
    min_days: int = 30,
    max_days: int = 90,
) -> tuple[str, int]:
    """Seleziona la scadenza più vicina a 60 giorni nel range indicato."""
    if min_days <= 0 or max_days < min_days:
        raise ValueError("Intervallo di scadenza non valido")
    today = current_market_date()
    candidates = []
    for value in expirations:
        expiry = datetime.strptime(value, "%Y-%m-%d").date()
        days = (expiry - today).days
        if min_days <= days <= max_days:
            candidates.append((abs(days - 60), value, days))

    if not candidates:
        raise RuntimeError(
            f"Nessuna scadenza tra {min_days} e {max_days} giorni. "
            "Modifica l'intervallo o controlla le scadenze disponibili."
        )

    _, expiration, days = min(candidates)
    return expiration, days


def clean_chain(chain: pd.DataFrame, option_type: str, max_spread: float = 0.20) -> pd.DataFrame:
    """Applica filtri di liquidità e aggiunge mid price e spread relativo."""
    required = {"strike", "bid", "ask", "openInterest", "volume", "contractSymbol"}
    missing = required.difference(chain.columns)
    if missing:
        raise ValueError(f"Colonne Yahoo mancanti: {', '.join(sorted(missing))}")
    if option_type not in {"call", "put"} or max_spread <= 0.0:
        raise ValueError("Tipo di opzione o spread massimo non valido")
    result = chain.copy()
    result.insert(0, "option_type", option_type)
    result["mid"] = (result["bid"] + result["ask"]) / 2.0
    result["spread_pct"] = (result["ask"] - result["bid"]) / result["mid"]
    result = result[
        (result["strike"] > 0)
        & (result["bid"] > 0)
        & (result["ask"] > 0)
        & (result["ask"] >= result["bid"])
        & (result["mid"] > 0)
        & ((result["openInterest"].fillna(0) + result["volume"].fillna(0)) > 0)
        & (result["spread_pct"] <= max_spread)
    ].copy()
    return result.sort_values("strike").reset_index(drop=True)


def select_option_series(options: pd.DataFrame) -> pd.DataFrame:
    """Separa serie con settlement diverso e conserva la più liquida."""
    required = {"contractSymbol", "openInterest", "volume", "strike"}
    missing = required.difference(options.columns)
    if missing:
        raise ValueError(f"Colonne mancanti: {', '.join(sorted(missing))}")
    if options.empty:
        return options.assign(option_series=pd.Series(dtype="string"))
    result = options.copy()
    result["option_series"] = result["contractSymbol"].str.extract(r"^([A-Za-z]+)")[0]
    if result["option_series"].isna().any():
        raise RuntimeError("Impossibile identificare la serie dai contract symbol.")
    liquidity = result.assign(
        _liquidity=result["openInterest"].fillna(0) + result["volume"].fillna(0)
    ).groupby("option_series").agg(score=("_liquidity", "sum"), contracts=("strike", "size"))
    selected = liquidity.sort_values(["score", "contracts"], ascending=False).index[0]
    return result[result["option_series"] == selected].reset_index(drop=True)


def reference_rate(rate: float | None = None) -> tuple[float, str]:
    """Restituisce tasso continuo e fonte; usa il 13-week T-bill come proxy flat."""
    if rate is not None:
        if not np.isfinite(rate):
            raise ValueError("Il tasso deve essere finito")
        return float(rate), "user_flat_continuous"
    try:
        close = yf.Ticker("^IRX").history(period="5d")["Close"].dropna()
        if not close.empty:
            # ^IRX e' un bank-discount yield annualizzato su base 360.
            bank_yield = float(close.iloc[-1]) / 100.0
            bill_days = 91.0
            bill_price = 1.0 - bank_yield * bill_days / 360.0
            if bill_price > 0:
                return float(-np.log(bill_price) * 365.0 / bill_days), "^IRX_13w_flat"
    except Exception as exc:
        warnings.warn(f"Download ^IRX fallito ({exc}); uso fallback 4%.", RuntimeWarning)
    warnings.warn("Uso il tasso continuo flat di fallback 4%.", RuntimeWarning)
    return 0.04, "fallback_flat_4pct"


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Mediana pesata per stime robuste di put-call parity."""
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    return float(values[np.searchsorted(np.cumsum(weights), 0.5 * weights.sum())])


def estimate_forward(
    options: pd.DataFrame, spot: float, maturity: float, rate: float
) -> tuple[float, float, int, float]:
    """Stima il forward dalla put-call parity con discount factor esterno."""
    if spot <= 0.0 or maturity <= 0.0 or not np.isfinite(rate):
        raise ValueError("Spot, maturity o tasso non validi")
    paired = options.pivot_table(
        index="strike", columns="option_type", values=["bid", "ask", "mid"], aggfunc="mean"
    )
    paired = paired.dropna()
    paired = paired.loc[(paired.index >= 0.8 * spot) & (paired.index <= 1.2 * spot)]
    if len(paired) < 3:
        raise RuntimeError("Impossibile stimare il forward: servono almeno tre coppie call/put.")

    discount_factor = float(np.exp(-rate * maturity))
    strikes = paired.index.to_numpy(float)
    forwards = strikes + (
        paired[("mid", "call")].to_numpy(float)
        - paired[("mid", "put")].to_numpy(float)
    ) / discount_factor
    quote_width = (
        paired[("ask", "call")].to_numpy(float)
        - paired[("bid", "call")].to_numpy(float)
        + paired[("ask", "put")].to_numpy(float)
        - paired[("bid", "put")].to_numpy(float)
    ) / discount_factor
    weights = 1.0 / np.maximum(quote_width, 1e-8)
    median = _weighted_median(forwards, weights)
    residuals = forwards - median
    mad = _weighted_median(np.abs(residuals), weights)
    threshold = max(3.0 * 1.4826 * mad, 1e-10 * max(1.0, abs(median)))
    keep = np.abs(residuals) <= threshold
    forwards = forwards[keep]
    weights = weights[keep]
    forward = _weighted_median(forwards, weights)
    dispersion = 1.4826 * _weighted_median(np.abs(forwards - forward), weights)
    if not 0 < discount_factor <= 1.1 or forward <= 0:
        raise RuntimeError("Stima forward/discount factor non valida.")
    return forward, discount_factor, len(forwards), dispersion


def get_spot(ticker: yf.Ticker, symbol: str) -> float:
    """Restituisce l'ultimo close disponibile del sottostante."""
    history = ticker.history(period="5d", auto_adjust=False)
    close = history["Close"].dropna() if not history.empty else pd.Series(dtype=float)
    if close.empty:
        raise RuntimeError(f"Impossibile ottenere il prezzo spot di {symbol}.")
    return float(close.iloc[-1])


def prepare_expiration(
    ticker: yf.Ticker,
    symbol: str,
    expiration: str,
    days_to_expiry: int,
    spot: float,
    rate: float,
    rate_source: str,
    include_timestamp: bool = False,
) -> pd.DataFrame:
    """Scarica, pulisce e arricchisce una singola scadenza."""
    chain = ticker.option_chain(expiration)
    options = pd.concat(
        [
            clean_chain(contracts, option_type)
            for option_type, contracts in (("call", chain.calls), ("put", chain.puts))
        ],
        ignore_index=True,
    )
    if options.empty:
        raise RuntimeError("La chain è vuota dopo i filtri di liquidità.")
    options = select_option_series(options)

    maturity = days_to_expiry / 365.0
    forward, discount_factor, forward_pairs, forward_mad = estimate_forward(
        options, spot, maturity, rate
    )
    metadata = [
        ("symbol", symbol.upper()),
        ("expiration", pd.Timestamp(expiration)),
        ("valuation_date", pd.Timestamp(expiration) - pd.Timedelta(days=days_to_expiry)),
        ("days_to_expiry", days_to_expiry),
        ("T", maturity),
        ("spot", spot),
        ("forward", forward),
        ("discount_factor", discount_factor),
        ("rate", rate),
        ("rate_source", rate_source),
        ("forward_pairs", forward_pairs),
        ("forward_mad", forward_mad),
    ]
    for position, (column, value) in enumerate(metadata):
        options.insert(position, column, value)
    if include_timestamp:
        options.insert(len(metadata), "download_timestamp", pd.Timestamp.now(tz="UTC"))
    return options


def download_and_clean(
    symbol: str = "^SPX",
    min_days: int = 30,
    max_days: int = 90,
    rate: float | None = None,
    output: str = "data/options_clean.parquet",
) -> pd.DataFrame:
    """Scarica, pulisce e salva la chain per una singola scadenza."""
    ticker = yf.Ticker(symbol.upper())
    expirations = tuple(ticker.options)
    if not expirations:
        raise RuntimeError(f"Yahoo Finance non ha restituito scadenze per {symbol}.")

    expiration, days_to_expiry = choose_expiration(expirations, min_days, max_days)
    rate, rate_source = reference_rate(rate)
    spot = get_spot(ticker, symbol)
    options = prepare_expiration(
        ticker, symbol, expiration, days_to_expiry, spot, rate, rate_source,
        include_timestamp=True,
    )
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    options.to_parquet(output_path, index=False)
    return options


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="^SPX")
    parser.add_argument("--min-days", type=int, default=30)
    parser.add_argument("--max-days", type=int, default=90)
    parser.add_argument("--rate", type=float, default=None)
    parser.add_argument("--output", default="data/options_clean.parquet")
    args = parser.parse_args()

    dataframe = download_and_clean(
        symbol=args.symbol,
        min_days=args.min_days,
        max_days=args.max_days,
        rate=args.rate,
        output=args.output,
    )
    print(f"Scadenza selezionata: {dataframe['expiration'].iloc[0].date()}")
    print(f"Spot: {dataframe['spot'].iloc[0]:.2f}")
    print(f"Forward: {dataframe['forward'].iloc[0]:.2f}")
    print(f"T: {dataframe['T'].iloc[0]:.6f} anni")
    print(f"Contratti dopo i filtri: {len(dataframe)}")
    print(dataframe.groupby("option_type").size().to_string())
    print(f"Salvato in: {args.output}")


if __name__ == "__main__":
    main()
