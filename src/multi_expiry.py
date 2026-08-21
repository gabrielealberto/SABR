"""Download delle option chain su più scadenze."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import warnings

import pandas as pd
import yfinance as yf

try:
    from .download_data import current_market_date, get_spot, prepare_expiration, reference_rate
except ImportError:  # esecuzione diretta: python src/multi_expiry.py
    from download_data import current_market_date, get_spot, prepare_expiration, reference_rate


def download_expirations(
    symbol: str = "^SPX",
    min_days: int = 30,
    max_days: int = 180,
    rate: float | None = None,
    output: str = "data/options_clean_all.parquet",
) -> pd.DataFrame:
    """Scarica tutte le scadenze comprese nel range indicato."""
    ticker = yf.Ticker(symbol.upper())
    today = current_market_date()
    spot = get_spot(ticker, symbol)
    rate, rate_source = reference_rate(rate)
    rows = []

    for expiration in ticker.options:
        days = (datetime.strptime(expiration, "%Y-%m-%d").date() - today).days
        if not min_days <= days <= max_days:
            continue
        try:
            rows.append(
                prepare_expiration(
                    ticker, symbol, expiration, days, spot, rate, rate_source,
                    include_timestamp=True,
                )
            )
        except RuntimeError as exc:
            warnings.warn(f"Scadenza {expiration} ignorata: {exc}", RuntimeWarning)
            continue

    if not rows:
        raise RuntimeError("Nessuna scadenza valida nel range richiesto.")

    result = pd.concat(rows, ignore_index=True)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(destination, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="^SPX")
    parser.add_argument("--min-days", type=int, default=30)
    parser.add_argument("--max-days", type=int, default=180)
    parser.add_argument("--rate", type=float, default=None)
    parser.add_argument("--output", default="data/options_clean_all.parquet")
    args = parser.parse_args()
    download_expirations(
        symbol=args.symbol,
        min_days=args.min_days,
        max_days=args.max_days,
        rate=args.rate,
        output=args.output,
    )


if __name__ == "__main__":
    main()
