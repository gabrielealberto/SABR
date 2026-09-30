# SABR Volatility Calibration

Academic Python pipeline to download European option chains from Yahoo Finance, estimate forwards and implied volatilities, calibrate an HKLW SABR smile for each expiry, and generate 2D and 3D visualizations.

The default ticker is `^SPX`. The project uses Black-76 prices and selects a single option series (`SPX` or `SPXW`) per expiry to avoid mixing contracts with different settlement conventions.

The mathematical formulation, conventions and limitations are described in [`METHODOLOGY.md`](METHODOLOGY.md).

## Requirements

- Python 3.11
- Internet connection for Yahoo Finance data
- Dependencies pinned in [`requirements.txt`](requirements.txt) to reproduce the verified environment

Installation in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

Single expiry, selected as close as possible to 60 days within the 30-90 day range:

```powershell
python main.py --symbol ^SPX
```

All expiries between 30 and 180 days, including 3D surfaces:

```powershell
python main.py --symbol ^SPX --all-expirations
```

You can also set `beta` and a flat continuously compounded rate explicitly:

```powershell
python main.py --symbol ^SPX --all-expirations --beta 0.5 --rate 0.04
```

Available options:

```text
--symbol             Yahoo Finance ticker
--output-dir         output directory, default: data
--beta               fixed SABR beta, illustrative default: 0.5
--rate               flat annual continuous rate; if omitted, ^IRX is used
--all-expirations    calibrate all expiries in the 30-180 day range
```

## Pipeline

1. Download bid, ask, volume and open interest.
2. Filter invalid, illiquid quotes and quotes with a relative spread above 20%.
3. Separate option roots and keep the most liquid series.
4. Convert `^IRX` into a continuous rate or use the user-provided rate.
5. Estimate the forward with put-call parity and a robust MAD filter.
6. Invert Black-76 implied volatility through vectorized bisection.
7. Calibrate `alpha`, `rho` and `nu` directly on OTM prices; `beta` is fixed to avoid the identification issue with `alpha`.
8. Check parameter bounds, conditioning and static arbitrage over the 80-120% forward domain.
9. Generate smiles, SABR slices and a continuous surface interpolated on total variance.

## Outputs

Artifacts are written to `data/` and are not versioned:

| File | Description |
|---|---|
| `options_clean*.parquet` | Filtered chains, forwards and metadata |
| `options_iv*.parquet` | Chains with Black-76 implied volatility |
| `options_calibrated*.parquet` | Prices, SABR IVs, errors and diagnostics |
| `sabr_parameters*.parquet` | One parameter row per expiry |
| `sabr_smile.png` | Static smile for a single expiry |
| `sabr_surface.png` | SABR slice with market markers |
| `sabr_surface.html` | Interactive 3D surface with markers |
| `sabr_surface_smooth.png` | Continuous surface without markers |
| `sabr_surface_smooth.html` | Interactive continuous surface |

## Verification

The tests are not required to run the pipeline, but they are maintained to verify the stated mathematical properties and protect against regressions:

```powershell
python -m unittest discover -v
```

They cover Black-76 pricing, put-call parity, scalar and vectorized IV inversion, the HKLW reference value, the zero vol-of-vol limit, recovery of synthetic parameters, robust forward estimation, option-series separation, static arbitrage checks and isotonic regression.

## Structure

```text
main.py                  CLI orchestrator
src/download_data.py     download, filters, rate and forward estimation
src/black_scholes.py     Black-76 prices and implied volatility
src/sabr.py              lognormal SABR HKLW formula
src/calibrate.py         calibration and checks by expiry
src/multi_expiry.py      multi-expiry acquisition
src/plot.py              2D volatility smile
src/surface.py           static and interactive 3D surfaces
METHODOLOGY.md           equations, assumptions and theoretical limits
tests/                   mathematical and regression tests
data/                    generated outputs, excluded from Git
```

## Limitations

Yahoo Finance is not a professional synchronized market data feed. `^IRX` is a flat-rate proxy, not an OIS curve, and day count uses ACT/365 without modelling the exact settlement time.

HKLW is an asymptotic formula and does not guarantee global arbitrage freedom in the wings. The continuous surface is a visualization of calibrated slices: isotonic projection and PCHIP control total variance on the constant `K/F` grid, but they do not define a multi-expiry SABR dynamic or an arbitrage-free PDE solver.

This project is intended for study and reproducible research, not official pricing or live trading.
