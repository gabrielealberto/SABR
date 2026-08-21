"""Formula lognormal HKLW (2002) per la implied volatility SABR."""

from __future__ import annotations

import numpy as np


def sabr_iv(
    forward: float,
    strike: float | np.ndarray,
    maturity: float | np.ndarray,
    alpha: float,
    beta: float = 0.5,
    rho: float = -0.3,
    nu: float = 0.5,
) -> float | np.ndarray:
    """Restituisce la volatilità implicita SABR secondo Hagan.

    ``strike`` e ``maturity`` possono essere scalari o array broadcastabili.
    """
    if forward <= 0 or alpha <= 0 or nu < 0 or not 0 <= beta <= 1 or abs(rho) >= 1:
        raise ValueError("Parametri SABR non validi")

    strike = np.asarray(strike, dtype=float)
    maturity = np.asarray(maturity, dtype=float)
    if np.any(strike <= 0) or np.any(maturity <= 0):
        raise ValueError("Strike e maturity devono essere positivi")

    one_minus_beta = 1.0 - beta
    log_fk = np.log(forward / strike)
    fk = forward * strike
    fk_beta = fk ** (one_minus_beta / 2.0)
    z = (nu / alpha) * fk_beta * log_fk
    x_z = np.log((np.sqrt(1.0 - 2.0 * rho * z + z**2) + z - rho) / (1.0 - rho))

    # La serie evita la cancellazione numerica nell'intorno ATM (z = 0).
    small = np.abs(z) < 1e-5
    z_over_x = np.asarray(
        1.0 - 0.5 * rho * z + (2.0 - 3.0 * rho**2) * z**2 / 12.0,
        dtype=float,
    )
    np.divide(z, x_z, out=z_over_x, where=~small)
    log_adjustment = 1.0 + one_minus_beta**2 * log_fk**2 / 24.0
    log_adjustment += one_minus_beta**4 * log_fk**4 / 1920.0
    leading = alpha / (fk_beta * log_adjustment) * z_over_x
    correction = (
        one_minus_beta**2 * alpha**2 / (24.0 * fk ** one_minus_beta)
        + rho * beta * nu * alpha / (4.0 * fk_beta)
        + (2.0 - 3.0 * rho**2) * nu**2 / 24.0
    )
    result = leading * (1.0 + correction * maturity)
    if np.any(~np.isfinite(result)) or np.any(result <= 0):
        raise ValueError("La formula SABR ha prodotto volatilita non valide")
    return float(result) if result.ndim == 0 else result
