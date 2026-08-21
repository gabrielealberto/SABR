import unittest

import numpy as np
import pandas as pd

from src.black_scholes import (
    black_price,
    implied_volatility,
    implied_volatility_vectorized,
)
from src.calibrate import _fit_smile, check_static_arbitrage
from src.download_data import estimate_forward, select_option_series
from src.sabr import sabr_iv
from src.surface import _isotonic_columns


class BlackTests(unittest.TestCase):
    def test_put_call_parity(self):
        forward, strike, maturity, discount, volatility = 105.0, 100.0, 0.7, 0.97, 0.22
        call = black_price(forward, strike, maturity, discount, volatility, "call")
        put = black_price(forward, strike, maturity, discount, volatility, "put")
        self.assertAlmostEqual(call - put, discount * (forward - strike), places=12)

    def test_iv_round_trip(self):
        price = black_price(100.0, 110.0, 0.5, 0.98, 0.31, "put")
        recovered = implied_volatility(
            price, 100.0, 110.0, 0.5, "put", discount_factor=0.98
        )
        self.assertAlmostEqual(recovered, 0.31, places=10)

    def test_vectorized_iv_matches_scalar_solver(self):
        strikes = np.array([80.0, 100.0, 120.0])
        types = np.array(["put", "call", "call"])
        expected = np.array([0.18, 0.25, 0.42])
        prices = black_price(100.0, strikes, 0.75, 0.97, expected, types)
        recovered = implied_volatility_vectorized(
            prices,
            np.full(3, 100.0),
            strikes,
            np.full(3, 0.75),
            types,
            np.full(3, 0.97),
        )
        np.testing.assert_allclose(recovered, expected, rtol=0.0, atol=1e-12)


class SabrTests(unittest.TestCase):
    def test_hklw_reference_value(self):
        value = sabr_iv(100.0, 90.0, 1.25, 0.3, beta=0.7, rho=-0.25, nu=0.8)
        self.assertAlmostEqual(value, 0.10126610214350998, places=15)

    def test_atm_and_near_atm_are_finite(self):
        strikes = 100.0 * np.exp(np.array([-1e-10, 0.0, 1e-10]))
        volatility = sabr_iv(100.0, strikes, 1.0, 0.2, 1.0, -0.4, 0.7)
        self.assertTrue(np.all(np.isfinite(volatility)))
        self.assertTrue(np.all(volatility > 0.0))
        self.assertLess(np.ptp(volatility), 1e-8)

    def test_invalid_parameters_fail(self):
        with self.assertRaises(ValueError):
            sabr_iv(100.0, 100.0, 1.0, 0.2, rho=1.0)

    def test_lognormal_zero_volvol_limit(self):
        strikes = np.array([80.0, 100.0, 120.0])
        np.testing.assert_allclose(
            sabr_iv(100.0, strikes, 2.0, 0.23, beta=1.0, rho=-0.4, nu=0.0),
            0.23,
            rtol=0.0,
            atol=1e-14,
        )

    def test_synthetic_calibration_recovers_parameters(self):
        forward, maturity, discount, beta = 100.0, 0.5, 0.98, 0.5
        expected = {"alpha": 2.4, "rho": -0.35, "nu": 0.8}
        strikes = np.linspace(82.0, 118.0, 25)
        option_types = np.where(strikes < forward, "put", "call")
        volatility = sabr_iv(forward, strikes, maturity, beta=beta, **expected)
        prices = black_price(
            forward, strikes, maturity, discount, volatility, option_types
        )
        data = pd.DataFrame(
            {
                "forward": forward,
                "strike": strikes,
                "T": maturity,
                "market_iv": volatility,
                "discount_factor": discount,
                "mid": prices,
                "bid": np.maximum(prices - 0.05, 1e-6),
                "ask": prices + 0.05,
                "option_type": option_types,
            }
        )
        _, fitted, _ = _fit_smile(data, beta)
        for name, value in expected.items():
            self.assertAlmostEqual(fitted[name], value, places=5)


class DataAndArbitrageTests(unittest.TestCase):
    def test_forward_estimation_rejects_outlier(self):
        discount, forward, spot, maturity = 0.98, 103.0, 100.0, 0.5
        strikes = np.array([85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0])
        put = np.full_like(strikes, 5.0)
        call = put + discount * (forward - strikes)
        call[-1] += 20.0
        rows = []
        for option_type, mids in (("call", call), ("put", put)):
            for strike, mid in zip(strikes, mids):
                rows.append(
                    {"strike": strike, "option_type": option_type, "mid": mid,
                     "bid": mid - 0.05, "ask": mid + 0.05}
                )
        estimate, _, pairs, dispersion = estimate_forward(
            pd.DataFrame(rows), spot, maturity, -np.log(discount) / maturity
        )
        self.assertAlmostEqual(estimate, forward, places=12)
        self.assertEqual(pairs, 6)
        self.assertLess(dispersion, 1e-10)

    def test_selects_one_option_series_by_liquidity(self):
        data = pd.DataFrame(
            {
                "contractSymbol": ["SPX261016C00100000", "SPXW261016C00100000"],
                "openInterest": [100.0, 0.0],
                "volume": [10.0, 5.0],
                "strike": [100.0, 100.0],
            }
        )
        selected = select_option_series(data)
        self.assertEqual(selected["option_series"].unique().tolist(), ["SPX"])

    def test_static_arbitrage_detection(self):
        strikes = np.array([90.0, 100.0, 110.0])
        self.assertTrue(check_static_arbitrage(strikes, np.array([15.0, 8.0, 3.0]), 0.98))
        self.assertFalse(check_static_arbitrage(strikes, np.array([15.0, 8.0, 0.0]), 0.98))

    def test_isotonic_projection(self):
        values = np.array([[1.0, 3.0], [3.0, 2.0], [2.0, 4.0]])
        projected = _isotonic_columns(values)
        self.assertTrue(np.all(np.diff(projected, axis=0) >= 0.0))
        np.testing.assert_allclose(projected[:, 0], [1.0, 2.5, 2.5])


if __name__ == "__main__":
    unittest.main()
