"""Phase 16 Tests: Synthetic Event-Study Return Math, Calibration/Conformal & Classifier Boundaries."""

import numpy as np
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from src.news.news_classifier import classify_news_text


def test_market_model_ar_car_math_synthetic():
    rng = np.random.default_rng(42)
    # 120-day estimation window [-120, -21] -> 100 obs + [0, +5] -> 6 obs
    rm_est = rng.normal(0.0005, 0.01, 100)
    alpha_true, beta_true = 0.0002, 1.25
    ri_est = alpha_true + beta_true * rm_est + rng.normal(0.0, 0.002, 100)

    slope, intercept, _, _, _ = stats.linregress(rm_est, ri_est)
    assert abs(slope - beta_true) < 0.08
    assert abs(intercept - alpha_true) < 0.001

    rm_evt = np.array([0.01, -0.005, 0.002, 0.004, -0.001, 0.003])
    shock = np.array([-0.03, -0.01, 0.0, 0.005, 0.0, 0.0])
    ri_evt = intercept + slope * rm_evt + shock
    ar = ri_evt - (intercept + slope * rm_evt)
    car_0_5 = float(np.sum(ar))
    assert np.isclose(car_0_5, float(np.sum(shock)), atol=1e-12)


def test_adaptive_conformal_and_isotonic_synthetic():
    rng = np.random.default_rng(123)
    n = 4000
    vol = rng.uniform(0.01, 0.05, n)
    y = rng.normal(0.0, vol)
    y_hat = np.zeros(n)

    # Split half calibration, half test
    res_cal = np.abs(y[:2000] - y_hat[:2000]) / vol[:2000]
    q80 = np.quantile(res_cal, 0.80)
    q95 = np.quantile(res_cal, 0.95)

    hw80 = q80 * vol[2000:]
    hw95 = q95 * vol[2000:]
    cov80 = float(np.mean(np.abs(y[2000:] - y_hat[2000:]) <= hw80))
    cov95 = float(np.mean(np.abs(y[2000:] - y_hat[2000:]) <= hw95))
    assert 0.77 <= cov80 <= 0.83
    assert 0.93 <= cov95 <= 0.97

    # Isotonic calibration sanity: raw scores compressed toward 0.5 get recalibrated cleanly
    raw_p = rng.uniform(0.35, 0.65, n)
    true_p = 1.0 / (1.0 + np.exp(-10.0 * (raw_p - 0.5)))
    y_bin = (rng.uniform(0.0, 1.0, n) < true_p).astype(int)
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw_p[:2000], y_bin[:2000])
    brier_raw = float(np.mean((raw_p[2000:] - y_bin[2000:]) ** 2))
    brier_cal = float(np.mean((iso.predict(raw_p[2000:]) - y_bin[2000:]) ** 2))
    assert brier_cal < brier_raw


def test_news_classifier_word_boundaries():
    # Ensure substring "mp" inside "improves" or "company" never triggers POLITICAL_ARREST
    cat_o, _, _ = classify_news_text("XYZ Company in Colombo improves quarterly profit margins", "Routine corporate earnings statement.")
    assert cat_o == "OTHER"

    cat_a, _, _ = classify_news_text("Former MP arrested and remanded by Colombo Magistrate Court", "CID filed charges over bond case.")
    assert cat_a == "POLITICAL_ARREST"

    cat_p, _, _ = classify_news_text("Central Bank of Sri Lanka raises SDFR policy interest rate by 100 bps", "CBSL Monetary Board tightens policy.")
    assert cat_p == "GOVERNMENT_POLICY"

    cat_e, _, _ = classify_news_text("Sri Lanka Election Commission announces Presidential Election polling date", "Nominations close Friday.")
    assert cat_e == "ELECTION"
