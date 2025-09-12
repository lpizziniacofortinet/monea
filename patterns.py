import argparse

try:  # matplotlib is optional; plotting is skipped if unavailable
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - fallback for environments without matplotlib
    plt = None
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.signal import find_peaks
from typing import List, Optional


# ---------------------------------------------------------------------------
# Data handling
# ---------------------------------------------------------------------------
def download_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Download historical price data for *ticker* over *period*."""
    # Fix: Explicitly set auto_adjust to avoid FutureWarning
    data = yf.download(ticker, period=period, auto_adjust=True)
    return data.dropna()


# ---------------------------------------------------------------------------
# Pattern detection helpers
# ---------------------------------------------------------------------------
def detect_key_points(prices: np.ndarray) -> List[int]:
    """Return indices of local maxima and minima in *prices*.

    ``scipy.signal.find_peaks`` expects a 1-D array, but callers may
    accidentally supply a 2-D column vector (for example ``pandas`` can
    sometimes return shape ``(n, 1)`` arrays).  ``ravel`` collapses any
    such array into a flat 1-D view so ``find_peaks`` always receives the
    correct input shape.
    """

    prices = np.ravel(prices)
    peaks, _ = find_peaks(prices, distance=10)
    troughs, _ = find_peaks(-prices, distance=10)
    return sorted(np.concatenate([peaks, troughs]))


def detect_harmonic_pattern(prices: np.ndarray) -> Optional[str]:
    """Detect simple harmonic patterns using Fibonacci ratios."""
    if len(prices) < 5:
        return None

    XA = prices[1] - prices[0]
    AB = prices[2] - prices[1]
    BC = prices[3] - prices[2]
    CD = prices[4] - prices[3]

    # Add safety check for division by zero
    if XA == 0 or AB == 0 or BC == 0:
        return None

    ratios = {
        "AB/XA": abs(AB / XA),
        "BC/AB": abs(BC / AB),
        "CD/BC": abs(CD / BC) if BC != 0 else 0,
    }

    pattern = None
    if 0.618 <= ratios["AB/XA"] <= 0.786 and 0.382 <= ratios["BC/AB"] <= 0.886 and 1.27 <= ratios["CD/BC"] <= 1.618:
        pattern = "Gartley"
    elif (
        0.786 <= ratios["AB/XA"] <= 0.886  # Butterfly: AB retraces 78.6%-88.6% of XA (harmonic spec)
        and 0.382 <= ratios["BC/AB"] <= 0.886
        and 1.618 <= ratios["CD/BC"] <= 2.618
    ):
        pattern = "Butterfly"
    elif 0.382 <= ratios["AB/XA"] <= 0.5 and 0.382 <= ratios["BC/AB"] <= 0.886 and 1.618 <= ratios["CD/BC"] <= 2.618:
        pattern = "Bat"
    elif 0.382 <= ratios["AB/XA"] <= 0.618 and 0.382 <= ratios["BC/AB"] <= 0.886 and 2.618 <= ratios["CD/BC"] <= 3.618:
        pattern = "Crab"

    if pattern:
        orientation = "Bullish" if prices[-1] < prices[0] else "Bearish"
        return f"{orientation} {pattern}"
    return None


def detect_moving_average_crossover(
    data: pd.DataFrame, short: int = 50, long: int = 200
) -> Optional[str]:
    """Detect bullish or bearish moving-average crossover patterns."""
    if len(data) < long + 2:
        return None

    short_ma = data["Close"].rolling(window=short).mean()
    long_ma = data["Close"].rolling(window=long).mean()

    # Fix: Use .values to get numpy array and avoid Series boolean issues
    short_ma_values = short_ma.values
    long_ma_values = long_ma.values

    # Check for NaN values using numpy
    if np.isnan(short_ma_values[-1]) or np.isnan(long_ma_values[-1]):
        return None

    # Additional safety check for previous values
    if np.isnan(short_ma_values[-2]) or np.isnan(long_ma_values[-2]):
        return None

    if short_ma_values[-1] > long_ma_values[-1] and short_ma_values[-2] <= long_ma_values[-2]:
        return "Bullish MA Crossover"
    if short_ma_values[-1] < long_ma_values[-1] and short_ma_values[-2] >= long_ma_values[-2]:
        return "Bearish MA Crossover"
    return None


def calculate_rsi(data: pd.DataFrame, period: int = 14) -> pd.Series:
    """Return the RSI series for *data*."""
    delta = data["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    # Add safety check for division by zero
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def detect_rsi_pattern(
    rsi: pd.Series, overbought: int = 70, oversold: int = 30
) -> Optional[str]:
    """Detect oversold/overbought conditions using RSI."""
    if rsi.dropna().empty:
        return None

    # Fix: Convert to numpy array to avoid Series boolean issues
    rsi_values = rsi.values
    last_rsi = rsi_values[-1]

    if np.isnan(last_rsi):
        return None
    if last_rsi > overbought:
        return "Bearish RSI"
    if last_rsi < oversold:
        return "Bullish RSI"
    return None


# ---------------------------------------------------------------------------
# Decision logic
# ---------------------------------------------------------------------------
def suggest_action(patterns: List[Optional[str]]) -> str:
    actions: List[str] = []
    for pattern in patterns:
        if pattern:
            if pattern.startswith("Bullish"):
                actions.append("BUY")
            elif pattern.startswith("Bearish"):
                actions.append("SELL")
    if "BUY" in actions and "SELL" in actions:
        return "HOLD"
    if "SELL" in actions:
        return "SELL"
    if "BUY" in actions:
        return "BUY"
    return "HOLD"


def describe_patterns(patterns: List[Optional[str]]) -> str:
    """Return a human-readable summary of detected patterns."""
    found = [p for p in patterns if p]
    if not found:
        return "No significant patterns detected."
    return "Detected patterns: " + ", ".join(found) + "."


def analyze(ticker: str) -> None:
    data = download_data(ticker)
    key_points = detect_key_points(data["Close"].values)
    key_prices = data["Close"].values[key_points[-5:]] if len(key_points) >= 5 else []

    patterns: List[Optional[str]] = []
    if len(key_prices) == 5:
        patterns.append(detect_harmonic_pattern(key_prices))
    patterns.append(detect_moving_average_crossover(data))

    rsi = calculate_rsi(data)
    patterns.append(detect_rsi_pattern(rsi))

    summary = describe_patterns(patterns)
    action = suggest_action(patterns)
    print(summary)
    print(f"Suggested Action: {action}")

    if plt:
        short, long = 50, 200
        short_ma = data["Close"].rolling(window=short).mean()
        long_ma = data["Close"].rolling(window=long).mean()

        fig, (ax_price, ax_rsi) = plt.subplots(2, 1, sharex=True, figsize=(12, 8))

        ax_price.plot(data.index, data["Close"], label="Close Price", color="blue")
        ax_price.plot(data.index, short_ma, label=f"{short}-day MA", color="green")
        ax_price.plot(data.index, long_ma, label=f"{long}-day MA", color="orange")
        if key_points:
            ax_price.scatter(
                data.index[key_points],
                data["Close"].values[key_points],
                color="red",
                label="Key Points",
                zorder=5,
            )
        ax_price.set_title(f"{ticker} Price Analysis")
        ax_price.set_ylabel("Price")
        ax_price.legend()
        ax_price.grid()

        ax_rsi.plot(data.index, rsi, label="RSI", color="purple")
        ax_rsi.axhline(70, color="red", linestyle="--", label="Overbought")
        ax_rsi.axhline(30, color="green", linestyle="--", label="Oversold")
        ax_rsi.set_ylabel("RSI")
        ax_rsi.set_title("Relative Strength Index")
        ax_rsi.legend()
        ax_rsi.grid()

        plt.xlabel("Date")
        plt.tight_layout()
        plt.savefig(f"{ticker}_analysis.png")
        plt.close()
    else:
        print("matplotlib not available: skipping plot")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze stock patterns")
    parser.add_argument("ticker", nargs="?", default="PANW", help="Ticker symbol")
    args = parser.parse_args()
    analyze(args.ticker)