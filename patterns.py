import argparse

try:  # matplotlib is optional; plotting is skipped if unavailable
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - fallback for environments without matplotlib
    plt = None
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.signal import find_peaks


# ---------------------------------------------------------------------------
# Data handling
# ---------------------------------------------------------------------------
def download_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Download historical price data for *ticker* over *period*."""
    data = yf.download(ticker, period=period)
    return data.dropna()


# ---------------------------------------------------------------------------
# Pattern detection helpers
# ---------------------------------------------------------------------------
def detect_key_points(prices: np.ndarray) -> list:
    """Return indices of local maxima and minima in *prices*."""
    peaks, _ = find_peaks(prices, distance=10)
    troughs, _ = find_peaks(-prices, distance=10)
    return sorted(np.concatenate([peaks, troughs]))


def detect_harmonic_pattern(prices: np.ndarray) -> str | None:
    """Detect simple harmonic patterns using Fibonacci ratios."""
    if len(prices) < 5:
        return None

    XA = prices[1] - prices[0]
    AB = prices[2] - prices[1]
    BC = prices[3] - prices[2]
    CD = prices[4] - prices[3]
    ratios = {
        "AB/XA": abs(AB / XA),
        "BC/AB": abs(BC / AB),
        "CD/BC": abs(CD / BC),
    }

    pattern = None
    if 0.618 <= ratios["AB/XA"] <= 0.786 and 0.382 <= ratios["BC/AB"] <= 0.886 and 1.27 <= ratios["CD/BC"] <= 1.618:
        pattern = "Gartley"
    elif 0.786 <= ratios["AB/XA"] <= 0.786 and 0.382 <= ratios["BC/AB"] <= 0.886 and 1.618 <= ratios["CD/BC"] <= 2.618:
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
) -> str | None:
    """Detect bullish or bearish moving-average crossover patterns."""
    if len(data) < long + 2:
        return None

    short_ma = data["Close"].rolling(window=short).mean()
    long_ma = data["Close"].rolling(window=long).mean()
    if short_ma.isna().iloc[-1] or long_ma.isna().iloc[-1]:
        return None
    if short_ma.iloc[-1] > long_ma.iloc[-1] and short_ma.iloc[-2] <= long_ma.iloc[-2]:
        return "Bullish MA Crossover"
    if short_ma.iloc[-1] < long_ma.iloc[-1] and short_ma.iloc[-2] >= long_ma.iloc[-2]:
        return "Bearish MA Crossover"
    return None


def detect_rsi_pattern(
    data: pd.DataFrame, period: int = 14, overbought: int = 70, oversold: int = 30
) -> str | None:
    """Detect oversold/overbought conditions using RSI."""
    if len(data) < period + 1:
        return None

    delta = data["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - 100 / (1 + rs)
    last_rsi = rsi.iloc[-1]
    if pd.isna(last_rsi):
        return None
    if last_rsi > overbought:
        return "Bearish RSI"
    if last_rsi < oversold:
        return "Bullish RSI"
    return None


# ---------------------------------------------------------------------------
# Decision logic
# ---------------------------------------------------------------------------
def suggest_action(patterns: list[str | None]) -> str:
    actions: list[str] = []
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


def analyze(ticker: str) -> None:
    data = download_data(ticker)
    key_points = detect_key_points(data["Close"].values)
    key_prices = data["Close"].values[key_points[-5:]] if len(key_points) >= 5 else []

    patterns: list[str | None] = []
    if len(key_prices) == 5:
        patterns.append(detect_harmonic_pattern(key_prices))
    patterns.append(detect_moving_average_crossover(data))
    patterns.append(detect_rsi_pattern(data))

    action = suggest_action(patterns)
    for p in patterns:
        if p:
            print(f"Pattern Detected: {p}")
    print(f"Suggested Action: {action}")

    if plt:
        plt.figure(figsize=(12, 6))
        plt.plot(data.index, data["Close"], label="Close Price", color="blue")
        if key_points:
            plt.scatter(
                data.index[key_points],
                data["Close"].values[key_points],
                color="red",
                label="Key Points",
                zorder=5,
            )
        plt.title(f"{ticker} Price Analysis")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.grid()
        plt.savefig(f"{ticker}_analysis.png")
        plt.close()
    else:
        print("matplotlib not available: skipping plot")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze stock patterns")
    parser.add_argument("ticker", nargs="?", default="PANW", help="Ticker symbol")
    args = parser.parse_args()
    analyze(args.ticker)
