# Monea

A simple tool for detecting stock price patterns and suggesting basic trading actions.

## Requirements

- Python 3.9 or newer **or**
- Python 3.8 with pinned dependencies:
  ```bash
  pip install "multitasking<0.0.11" "yfinance<0.2.31"
  ```

Other dependencies include `numpy`, `pandas`, `scipy` and optionally `matplotlib` for plotting.

## Usage

```bash
python patterns.py TICKER
```

The script will download historical price data, analyze patterns and optionally produce an RSI/price plot if `matplotlib` is available.
