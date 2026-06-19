# Backtest Engine

A lightweight Python backtesting sandbox for comparing trading strategies against a buy-and-hold benchmark.

The project downloads historical market data with `yfinance`, runs multiple signal-based strategies through a shared `BacktestEngine`, reports common portfolio metrics, and plots strategy performance.

## Features

- Long-only backtesting with cash, holdings, position, and total portfolio value tracking.
- Buy-and-hold benchmark comparison.
- Strategy metrics including total return, annualized return, volatility, max drawdown, Sharpe ratio, profit/loss, trade count, and exposure.
- Optional market-regime classification using `hmmlearn`, with an SMA fallback when `hmmlearn` is not installed.
- Monte Carlo cross validation via block-bootstrap resampling of OHLC return paths.
- A returns swapper backtester using the XLU/SPY relative-return ratio strategy to switch risk exposure based on defensive-sector strength.

## Project Structure

```text
src/
  main.py                 # Example runner for downloading data and comparing strategies
  config.py               # Ticker and date range configuration
  backtest/
    backtest.py           # BacktestEngine implementation
  strategies/             # Strategy implementations
```

## Setup

Create and activate a virtual environment, then install the required packages:

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib yfinance
```

For HMM-based regime classification, install the optional dependency:

```bash
pip install hmmlearn
```

If `hmmlearn` is not installed, the engine falls back to SMA-based regime classification.

## Configuration

Edit `src/config.py` to choose the ticker and date range:

```python
TICKER = 'SPY'
START_DATE = '2005-01-01'
END_DATE = '2013-01-01'
```

## Running

From the repository root:

```bash
python src/main.py
```

The runner downloads SPY and XLU data, evaluates the configured strategy list, plots results against buy and hold, prints metrics, and then runs Monte Carlo cross-validation for the selected backtester.

## Strategies

Included strategies cover common technical approaches:

- Simple moving average signals and crossovers
- Momentum
- RSI
- Bollinger Bands
- Donchian breakout
- ATR breakout
- MACD
- Kalman trend and Kalman/momentum ensemble
- SMA acceleration
- XLU/SPY relative-return returns swapper

Each strategy exposes a `generate_signals(data)` method and returns a dataframe with a `Signal` column, where `1` means buy, `-1` means sell, and `0` means hold current state.

## Monte Carlo Cross Validation

`BacktestEngine.run_monte_carlo_backtests()` performs block-bootstrap resampling of historical OHLC paths, reruns the strategy on each synthetic path, and summarizes the distribution of results.

This is useful for stress-testing whether a strategy depends on one lucky market sequence. The output includes per-run metrics and summary statistics across runs, including return, volatility, drawdown, Sharpe ratio, trade count, and exposure.
