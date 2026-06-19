from backtest.backtest import BacktestEngine
from strategies.sma import SMAStrategy
from strategies.sma_crossovers import SMACrossoverStrategy
from strategies.momentum import MomentumStrategy
from strategies.rsi import RSIStrategy
from strategies.bollinger_bands import BollingerBandsStrategy
from strategies.donchian_breakout import DonchianBreakoutStrategy
from strategies.atr_breakout import ATRBreakoutStrategy
from strategies.macd import MACDStrategy
from strategies.kalman_trend import KalmanTrendStrategy
from strategies.kalman_momentum_ensemble import KalmanMomentumEnsembleStrategy
from strategies.sma_crossover_acceleration import SMAAcceleration
from strategies.simple_sma_crossover import SimpleSMACrossover
from strategies.xlu_spy import XLURatioStrategy
import yfinance as yf
import pandas as pd
from config import TICKER, START_DATE, END_DATE

if __name__ == "__main__":
    # Load historical data for the configured ticker
    data = yf.download(TICKER, start=START_DATE, end=END_DATE)
    if isinstance(data.columns, pd.MultiIndex):
        data = data.xs(TICKER, axis=1, level='Ticker')
    
    xlu_data = yf.download('XLU', start=START_DATE, end=END_DATE)
    if isinstance(xlu_data.columns, pd.MultiIndex):
        xlu_data = xlu_data.xs('XLU', axis=1, level='Ticker')

    # Initialize strategy and backtest engine
    sma_20 = SMAStrategy(percentage_above=0.005, percentage_below=0.005, sma_period=20)
    sma_50 = SMAStrategy(percentage_above=0.005, percentage_below=0.005, sma_period=50)
    sma_200 = SMAStrategy(percentage_above=0.005, percentage_below=0.005, sma_period=200)
    sma_crossover = SMACrossoverStrategy(short_window=50, long_window=200)
    momentum = MomentumStrategy(window_size=10)
    rsi = RSIStrategy(period=14, oversold=30, overbought=70)
    bollinger_bands = BollingerBandsStrategy(window=20, num_std=2)
    donchian_breakout = DonchianBreakoutStrategy(entry_window=20, exit_window=10)
    atr_breakout = ATRBreakoutStrategy(atr_period=14, breakout_window=20, atr_multiplier=1.5)
    macd = MACDStrategy(fast_period=12, slow_period=26, signal_period=9)
    kalman_trend = KalmanTrendStrategy(process_variance=1e-5, measurement_variance=0.01)
    kalman_momentum_ensemble = KalmanMomentumEnsembleStrategy(
        momentum_window=20,
        momentum_threshold=0,
        process_variance=1e-5,
        measurement_variance=0.01,
    )
    sma_acceleration = SMAAcceleration(short_window=20, long_window=100, vol_window=20, allowed_regimes=['momentum', 'neutral', 'mean_reverting'])
    simple_sma_crossover = SimpleSMACrossover()
    xlu_spy = XLURatioStrategy(xlu_data)

    strategies = [
        ('SMA_20', sma_20),
        ('SMA_50', sma_50),
        ('SMA_200', sma_200),
        ('SMA_Crossover', sma_crossover),
        ('Momentum', momentum),
        ('RSI', rsi),
        ('Bollinger_Bands', bollinger_bands),
        ('Donchian_Breakout', donchian_breakout),
        ('ATR_Breakout', atr_breakout),
        ('MACD', macd),
        ('Kalman_Trend', kalman_trend),
        ('Kalman_Momentum_Ensemble', kalman_momentum_ensemble),
        ('SMA_Acceleration', sma_acceleration),
        ('Simple_SMA_Crossover', simple_sma_crossover),
        ('XLU_SPY', xlu_spy),
    ]

    # Run backtest
    strategy_results = [
        (name, BacktestEngine(strategy).run_backtest(data))
        for name, strategy in strategies
    ]

    backtest_engine = BacktestEngine(xlu_spy)
    buy_and_hold_results = backtest_engine.buy_and_hold(data)

    backtest_engine.plot_results_against_buy_and_hold(strategy_results, buy_and_hold_results)
    backtest_engine.show_metrics(strategy_results, buy_and_hold_results)

    monte_carlo_results = backtest_engine.run_monte_carlo_backtests(data)
    backtest_engine.plot_monte_carlo_distribution(monte_carlo_results)
    backtest_engine.show_monte_carlo_metrics(monte_carlo_results)
