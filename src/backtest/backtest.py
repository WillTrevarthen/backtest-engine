import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

class BacktestEngine:
    def __init__(self, strategy, initial_capital=100000):
        self.strategy = strategy
        self.initial_capital = initial_capital 

    def _classify_regime_with_sma(self, data):
        regime_sma = data['Close'].rolling(window=100).mean()
        data['Regime'] = np.where(data['Close'] > regime_sma, 'momentum', 'mean_reverting')
        return data

    def _build_regime_features(self, data, volatility_window=20, trend_window=50):
        close = data['Close']
        returns = close.pct_change()
        volatility = returns.rolling(window=volatility_window).std()
        trend = close.pct_change(periods=trend_window)
        mean_reversion = returns.rolling(window=volatility_window).corr(returns.shift(1))

        features = pd.DataFrame(
            {
                'Returns': returns,
                'Volatility': volatility,
                'Trend': trend,
                'Mean_Reversion': mean_reversion,
            },
            index=data.index,
        ).replace([np.inf, -np.inf], np.nan)

        return features.dropna()

    def _standardise_features(self, features):
        std = features.std(ddof=0).replace(0, 1)
        return ((features - features.mean()) / std).to_numpy()

    def _map_hmm_states_to_regimes(self, features, hidden_states):
        state_stats = features.copy()
        state_stats['State'] = hidden_states
        state_stats = state_stats.groupby('State').agg(
            Returns=('Returns', 'mean'),
            Volatility=('Volatility', 'mean'),
            Trend=('Trend', 'mean'),
            Mean_Reversion=('Mean_Reversion', 'mean'),
        )

        momentum_scores = state_stats['Returns'] + state_stats['Trend'] - state_stats['Volatility']
        mean_reversion_scores = -state_stats['Mean_Reversion'] - state_stats['Volatility'].rank(pct=True)

        momentum_state = momentum_scores.idxmax()
        remaining_states = state_stats.index.drop(momentum_state)
        mean_reverting_state = mean_reversion_scores.loc[remaining_states].idxmax()

        return {
            state: (
                'momentum'
                if state == momentum_state
                else 'mean_reverting'
                if state == mean_reverting_state
                else 'neutral'
            )
            for state in state_stats.index
        }

    def _classify_regime(self, data):
        features = self._build_regime_features(data)
        if len(features) < 60:
            return self._classify_regime_with_sma(data)

        try:
            from hmmlearn.hmm import GaussianHMM
        except ImportError:
            warnings.warn(
                'hmmlearn is not installed; falling back to SMA-based regime classification.',
                RuntimeWarning,
                stacklevel=2,
            )
            return self._classify_regime_with_sma(data)

        model = GaussianHMM(
            n_components=3,
            covariance_type='diag',
            n_iter=1000,
            random_state=42,
        )

        feature_values = self._standardise_features(features)
        model.fit(feature_values)
        hidden_states = model.predict(feature_values)
        state_to_regime = self._map_hmm_states_to_regimes(features, hidden_states)

        regimes = pd.Series(index=features.index, data=hidden_states).map(state_to_regime)
        data['Regime'] = regimes.reindex(data.index).ffill().bfill()
        return data

    def run_backtest(self, data):
        data = data.copy()
        data = self._classify_regime(data)
        data = self.strategy.generate_signals(data)
        data['Position'] = 0.0
        data['Cash'] = float(self.initial_capital)
        data['Holdings'] = 0.0
        data['Total'] = float(self.initial_capital)
        
        for i in range(1, len(data)):
            previous_position = data['Position'].iloc[i-1]
            previous_cash = data['Cash'].iloc[i-1]
            open_price = data['Open'].iloc[i]
            close_price = data['Close'].iloc[i]
            signal = data['Signal'].iloc[i]

            position = previous_position
            cash = previous_cash

            if signal == 1 and previous_position == 0:  # Buy only when flat
                shares_to_buy = previous_cash // open_price
                cost = shares_to_buy * open_price
                position = shares_to_buy
                cash = previous_cash - cost
            elif signal == -1 and previous_position > 0:  # Sell only when holding
                revenue = previous_position * open_price
                position = 0.0
                cash = previous_cash + revenue

            data.loc[data.index[i], 'Position'] = position
            data.loc[data.index[i], 'Cash'] = cash
            data.loc[data.index[i], 'Holdings'] = position * close_price
            
            # Update total portfolio value
            data.loc[data.index[i], 'Total'] = data['Cash'].iloc[i] + data['Holdings'].iloc[i]
        
        return data
    
    def buy_and_hold(self, data):
        data = data.copy()
        data['Position'] = 0.0
        data['Cash'] = float(self.initial_capital)
        data['Holdings'] = 0.0
        data['Total'] = float(self.initial_capital)
        
        shares_to_buy = self.initial_capital // data['Open'].iloc[0]
        cost = shares_to_buy * data['Open'].iloc[0]
        data.loc[data.index[0], 'Position'] = shares_to_buy
        data.loc[data.index[0], 'Cash'] = self.initial_capital - cost
        data.loc[data.index[0], 'Holdings'] = shares_to_buy * data['Close'].iloc[0]
        data.loc[data.index[0], 'Total'] = data['Cash'].iloc[0] + data['Holdings'].iloc[0]
        
        for i in range(1, len(data)):
            data.loc[data.index[i], 'Position'] = shares_to_buy
            data.loc[data.index[i], 'Cash'] = self.initial_capital - cost
            data.loc[data.index[i], 'Holdings'] = shares_to_buy * data['Close'].iloc[i]
            data.loc[data.index[i], 'Total'] = data['Cash'].iloc[i] + data['Holdings'].iloc[i]
        
        return data

    def _build_bootstrap_data(self, data, sampled_positions):
        required_columns = ['Open', 'High', 'Low', 'Close']
        missing_columns = [column for column in required_columns if column not in data.columns]
        if missing_columns:
            raise ValueError(f'Data is missing required columns: {missing_columns}')

        bootstrap_data = data.iloc[:len(sampled_positions) + 1].copy()
        first_row = data.iloc[0]

        synthetic_open = [first_row['Open']]
        synthetic_high = [first_row['High']]
        synthetic_low = [first_row['Low']]
        synthetic_close = [first_row['Close']]

        if 'Volume' in data.columns:
            synthetic_volume = [first_row['Volume']]

        previous_close = first_row['Close']
        for position in sampled_positions:
            row = data.iloc[position]
            previous_row = data.iloc[position - 1]

            open_return = row['Open'] / previous_row['Close'] - 1
            high_return = row['High'] / row['Open'] - 1
            low_return = row['Low'] / row['Open'] - 1
            close_return = row['Close'] / row['Open'] - 1

            open_price = previous_close * (1 + open_return)
            close_price = open_price * (1 + close_return)
            high_price = max(open_price, close_price, open_price * (1 + high_return))
            low_price = min(open_price, close_price, open_price * (1 + low_return))

            synthetic_open.append(open_price)
            synthetic_high.append(high_price)
            synthetic_low.append(low_price)
            synthetic_close.append(close_price)

            if 'Volume' in data.columns:
                synthetic_volume.append(row['Volume'])

            previous_close = close_price

        bootstrap_data['Open'] = synthetic_open
        bootstrap_data['High'] = synthetic_high
        bootstrap_data['Low'] = synthetic_low
        bootstrap_data['Close'] = synthetic_close

        if 'Volume' in data.columns:
            bootstrap_data['Volume'] = synthetic_volume

        return bootstrap_data

    def _sample_block_positions(self, data_length, block_size, rng):
        sampled_positions = []
        max_start = data_length - block_size

        while len(sampled_positions) < data_length - 1:
            start = rng.integers(1, max_start + 1)
            block = range(start, min(start + block_size, data_length))
            sampled_positions.extend(block)

        return sampled_positions[:data_length - 1]

    def run_monte_carlo_backtests(self, data, n_runs=100, block_size=20, random_state=None):
        if n_runs <= 0:
            raise ValueError('n_runs must be greater than 0')
        if block_size <= 0:
            raise ValueError('block_size must be greater than 0')
        if len(data) < block_size + 1:
            raise ValueError('Data length must be greater than block_size')

        rng = np.random.default_rng(random_state)
        results = []
        metrics = []

        for run_number in range(1, n_runs + 1):
            sampled_positions = self._sample_block_positions(len(data), block_size, rng)
            bootstrap_data = self._build_bootstrap_data(data, sampled_positions)
            backtest_result = self.run_backtest(bootstrap_data)
            run_metrics = self._calculate_metrics(backtest_result)
            run_metrics['Run'] = run_number

            results.append(backtest_result)
            metrics.append(run_metrics)

        metrics_table = pd.DataFrame(metrics).set_index('Run')
        summary = metrics_table.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])

        return {
            'results': results,
            'metrics': metrics_table,
            'summary': summary,
        }

    def plot_monte_carlo_distribution(self, monte_carlo_results, metric='Total Return', bins=30):
        metrics = monte_carlo_results['metrics']
        if metric not in metrics.columns:
            raise ValueError(f'{metric} is not in the Monte Carlo metrics')

        plt.figure(figsize=(10, 6))
        plt.hist(metrics[metric].dropna(), bins=bins, edgecolor='black')
        plt.title(f'Monte Carlo Distribution: {metric}')
        plt.xlabel(metric)
        plt.ylabel('Frequency')
        plt.grid()
        plt.show()

    def show_monte_carlo_metrics(self, monte_carlo_results):
        metrics = monte_carlo_results['metrics']
        summary_columns = ['mean', 'std', '5%', '25%', '50%', '75%', '95%', 'min', 'max']
        summary = metrics.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
        summary = summary[summary_columns]

        formatted_summary = summary.copy().astype(object)
        percentage_metrics = ['Total Return', 'Annualized Return', 'Volatility', 'Max Drawdown', 'Exposure']

        for metric in percentage_metrics:
            if metric in formatted_summary.index:
                formatted_summary.loc[metric] = formatted_summary.loc[metric].map(lambda value: f'{value:.2%}')

        for metric in formatted_summary.index.difference(percentage_metrics):
            formatted_summary.loc[metric] = formatted_summary.loc[metric].map(lambda value: f'{value:.2f}')

        print('Monte Carlo Metrics Summary')
        print(formatted_summary.to_string())

        print('--------------------------------------------')
        print(f'Runs: {len(metrics)}')

        if 'Total Return' in metrics.columns:
            print(f'Positive Return Probability: {(metrics["Total Return"] > 0).mean():.2%}')
            print(f'Losing Return Probability: {(metrics["Total Return"] < 0).mean():.2%}')

        if 'Sharpe Ratio' in metrics.columns:
            print(f'Mean Sharpe Ratio: {metrics["Sharpe Ratio"].mean():.2f}')
            print(f'Median Sharpe Ratio: {metrics["Sharpe Ratio"].median():.2f}')

        if 'Max Drawdown' in metrics.columns:
            print(f'Mean Max Drawdown: {metrics["Max Drawdown"].mean():.2%}')
            print(f'Worst Max Drawdown: {metrics["Max Drawdown"].min():.2%}')

        if 'Exposure' in metrics.columns:
            print(f'Mean Exposure: {metrics["Exposure"].mean():.2%}')

    def _normalise_strategy_results(self, strategy_results):
        if not strategy_results:
            raise ValueError('strategy_results must contain at least one result')

        normalised_results = []
        for i, strategy_result in enumerate(strategy_results, start=1):
            if isinstance(strategy_result, pd.DataFrame):
                name = f'Strategy {i}'
                data = strategy_result
            elif isinstance(strategy_result, tuple) and len(strategy_result) == 2:
                name, data = strategy_result
            elif isinstance(strategy_result, dict):
                name = strategy_result.get('name', f'Strategy {i}')
                data = strategy_result.get('data')
            else:
                raise TypeError(
                    'Each strategy result must be a DataFrame, a (name, data) tuple, '
                    'or a dict with name/data keys'
                )

            if not isinstance(data, pd.DataFrame):
                raise TypeError(f'{name} result must be a pandas DataFrame')
            if 'Total' not in data.columns:
                raise ValueError(f'{name} result must include a Total column')

            normalised_results.append((str(name), data))

        return normalised_results

    def plot_results_against_buy_and_hold(self, strategy_results, buy_and_hold_data=None):
        strategy_results = self._normalise_strategy_results(strategy_results)

        plt.figure(figsize=(12, 6))

        for name, data in strategy_results:
            plt.plot(data['Total'], label=name)

        if buy_and_hold_data is not None:
            plt.plot(buy_and_hold_data['Total'], label='Buy and Hold')

        plt.title('Backtest Results')
        plt.xlabel('Date')
        plt.ylabel('Portfolio Value (USD)')
        plt.legend()
        plt.grid()
        plt.show()
    
    def _calculate_metrics(self, data):
        total_return = (data['Total'].iloc[-1] / self.initial_capital) - 1
        annualized_return = (1 + total_return) ** (252 / len(data)) - 1
        volatility = data['Total'].pct_change().std() * (252 ** 0.5)
        max_drawdown = (data['Total'] / data['Total'].cummax() - 1).min()
        sharpe_ratio = (annualized_return - 0.02) / volatility if volatility != 0 else float('nan')
        profit_loss = data['Total'].iloc[-1] - self.initial_capital

        if 'Position' in data.columns:
            number_of_trades = (data['Position'].diff().fillna(0) != 0).sum()
            exposure = (data['Position'] > 0).mean()
        else:
            number_of_trades = 0
            exposure = 0

        return {
            'Total Return': total_return,
            'Annualized Return': annualized_return,
            'Volatility': volatility,
            'Max Drawdown': max_drawdown,
            'Sharpe Ratio': sharpe_ratio,
            'Profit/Loss': profit_loss,
            'Number of Trades': number_of_trades,
            'Exposure': exposure,
        }

    def show_metrics(self, strategy_results, buy_and_hold_data=None):
        '''Calculate and print metrics for one or more strategies, optionally against buy and hold.'''
        strategy_results = self._normalise_strategy_results(strategy_results)

        metrics = {
            name: self._calculate_metrics(data)
            for name, data in strategy_results
        }

        if buy_and_hold_data is not None:
            if 'Total' not in buy_and_hold_data.columns:
                raise ValueError('Buy and Hold result must include a Total column')
            metrics['Buy and Hold'] = self._calculate_metrics(buy_and_hold_data)

        metrics_table = pd.DataFrame(metrics).T
        formatted_metrics_table = metrics_table.copy()

        percentage_columns = ['Total Return', 'Annualized Return', 'Volatility', 'Max Drawdown', 'Exposure']
        for column in percentage_columns:
            formatted_metrics_table[column] = formatted_metrics_table[column].map(lambda value: f'{value:.2%}')

        formatted_metrics_table['Sharpe Ratio'] = formatted_metrics_table['Sharpe Ratio'].map(lambda value: f'{value:.2f}')
        formatted_metrics_table['Profit/Loss'] = formatted_metrics_table['Profit/Loss'].map(lambda value: f'{value:.2f}')
        formatted_metrics_table['Number of Trades'] = formatted_metrics_table['Number of Trades'].map(lambda value: f'{int(value)}')

        print(formatted_metrics_table.to_string())
