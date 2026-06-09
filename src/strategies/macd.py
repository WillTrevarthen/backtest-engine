class MACDStrategy:
    def __init__(self, fast_period=12, slow_period=26, signal_period=9):
        if fast_period <= 0:
            raise ValueError('fast_period must be greater than 0')
        if slow_period <= 0:
            raise ValueError('slow_period must be greater than 0')
        if signal_period <= 0:
            raise ValueError('signal_period must be greater than 0')
        if fast_period >= slow_period:
            raise ValueError('fast_period must be less than slow_period')

        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period

    def generate_signals(self, data):
        data = data.copy()
        fast_ema = data['Close'].ewm(span=self.fast_period, adjust=False).mean()
        slow_ema = data['Close'].ewm(span=self.slow_period, adjust=False).mean()

        data['MACD'] = fast_ema - slow_ema
        data['MACD_Signal'] = data['MACD'].ewm(span=self.signal_period, adjust=False).mean()
        data['Signal'] = 0

        warmup_period = self.slow_period + self.signal_period
        for i in range(warmup_period + 1, len(data)):
            previous_macd = data['MACD'].iloc[i-1]
            previous_signal = data['MACD_Signal'].iloc[i-1]
            two_days_ago_macd = data['MACD'].iloc[i-2]
            two_days_ago_signal = data['MACD_Signal'].iloc[i-2]

            buy_signal = (
                two_days_ago_macd <= two_days_ago_signal and
                previous_macd > previous_signal
            )
            sell_signal = (
                two_days_ago_macd >= two_days_ago_signal and
                previous_macd < previous_signal
            )

            if buy_signal:
                data.loc[data.index[i], 'Signal'] = 1
            elif sell_signal:
                data.loc[data.index[i], 'Signal'] = -1

        return data
