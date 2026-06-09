class RSIStrategy:
    def __init__(self, period=14, oversold=30, overbought=70):
        if period <= 0:
            raise ValueError('period must be greater than 0')
        if oversold >= overbought:
            raise ValueError('oversold must be less than overbought')

        self.period = period
        self.oversold = oversold
        self.overbought = overbought

    def _calculate_rsi(self, data):
        delta = data['Close'].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        average_gain = gain.ewm(alpha=1 / self.period, adjust=False, min_periods=self.period).mean()
        average_loss = loss.ewm(alpha=1 / self.period, adjust=False, min_periods=self.period).mean()
        relative_strength = average_gain / average_loss

        return 100 - (100 / (1 + relative_strength))

    def generate_signals(self, data):
        data = data.copy()
        data['RSI'] = self._calculate_rsi(data)
        data['Signal'] = 0

        for i in range(self.period + 2, len(data)):
            previous_rsi = data['RSI'].iloc[i-1]
            two_days_ago_rsi = data['RSI'].iloc[i-2]

            buy_signal = (
                two_days_ago_rsi <= self.oversold and
                previous_rsi > self.oversold
            )
            sell_signal = (
                two_days_ago_rsi >= self.overbought and
                previous_rsi < self.overbought
            )

            if buy_signal:
                data.loc[data.index[i], 'Signal'] = 1
            elif sell_signal:
                data.loc[data.index[i], 'Signal'] = -1

        return data
