class SMAStrategy:
    def __init__(self, percentage_above=0.001, percentage_below=0.001, sma_period=50):
        self.percentage_above = percentage_above
        self.percentage_below = percentage_below
        self.sma_period = sma_period

    def _calculate_sma(self, data):
        return data['Close'].rolling(window=self.sma_period).mean()
    
    def generate_signals(self, data):
        data = data.copy()
        data['SMA'] = self._calculate_sma(data)
        data['Signal'] = 0
        for i in range(self.sma_period, len(data)):
            prev_close = data['Close'].iloc[i-1]
            prev_sma = data['SMA'].iloc[i-1]
            today_open = data['Open'].iloc[i]
            buy_signal = (
                prev_close <= prev_sma and
                today_open > prev_sma * (1 + self.percentage_above)
            )
            sell_signal = (
                prev_close >= prev_sma and
                today_open < prev_sma * (1 - self.percentage_below)
            )
            if buy_signal:
                data.loc[data.index[i], 'Signal'] = 1
            elif sell_signal:
                data.loc[data.index[i], 'Signal'] = -1
        return data