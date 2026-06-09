class SMACrossoverStrategy:
    def __init__(self, short_window=50, long_window=200):
        if short_window >= long_window:
            raise ValueError('short_window must be less than long_window')

        self.short_window = short_window
        self.long_window = long_window

    def _calculate_smas(self, data):
        data['SMA_Short'] = data['Close'].rolling(window=self.short_window).mean()
        data['SMA_Long'] = data['Close'].rolling(window=self.long_window).mean()
        return data
    
    def generate_signals(self, data):
        data = data.copy()
        data = self._calculate_smas(data)
        data['Signal'] = 0
        for i in range(self.long_window + 1, len(data)):
            previous_short_sma = data['SMA_Short'].iloc[i-1]
            previous_long_sma = data['SMA_Long'].iloc[i-1]
            two_days_ago_short_sma = data['SMA_Short'].iloc[i-2]
            two_days_ago_long_sma = data['SMA_Long'].iloc[i-2]

            buy_signal = (
                two_days_ago_short_sma <= two_days_ago_long_sma and
                previous_short_sma > previous_long_sma
            )
            sell_signal = (
                two_days_ago_short_sma >= two_days_ago_long_sma and
                previous_short_sma < previous_long_sma
            )

            if buy_signal:
                data.loc[data.index[i], 'Signal'] = 1
            elif sell_signal:
                data.loc[data.index[i], 'Signal'] = -1

        return data
