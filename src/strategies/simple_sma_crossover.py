class SimpleSMACrossover:
    def __init__(self, short_window: int = 20, long_window: int = 100):
        self.short_window = short_window
        self.long_window = long_window
    
    def _calculate_smas(self, data):
        data['SMA_Short'] = data['Close'].rolling(window = self.short_window).mean()
        data['SMA_Long'] = data['Close'].rolling(window = self.long_window).mean()
        return data

    def generate_signals(self, data):
        data = self._calculate_smas(data)
        data['Signal'] = 0

        for i in range(self.long_window + 1, len(data)):
            buy_signal = (
                data['SMA_Short'].iloc[i-1] > data['SMA_Long'].iloc[i-1]
                and data['Regime'].iloc[i-1] == 'momentum'
            )
            sell_signal = (
                data['SMA_Short'].iloc[i-1] <= data['SMA_Long'].iloc[i-1]
                or data['Regime'].iloc[i-1] == 'mean_reverting'
            )
            if buy_signal:
                data.loc[data.index[i], 'Signal'] = 1
            elif sell_signal:
                data.loc[data.index[i], 'Signal'] = -1
        return data
    