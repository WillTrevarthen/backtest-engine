class DonchianBreakoutStrategy:
    def __init__(self, entry_window=20, exit_window=10):
        if entry_window <= 0:
            raise ValueError('entry_window must be greater than 0')
        if exit_window <= 0:
            raise ValueError('exit_window must be greater than 0')

        self.entry_window = entry_window
        self.exit_window = exit_window

    def generate_signals(self, data):
        data = data.copy()
        data['Donchian_High'] = data['High'].rolling(window=self.entry_window).max()
        data['Donchian_Low'] = data['Low'].rolling(window=self.exit_window).min()
        data['Signal'] = 0

        warmup_period = max(self.entry_window, self.exit_window)
        for i in range(warmup_period + 1, len(data)):
            previous_close = data['Close'].iloc[i-1]
            previous_high_channel = data['Donchian_High'].iloc[i-2]
            previous_low_channel = data['Donchian_Low'].iloc[i-2]

            buy_signal = previous_close > previous_high_channel
            sell_signal = previous_close < previous_low_channel

            if buy_signal:
                data.loc[data.index[i], 'Signal'] = 1
            elif sell_signal:
                data.loc[data.index[i], 'Signal'] = -1

        return data
