class ATRBreakoutStrategy:
    def __init__(self, atr_period=14, breakout_window=20, atr_multiplier=1.5):
        if atr_period <= 0:
            raise ValueError('atr_period must be greater than 0')
        if breakout_window <= 0:
            raise ValueError('breakout_window must be greater than 0')
        if atr_multiplier <= 0:
            raise ValueError('atr_multiplier must be greater than 0')

        self.atr_period = atr_period
        self.breakout_window = breakout_window
        self.atr_multiplier = atr_multiplier

    def _calculate_atr(self, data):
        high_low = data['High'] - data['Low']
        high_close = (data['High'] - data['Close'].shift(1)).abs()
        low_close = (data['Low'] - data['Close'].shift(1)).abs()
        true_range = high_low.to_frame('high_low')
        true_range['high_close'] = high_close
        true_range['low_close'] = low_close

        return true_range.max(axis=1).ewm(alpha=1 / self.atr_period, adjust=False).mean()

    def generate_signals(self, data):
        data = data.copy()
        data['ATR'] = self._calculate_atr(data)
        data['Breakout_Middle'] = data['Close'].rolling(window=self.breakout_window).mean()
        data['Breakout_Upper'] = data['Breakout_Middle'] + (self.atr_multiplier * data['ATR'])
        data['Breakout_Lower'] = data['Breakout_Middle'] - (self.atr_multiplier * data['ATR'])
        data['Signal'] = 0

        warmup_period = max(self.atr_period, self.breakout_window)
        for i in range(warmup_period + 1, len(data)):
            previous_close = data['Close'].iloc[i-1]
            previous_upper = data['Breakout_Upper'].iloc[i-1]
            previous_lower = data['Breakout_Lower'].iloc[i-1]

            buy_signal = previous_close > previous_upper
            sell_signal = previous_close < previous_lower

            if buy_signal:
                data.loc[data.index[i], 'Signal'] = 1
            elif sell_signal:
                data.loc[data.index[i], 'Signal'] = -1

        return data
