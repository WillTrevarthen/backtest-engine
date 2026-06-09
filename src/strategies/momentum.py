class MomentumStrategy:
    def __init__(self, window_size, momentum_threshold=0):
        if window_size <= 0:
            raise ValueError('window_size must be greater than 0')

        self.window_size = window_size
        self.momentum_threshold = momentum_threshold

    def generate_signals(self, data):
        data = data.copy()
        data['Momentum'] = data['Close'].pct_change(periods=self.window_size)
        data['Signal'] = 0

        for i in range(self.window_size + 2, len(data)):
            previous_momentum = data['Momentum'].iloc[i-1]
            two_days_ago_momentum = data['Momentum'].iloc[i-2]

            buy_signal = (
                two_days_ago_momentum <= self.momentum_threshold and
                previous_momentum > self.momentum_threshold
            )
            sell_signal = (
                two_days_ago_momentum >= -self.momentum_threshold and
                previous_momentum < -self.momentum_threshold
            )

            if buy_signal:
                data.loc[data.index[i], 'Signal'] = 1
            elif sell_signal:
                data.loc[data.index[i], 'Signal'] = -1

        return data
