class BollingerBandsStrategy:
    def __init__(self, window=20, num_std=2):
        if window <= 0:
            raise ValueError('window must be greater than 0')
        if num_std <= 0:
            raise ValueError('num_std must be greater than 0')

        self.window = window
        self.num_std = num_std

    def _calculate_bands(self, data):
        middle_band = data['Close'].rolling(window=self.window).mean()
        rolling_std = data['Close'].rolling(window=self.window).std()

        data['BB_Middle'] = middle_band
        data['BB_Upper'] = middle_band + (self.num_std * rolling_std)
        data['BB_Lower'] = middle_band - (self.num_std * rolling_std)
        return data

    def generate_signals(self, data):
        data = data.copy()
        data = self._calculate_bands(data)
        data['Signal'] = 0

        for i in range(self.window + 1, len(data)):
            previous_close = data['Close'].iloc[i-1]
            two_days_ago_close = data['Close'].iloc[i-2]
            previous_lower = data['BB_Lower'].iloc[i-1]
            two_days_ago_lower = data['BB_Lower'].iloc[i-2]
            previous_middle = data['BB_Middle'].iloc[i-1]
            two_days_ago_middle = data['BB_Middle'].iloc[i-2]

            buy_signal = (
                two_days_ago_close <= two_days_ago_lower and
                previous_close > previous_lower
            )
            sell_signal = (
                two_days_ago_close <= two_days_ago_middle and
                previous_close > previous_middle
            )

            if buy_signal:
                data.loc[data.index[i], 'Signal'] = 1
            elif sell_signal:
                data.loc[data.index[i], 'Signal'] = -1

        return data
