class SMAAcceleration:
    def __init__(self, short_window: int = 20, long_window: int = 100, vol_window: int = 20, allowed_regimes: list | None = None) -> None:
        if short_window >= long_window:
            raise ValueError('short_window must be less than long_window')

        self.short_window = short_window
        self.long_window = long_window
        self.vol_window = vol_window
        self.allowed_regimes = allowed_regimes or ['momentum']
    
    def _calculate_returns(self, data):
        if 'Returns' not in data.columns.to_list():
            data['Returns'] = data['Close'].pct_change()
        return data
    
    def _calculate_smas(self, data):
        data['SMA_Short'] = data['Close'].rolling(window=self.short_window).mean()
        data['SMA_Long'] = data['Close'].rolling(window=self.long_window).mean()
        return data
    
    def _calculate_spread(self, data):
        data['Spread'] = data['SMA_Short'] - data['SMA_Long']
        return data
    
    def _calculate_normalised_spread(self, data):
        data['Normalised_Spread'] = data['Spread'] / data['Close']
        return data
    
    def _calculate_velocity(self, data):
        data['Velocity'] = data['Normalised_Spread'] - data['Normalised_Spread'].shift(1)
        return data
    
    def _calculate_acceleration(self, data):
        data['Acceleration'] = data['Velocity'] - data['Velocity'].shift(1)
        return data
    
    def _add_volatility_filter(self, data):
        data['Volatility'] = data['Returns'].rolling(window=self.vol_window).std()
        data['Volatility_Filter'] = data['Volatility'] < data['Volatility'].rolling(self.long_window).mean()
        return data
    
    def _add_regime_filter(self, data):
        if 'Regime' not in data.columns:
            data['Regime'] = 'momentum'

        data['Regime_Filter'] = data['Regime'].isin(self.allowed_regimes)
        return data

    def generate_signals(self, data):
        data = data.copy()
        data = self._calculate_returns(data)
        data = self._calculate_smas(data)
        data = self._calculate_spread(data)
        data = self._calculate_normalised_spread(data)
        data = self._calculate_velocity(data)
        data = self._calculate_acceleration(data)
        data = self._add_volatility_filter(data)
        data = self._add_regime_filter(data)
        data['Acceleration_Up'] = (data['Acceleration'] > 0) & (data['Acceleration'].shift(1) > 0)
        data['Acceleration_Down'] = (data['Acceleration'] < 0) & (data['Acceleration'].shift(1) < 0)
        data['Signal'] = 0

        for i in range(self.long_window + 1, len(data)):
            buy_signal = (
                data['SMA_Short'].iloc[i - 1] > data['SMA_Long'].iloc[i - 1]
                and data['Acceleration_Up'].iloc[i - 1]
                and data['Volatility_Filter'].iloc[i - 1]
                and data['Regime_Filter'].iloc[i - 1]
            )

            sell_signal = (
                data['Acceleration_Down'].iloc[i - 1]
                or data['SMA_Short'].iloc[i - 1] < data['SMA_Long'].iloc[i - 1]
                or data['Regime'] is False
            )

            if buy_signal:
                data.loc[data.index[i], 'Signal'] = 1
            elif sell_signal:
                data.loc[data.index[i], 'Signal'] = -1
            
        return data
