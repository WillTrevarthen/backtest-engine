class KalmanMomentumEnsembleStrategy:
    def __init__(
        self,
        momentum_window=20,
        momentum_threshold=0,
        process_variance=1e-5,
        measurement_variance=0.01,
        slope_threshold=0,
    ):
        if momentum_window <= 0:
            raise ValueError('momentum_window must be greater than 0')
        if process_variance <= 0:
            raise ValueError('process_variance must be greater than 0')
        if measurement_variance <= 0:
            raise ValueError('measurement_variance must be greater than 0')

        self.momentum_window = momentum_window
        self.momentum_threshold = momentum_threshold
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.slope_threshold = slope_threshold

    def _calculate_kalman_trend(self, close):
        estimates = []
        estimate = close.iloc[0]
        error_estimate = 1.0

        for price in close:
            error_estimate = error_estimate + self.process_variance
            kalman_gain = error_estimate / (error_estimate + self.measurement_variance)
            estimate = estimate + kalman_gain * (price - estimate)
            error_estimate = (1 - kalman_gain) * error_estimate
            estimates.append(estimate)

        return close.copy().astype(float).rename('Kalman_Trend').to_frame().assign(Kalman_Trend=estimates)['Kalman_Trend']

    def generate_signals(self, data):
        data = data.copy()
        data['Kalman_Trend'] = self._calculate_kalman_trend(data['Close'])
        data['Kalman_Slope'] = data['Kalman_Trend'].diff()
        data['Momentum'] = data['Close'].pct_change(periods=self.momentum_window)
        data['Signal'] = 0

        for i in range(self.momentum_window + 2, len(data)):
            previous_slope = data['Kalman_Slope'].iloc[i-1]
            previous_momentum = data['Momentum'].iloc[i-1]
            two_days_ago_slope = data['Kalman_Slope'].iloc[i-2]
            two_days_ago_momentum = data['Momentum'].iloc[i-2]

            previous_ensemble_bullish = (
                previous_slope > self.slope_threshold and
                previous_momentum > self.momentum_threshold
            )
            previous_ensemble_bearish = (
                previous_slope < -self.slope_threshold or
                previous_momentum < -self.momentum_threshold
            )
            two_days_ago_ensemble_bullish = (
                two_days_ago_slope > self.slope_threshold and
                two_days_ago_momentum > self.momentum_threshold
            )

            buy_signal = (
                not two_days_ago_ensemble_bullish and
                previous_ensemble_bullish
            )
            sell_signal = (
                two_days_ago_ensemble_bullish and
                previous_ensemble_bearish
            )

            if buy_signal:
                data.loc[data.index[i], 'Signal'] = 1
            elif sell_signal:
                data.loc[data.index[i], 'Signal'] = -1

        return data
