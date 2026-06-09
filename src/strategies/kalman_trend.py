class KalmanTrendStrategy:
    def __init__(self, process_variance=1e-5, measurement_variance=0.01, slope_threshold=0):
        if process_variance <= 0:
            raise ValueError('process_variance must be greater than 0')
        if measurement_variance <= 0:
            raise ValueError('measurement_variance must be greater than 0')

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
        data['Signal'] = 0

        for i in range(3, len(data)):
            previous_slope = data['Kalman_Slope'].iloc[i-1]
            two_days_ago_slope = data['Kalman_Slope'].iloc[i-2]

            buy_signal = (
                two_days_ago_slope <= self.slope_threshold and
                previous_slope > self.slope_threshold
            )
            sell_signal = (
                two_days_ago_slope >= -self.slope_threshold and
                previous_slope < -self.slope_threshold
            )

            if buy_signal:
                data.loc[data.index[i], 'Signal'] = 1
            elif sell_signal:
                data.loc[data.index[i], 'Signal'] = -1

        return data
