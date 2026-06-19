class XLURatioStrategy:

    def __init__(self, xlu_data, z_score_window: int = 252, smoothing_window: int = 21, risk_off_threshold: float = 0.01, risk_on_threshold: float = 0):
        self.xlu_data = xlu_data
        self.z_score_window = z_score_window
        self.smoothing_window = smoothing_window
        self.risk_off_threshold = risk_off_threshold
        self.risk_on_threshold = risk_on_threshold
    
    def _price_column(self, data):
        if 'Adj Close' in data.columns:
            return 'Adj Close'
        return 'Close'

    def _add_xlu_data(self, data):
        xlu_close = self.xlu_data[self._price_column(self.xlu_data)].rename('XLU_Close')
        data['SPY_Close'] = data[self._price_column(data)]
        data = data.join(xlu_close, how='inner')
        return data.dropna(subset=['SPY_Close', 'XLU_Close'])
    
    def _calculate_ratio(self, data):
        quarter = data.index.to_period('Q')

        data['XLU_Rebased'] = data['XLU_Close'] / data.groupby(quarter)['XLU_Close'].transform('first')
        data['SPY_Rebased'] = data['SPY_Close'] / data.groupby(quarter)['SPY_Close'].transform('first')
        data['Intra_Quarter_Ratio'] = data['XLU_Rebased'] / data['SPY_Rebased']

        quarter_end_ratio = data.groupby(quarter)['Intra_Quarter_Ratio'].last()
        quarter_chain = quarter_end_ratio.cumprod().shift(fill_value=1)
        data['XLU_Ratio'] = data['Intra_Quarter_Ratio'] * quarter.map(quarter_chain)

        return data

    def _calculate_z_score(self, data):
        data['Ratio_MA'] = data['XLU_Ratio'].rolling(window=self.z_score_window).mean()
        data['Ratio_STD'] = data['XLU_Ratio'].rolling(window=self.z_score_window).std(ddof=0)
        data['Z_Score'] = (data['XLU_Ratio'] - data['Ratio_MA']) / data['Ratio_STD']
        data['Smoothed_Z_Score'] = data['Z_Score'].rolling(window=self.smoothing_window).mean()
        return data
    
    def generate_signals(self, data):
        data = self._add_xlu_data(data)
        data = self._calculate_ratio(data)
        data = self._calculate_z_score(data)

        data['Signal'] = 0

        for i in range(self.z_score_window + self.smoothing_window, len(data)):
            risk_off = data['Smoothed_Z_Score'].iloc[i-1] >= self.risk_off_threshold
            risk_on = data['Smoothed_Z_Score'].iloc[i-1] <= -self.risk_on_threshold

            if risk_on:
                data.loc[data.index[i], 'Signal'] = 1
            elif risk_off:
                data.loc[data.index[i], 'Signal'] = -1

        return data
