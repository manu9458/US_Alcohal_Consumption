import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.seasonal import seasonal_decompose
from scipy import stats
import ruptures as rpt
import statsmodels.api as sm

logger = logging.getLogger(__name__)

class AnomalyDetector:
    """
    Identifies outliers and structural shifts in long-term consumption patterns
    utilizing Isolation Forests, Z-score thresholds, and PELT change-point detection.
    """
    def __init__(self, data_path: str):
        self.df = pd.read_csv(data_path)
        logger.info(f"AnomalyDetector instantiated with data shape: {self.df.shape}")

    def get_state_series(self, state: str) -> pd.DataFrame:
        if state.lower() == 'national':
            ts = self.df.groupby('year')['ethanol_all_drinks_gallons_per_capita'].mean().reset_index()
        else:
            ts = self.df[self.df['state'].str.lower() == state.lower()][['year', 'ethanol_all_drinks_gallons_per_capita']].copy()
            
        ts.columns = ['year', 'consumption']
        return ts.sort_values('year').reset_index(drop=True)

    def detect_z_score_anomalies(self, state: str, threshold: float = 2.5) -> pd.DataFrame:
        """Flags statistical outliers using robust Z-score standardizations."""
        ts = self.get_state_series(state)
        
        # Calculate Rolling Z-score to account for long term trends
        window_size = 5
        ts['rolling_mean'] = ts['consumption'].rolling(window=window_size, min_periods=1).mean()
        ts['rolling_std'] = ts['consumption'].rolling(window=window_size, min_periods=1).std()
        
        # Handle zero division for initial periods
        ts['rolling_std'] = ts['rolling_std'].replace(0, np.nan).fillna(method='bfill')
        
        ts['z_score'] = (ts['consumption'] - ts['rolling_mean']) / ts['rolling_std']
        ts['is_anomaly_z'] = (np.abs(ts['z_score']) > threshold).astype(int)
        
        anomalies = ts[ts['is_anomaly_z'] == 1]
        logger.info(f"Z-Score detected {len(anomalies)} anomalies for {state}")
        return ts

    def detect_isolation_forest(self, state: str, contamination: float = 0.05) -> pd.DataFrame:
        """Applies an Isolation Forest model to flag multivariate outliers."""
        ts = self.get_state_series(state)
        
        # Feature engineering for isolation forest
        ts['diff1'] = ts['consumption'].diff().fillna(0)
        ts['rolling_mean'] = ts['consumption'].rolling(window=3, min_periods=1).mean()
        
        X = ts[['consumption', 'diff1', 'rolling_mean']]
        
        iso_forest = IsolationForest(contamination=contamination, random_state=42)
        ts['is_anomaly_if'] = iso_forest.fit_predict(X)
        
        # Isolation Forest outputs -1 for anomalous and 1 for normal
        ts['is_anomaly_if'] = ts['is_anomaly_if'].map({-1: 1, 1: 0})
        
        anomalies = ts[ts['is_anomaly_if'] == 1]
        logger.info(f"Isolation Forest detected {len(anomalies)} anomalies for {state}")
        return ts

    def find_structural_breaks(self, state: str, penalty: float = 1.0) -> List[int]:
        """
        Calculates distinct changepoints using the Pruned Exact Linear Time (PELT) algorithm.
        Identifies structural shift years based on L2 cost minimization.
        """
        ts = self.get_state_series(state)
        signal = ts['consumption'].values
        
        algo = rpt.Pelt(model="l2", min_size=5).fit(signal)
        try:
            # Predict changepoint indices
            result_indices = algo.predict(pen=penalty)
            
            # Convert indices to years (ignoring the last index which is list length)
            break_years = []
            for idx in result_indices[:-1]:
                # ruptures indices are 1-based or point to end of segment
                year = ts.iloc[idx - 1]['year']
                break_years.append(year)
                
            logger.info(f"PELT identified {len(break_years)} structural breaks for {state}: {break_years}")
            return break_years
            
        except Exception as e:
            logger.error(f"Failed to compute structural breaks: {str(e)}")
            return []

    def run_chow_test(self, state: str, break_year: int) -> Dict:
        """
        Executes a formal statistical Chow Test to verify 
        if distinct regression lines exist before and after the breakpoint.
        """
        ts = self.get_state_series(state)
        ts['time'] = np.arange(1, len(ts) + 1)
        
        try:
            # Full model
            X = sm.add_constant(ts['time'])
            y = ts['consumption']
            results_full = sm.OLS(y, X).fit()
            ssr_full = results_full.ssr
            
            # Split model
            pre_break = ts[ts['year'] < break_year]
            post_break = ts[ts['year'] >= break_year]
            
            if len(pre_break) < 3 or len(post_break) < 3:
                return {}
                
            X_pre = sm.add_constant(pre_break['time'])
            y_pre = pre_break['consumption']
            ssr_pre = sm.OLS(y_pre, X_pre).fit().ssr
            
            X_post = sm.add_constant(post_break['time'])
            y_post = post_break['consumption']
            ssr_post = sm.OLS(y_post, X_post).fit().ssr
            
            # Chow test statistic calculation
            k = 2 # Intercept and slope
            N = len(ts)
            
            numerator = (ssr_full - (ssr_pre + ssr_post)) / k
            denominator = (ssr_pre + ssr_post) / (N - 2 * k)
            chow_stat = numerator / denominator
            
            # p-value using F-distribution
            p_value = 1 - stats.f.cdf(chow_stat, k, N - 2 * k)
            
            return {
                'break_year': break_year,
                'chow_statistic': chow_stat,
                'p_value': p_value,
                'is_significant': p_value < 0.05,
                'interpretation': f"Structural break at {break_year} is {'significant' if p_value < 0.05 else 'not significant'}."
            }
        except Exception as e:
            logger.error(f"Chow Test calculation failed: {str(e)}")
            return {}

    def compile_anomaly_report(self, state: str) -> Dict:
        """Aggregates an analytical report of all outliers and structural shifts."""
        z_res = self.detect_z_score_anomalies(state)
        if_res = self.detect_isolation_forest(state)
        breaks = self.find_structural_breaks(state)
        
        z_anomalies = z_res[z_res['is_anomaly_z'] == 1][['year', 'z_score']].to_dict('records')
        
        chow_test_results = [self.run_chow_test(state, b_year) for b_year in breaks]
        valid_chow_tests = [res for res in chow_test_results if res]

        report = {
            'state': state,
            'z_score_anomalies': z_anomalies,
            'isolation_forest_anomaly_years': if_res[if_res['is_anomaly_if'] == 1]['year'].tolist(),
            'structural_breaks_detected': valid_chow_tests,
            'severity_score': len(z_anomalies) + len(breaks) * 2
        }

        return report
