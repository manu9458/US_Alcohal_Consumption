import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import logging
from typing import Dict, Tuple

logger = logging.getLogger(__name__)

class PolicyAnalyzer:
    """
    Evaluates policy impact and external shocks (e.g., COVID-19, 2008 Financial Crisis)
    using Interrupted Time Series (ITS) analysis and synthetic counterfactual modeling.
    """
    def __init__(self, data_path: str):
        self.df = pd.read_csv(data_path)
        logger.info(f"Initialized PolicyAnalyzer with data shape: {self.df.shape}")

    def get_state_series(self, state: str) -> pd.DataFrame:
        """Isolates the time series for a specific state or national average."""
        if state.lower() == 'national':
            ts = self.df.groupby('year')['ethanol_all_drinks_gallons_per_capita'].mean().reset_index()
        else:
            ts = self.df[self.df['state'].str.lower() == state.lower()][['year', 'ethanol_all_drinks_gallons_per_capita']].copy()
            
        ts.columns = ['year', 'consumption']
        ts = ts.sort_values('year').reset_index(drop=True)
        return ts

    def verify_intervention_year(self, ts: pd.DataFrame, intervention_year: int) -> bool:
        """Validates if sufficient data exists pre/post intervention."""
        pre_period = ts[ts['year'] < intervention_year]
        post_period = ts[ts['year'] >= intervention_year]
        
        if len(pre_period) < 5 or len(post_period) < 3:
            logger.warning(f"Insufficient longitudinal data for intervention year {intervention_year}.")
            return False
            
        return True

    def run_interrupted_time_series(self, state: str, intervention_year: int) -> Dict:
        """
        Fits a segmented regression model to test for immediate level shifts 
        and trend alterations following an event.
        Returns the OLS regression results and key findings.
        """
        ts = self.get_state_series(state)
        
        if not self.verify_intervention_year(ts, intervention_year):
            return {}

        # ITS features
        ts['time'] = np.arange(1, len(ts) + 1)
        ts['intervention'] = (ts['year'] >= intervention_year).astype(int)
        ts['time_after_intervention'] = np.where(ts['year'] >= intervention_year, 
                                                 ts['time'] - ts[ts['year'] == intervention_year]['time'].values[0] + 1, 
                                                 0)

        X = sm.add_constant(ts[['time', 'intervention', 'time_after_intervention']])
        y = ts['consumption']

        model = sm.OLS(y, X).fit()
        
        # Calculate percent effect size based on immediate shift (level effect)
        pre_intervention_level = ts[ts['year'] == intervention_year - 1]['consumption'].values[0]
        level_change = model.params['intervention']
        percent_effect = (level_change / pre_intervention_level) * 100
        
        # P-values
        p_val_level = model.pvalues['intervention']
        p_val_trend = model.pvalues['time_after_intervention']

        logger.info(f"ITS Results for {state} @ {intervention_year} - "
                    f"Level Shift: {level_change:.3f} ({percent_effect:.1f}%), p={p_val_level:.4f}")

        # Compute counterfactual
        ts['counterfactual'] = model.params['const'] + model.params['time'] * ts['time']
        
        results = {
            'model': model.summary().as_text(),
            'state': state,
            'intervention_year': intervention_year,
            'effect_size_absolute': level_change,
            'effect_size_percent': percent_effect,
            'p_value_level_shift': p_val_level,
            'p_value_trend_change': p_val_trend,
            'statistically_significant': p_val_level < 0.05,
            'data': ts
        }

        return results

    def analyze_major_events(self, state: str) -> Dict[str, Dict]:
        """Runs batch analysis for standard recognized shocks."""
        events = {
            "financial_crisis_2008": 2008,
            "covid_19_pandemic": 2020
        }
        
        event_impacts = {}
        for event_name, year in events.items():
            results = self.run_interrupted_time_series(state, year)
            if results:
                event_impacts[event_name] = results
                
        return event_impacts
