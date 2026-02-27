import pandas as pd
import numpy as np
import logging
import os
from typing import Dict, Tuple

logger = logging.getLogger(__name__)

class ScenarioSimulator:
    """
    Simulates macro-economic and policy-driven consumption futures 
    by augmenting base ML forecast trajectories with user-defined compound modifiers.
    """
    def __init__(self, forecast_path: str):
        self.forecast_path = forecast_path
        if os.path.exists(self.forecast_path):
            self.base_forecast = pd.read_csv(self.forecast_path)
            # Ensure proper datetime casting for consistent operations
            self.base_forecast['ds'] = pd.to_datetime(self.base_forecast['ds'])
            logger.info(f"Loaded base forecast with {len(self.base_forecast)} periods.")
        else:
            self.base_forecast = None
            logger.warning("No pre-computed forecast file found.")

    def apply_growth_modifier(self, modifier_pct: float) -> pd.DataFrame:
        """Applies a compounded annual growth change over the baseline forecast."""
        if self.base_forecast is None:
            raise ValueError("Base forecast not loaded.")
            
        sim = self.base_forecast.copy()
        sim_years = len(sim)
        
        # Modifier is interpreted as annual compound adjustment (e.g., +2% or -1.5%)
        compound_factors = [(1 + (modifier_pct / 100)) ** i for i in range(sim_years)]
        
        sim['yhat_simulated'] = sim['yhat'] * compound_factors
        sim['modifier'] = modifier_pct
        
        return sim

    def run_simulation(self, high_growth_mod: float = 3.5, low_growth_mod: float = -2.0) -> pd.DataFrame:
        """
        Executes a tri-state simulation producing baseline, high, and low trajectories 
        for immediate macro-analytical review.
        """
        if self.base_forecast is None:
             raise ValueError("Base forecast not loaded.")

        df_base = self.base_forecast.copy()
        df_base['Scenario'] = 'Baseline'
        df_base['yhat_simulated'] = df_base['yhat']
        
        # High Scenario
        df_high = self.apply_growth_modifier(high_growth_mod)
        df_high['Scenario'] = 'High Growth'
        
        # Low Scenario
        df_low = self.apply_growth_modifier(low_growth_mod)
        df_low['Scenario'] = 'Low Growth'

        # Synthesize analytical view
        combined = pd.concat([df_base, df_high, df_low], ignore_index=True)
        
        logger.info(f"Simulation completed for {len(self.base_forecast)} periods across 3 scenarios.")
        return combined

    def compute_scenario_deltas(self, sim_results: pd.DataFrame) -> pd.DataFrame:
        """Extracts terminal year KPIs and computes quantitative deltas against baseline."""
        terminal_year = sim_results['ds'].max()
        terminal_data = sim_results[sim_results['ds'] == terminal_year]
        
        baseline_val = terminal_data[terminal_data['Scenario'] == 'Baseline']['yhat_simulated'].values[0]
        
        summary = terminal_data[['Scenario', 'yhat_simulated']].copy()
        summary.rename(columns={'yhat_simulated': 'Terminal_Value'}, inplace=True)
        
        summary['Abs_Difference_vs_Base'] = summary['Terminal_Value'] - baseline_val
        summary['Pct_Difference_vs_Base'] = (summary['Abs_Difference_vs_Base'] / baseline_val) * 100
        
        return summary
