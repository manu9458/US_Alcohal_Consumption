import os
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose

logger = logging.getLogger(__name__)

class DataPreprocessor:
    """
    Handles data ingestion, cleaning, validation, and exploratory data analysis
    for the US Alcohol Consumption dataset.
    """
    def __init__(self, raw_data_path: str, processed_data_path: str):
        self.raw_data_path = raw_data_path
        self.processed_data_path = processed_data_path
        self.df = None

    def load_data(self) -> pd.DataFrame:
        """Loads raw data from the specified path."""
        try:
            self.df = pd.read_csv(self.raw_data_path)
            logger.info(f"Loaded {len(self.df)} records from {self.raw_data_path}")
            return self.df
        except Exception as e:
            logger.error(f"Failed to load data: {str(e)}")
            raise

    def clean_data(self) -> pd.DataFrame:
        """
        Cleans data by standardizing column names, dropping duplicates,
        and handling missing values.
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")

        # Standardize column names
        self.df.columns = [c.strip().lower().replace(" ", "_") for c in self.df.columns]

        # Drop complete duplicates
        initial_len = len(self.df)
        self.df.drop_duplicates(inplace=True)
        dropped = initial_len - len(self.df)
        if dropped > 0:
            logger.info(f"Dropped {dropped} duplicate rows.")

        # Handle missing values - ffill works well for slow-moving consumption data
        # We sort by state and year first to ensure logical filling
        self.df.sort_values(by=["state", "year"], inplace=True)
        missing_count = self.df.isnull().sum().sum()
        if missing_count > 0:
            logger.warning(f"Found {missing_count} missing values. Forward-filling within states.")
            self.df = self.df.groupby("state").ffill()
            # If any remain at the start of a series, backfill
            self.df = self.df.groupby("state").bfill()

        # Target variable we usually care about is all drinks
        if 'ethanol_all_drinks_gallons_per_capita' not in self.df.columns:
            logger.error("Target column missing from dataset.")

        return self.df

    def validate_data(self) -> bool:
        """Validates the structural integrity of the cleaned data."""
        if self.df is None:
            return False
            
        required_cols = ['state', 'year', 'ethanol_all_drinks_gallons_per_capita']
        for col in required_cols:
            if col not in self.df.columns:
                logger.error(f"Validation failed: Missing {col}")
                return False

        if not self.df['year'].dtype in [np.int64, int, np.int32]:
            logger.warning("Year column is not integer type. Converting.")
            self.df['year'] = self.df['year'].astype(int)

        if self.df['ethanol_all_drinks_gallons_per_capita'].min() < 0:
            logger.error("Validation failed: Negative consumption values found.")
            return False

        logger.info("Data validation passed.")
        return True

    def save_processed_data(self):
        """Saves the cleaned dataset to the processed directory."""
        if self.df is None:
            raise ValueError("Cannot save empty DataFrame.")
            
        os.makedirs(os.path.dirname(self.processed_data_path), exist_ok=True)
        self.df.to_csv(self.processed_data_path, index=False)
        logger.info(f"Saved processed data to {self.processed_data_path}")

    def plot_long_term_trends(self, states: list = None, save_path: str = None):
        """Visualizes long term trends for selected states or national average."""
        if self.df is None:
            raise ValueError("Data not loaded.")

        plt.figure(figsize=(12, 6))
        
        if states:
            for state in states:
                state_data = self.df[self.df['state'] == state.lower()]
                plt.plot(state_data['year'], state_data['ethanol_all_drinks_gallons_per_capita'], 
                         label=state.title(), linewidth=2)
            plt.title("Long-Term Alcohol Consumption Trends by State")
        else:
            national_avg = self.df.groupby('year')['ethanol_all_drinks_gallons_per_capita'].mean().reset_index()
            plt.plot(national_avg['year'], national_avg['ethanol_all_drinks_gallons_per_capita'], 
                     label='National Average', color='navy', linewidth=3)
            plt.title("Long-Term National Alcohol Consumption Trend")

        plt.xlabel("Year")
        plt.ylabel("Gallons per Capita")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300)
            logger.info(f"Trend plot saved to {save_path}")
        else:
            plt.show()
        plt.close()

    def check_stationarity(self, series: pd.Series) -> dict:
        """
        Performs Augmented Dickey-Fuller test to check for stationarity.
        Returns test statistics and p-value.
        """
        result = adfuller(series.dropna())
        is_stationary = result[1] < 0.05
        
        stats = {
            'adf_statistic': result[0],
            'p_value': result[1],
            'critical_values': result[4],
            'is_stationary': is_stationary
        }
        
        logger.info(f"Stationarity Check: p-value={stats['p_value']:.4f} -> "
                    f"{'Stationary' if is_stationary else 'Non-Stationary'}")
        
        return stats

    def decompose_time_series(self, state: str, save_path: str = None):
        """
        Decomposes the time series for a given state into trend, seasonal, and residual components.
        Note: Annual data usually lacks typical yearly seasonality, but decadal cycles might exist.
        """
        state_data = self.df[self.df['state'] == state.lower()].sort_values('year')
        state_data.set_index('year', inplace=True)
        
        series = state_data['ethanol_all_drinks_gallons_per_capita']
        
        # Period 12 for decadal or long-term cycles in annual data, if applicable.
        # Otherwise, statsmodels requires period >= 2
        decomposition = seasonal_decompose(series, model='additive', period=5)
        
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
        decomposition.observed.plot(ax=axes[0], title='Observed')
        decomposition.trend.plot(ax=axes[1], title='Trend')
        decomposition.seasonal.plot(ax=axes[2], title='Seasonal')
        decomposition.resid.plot(ax=axes[3], title='Residual')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
            logger.info(f"Decomposition plot saved to {save_path}")
        else:
            plt.show()
        plt.close()
        
        return decomposition

    def run_pipeline(self) -> pd.DataFrame:
        """Executes the standard data engineering pipeline."""
        self.load_data()
        self.clean_data()
        if self.validate_data():
            self.save_processed_data()
        return self.df
