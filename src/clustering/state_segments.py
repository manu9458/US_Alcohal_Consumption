import pandas as pd
import numpy as np
import logging
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from typing import Dict, Tuple

logger = logging.getLogger(__name__)

class StateSegmenter:
    """
    Engineers behavioral features for US states regarding alcohol consumption
    and partitions geographic segments using K-Means and Agglomerative methodologies.
    """
    def __init__(self, data_path: str):
        self.df = pd.read_csv(data_path)
        self.feature_df = None
        self.scaled_features = None
        self.scaler = StandardScaler()
        self.pca_result = None
        
        logger.info(f"StateSegmenter initialized with data shape: {self.df.shape}")

    def engineer_features(self) -> pd.DataFrame:
        """
        Derives key structural dimensions per state:
        Mean consumption, volatility (std/mean), growth rate, slope, and standard deviation.
        """
        states = self.df['state'].unique()
        features = []

        for state in states:
            if state.lower() == 'national':
                continue
                
            state_data = self.df[self.df['state'] == state].sort_values('year')
            consump = state_data['ethanol_all_drinks_gallons_per_capita'].values
            
            if len(consump) < 10:
                logger.warning(f"Skipping {state} due to insufficient data length.")
                continue

            avg_con = np.mean(consump)
            volatility = np.std(consump) / avg_con if avg_con != 0 else 0
            
            # End-to-end discrete growth rate
            cagr = (consump[-1] / consump[0]) ** (1/len(consump)) - 1 if consump[0] > 0 else 0
            
            # Simple linear trend slope
            x = np.arange(len(consump))
            slope, _ = np.polyfit(x, consump, 1)

            features.append({
                'state': state,
                'avg_consumption': avg_con,
                'volatility': volatility,
                'growth_rate': cagr,
                'trend_slope': slope
            })
            
        self.feature_df = pd.DataFrame(features).set_index('state')
        
        # We scale features to ensure equal distance weighting for clustering algorithms
        self.scaled_features = self.scaler.fit_transform(self.feature_df)
        
        logger.info(f"Engineered features for {len(self.feature_df)} states.")
        return self.feature_df

    def determine_optimal_k(self, max_clusters: int = 10) -> int:
        """Computes silhouette scores to algorithmically dictate optimal partitioning."""
        if self.scaled_features is None:
            self.engineer_features()
            
        best_k = 3
        best_score = -1

        for k in range(2, max_clusters + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(self.scaled_features)
            score = silhouette_score(self.scaled_features, labels)
            
            if score > best_score:
                best_score = score
                best_k = k
                
        logger.info(f"Optimal clusters based on Silhouette metric: {best_k} (Score: {best_score:.3f})")
        return best_k

    def run_clustering(self, apply_pca: bool = True) -> pd.DataFrame:
        """Executes K-Means grouping and outputs augmented descriptive dataframe."""
        if self.scaled_features is None:
            self.engineer_features()

        optimal_k = self.determine_optimal_k()
        
        # Primary KMeans Modeling
        kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        kmeans_labels = kmeans.fit_predict(self.scaled_features)
        
        # Hierarchical comparative
        agg = AgglomerativeClustering(n_clusters=optimal_k)
        agg_labels = agg.fit_predict(self.scaled_features)

        self.feature_df['kmeans_cluster'] = kmeans_labels
        self.feature_df['hierarchical_cluster'] = agg_labels

        if apply_pca:
            # 2-component reduction for visual mapping overlay
            pca = PCA(n_components=2)
            self.pca_result = pca.fit_transform(self.scaled_features)
            
            self.feature_df['pca_1'] = self.pca_result[:, 0]
            self.feature_df['pca_2'] = self.pca_result[:, 1]
            
            var_explained = pca.explained_variance_ratio_
            logger.info(f"PCA reduced dimensions. Variance explained: {sum(var_explained)*100:.1f}%")

        return self.feature_df

    def summarize_clusters(self) -> pd.DataFrame:
        """Provides interpretative aggregations per structural group."""
        if 'kmeans_cluster' not in self.feature_df.columns:
            self.run_clustering()
            
        # Descriptive insights for UI parsing
        summary = self.feature_df.groupby('kmeans_cluster').agg({
            'avg_consumption': ['mean', 'std'],
            'volatility': 'mean',
            'growth_rate': 'mean',
            'trend_slope': 'mean',
            'kmeans_cluster': 'count'
        }).round(4)
        
        summary.columns = ['Mean_Consumption', 'Consumption_Std', 'Mean_Volatility', 'Mean_Growth', 'Mean_Trend', 'State_Count']
        
        logger.info(f"Cluster profiles generated.")
        return summary
