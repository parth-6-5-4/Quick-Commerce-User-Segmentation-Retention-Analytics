import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from umap.umap_ import UMAP
from datetime import timedelta

class Analyzer:
    def __init__(self, master_df):
        self.df = master_df

    def calculate_rfm(self):
        """Calculates Recency, Frequency, and Monetary value for each customer."""
        # Filter for delivered orders only
        delivered = self.df[self.df['order_status'] == 'delivered'].copy()
        
        # Reference date (max date in dataset + 1 day)
        max_date = delivered['order_purchase_timestamp'].max() + timedelta(days=1)
        
        rfm = delivered.groupby('customer_unique_id').agg({
            'order_purchase_timestamp': lambda x: (max_date - x.max()).days, # Recency
            'order_id': 'nunique', # Frequency
            'payment_value': 'sum' # Monetary
        }).reset_index()
        
        rfm.columns = ['customer_unique_id', 'Recency', 'Frequency', 'Monetary']
        return rfm

    def perform_clustering(self, rfm_df, n_clusters=4, n_neighbors=20, min_dist=0.3):
        """Performs K-Means clustering with UMAP embeddings for visualization."""
        features = ['Recency', 'Frequency', 'Monetary']
        rfm_copy = rfm_df.copy()
        X = rfm_copy[features]
        
        # Log transformation for skewed data (Monetary and Frequency often skewed)
        X_transformed = X.copy()
        X_transformed['Monetary'] = np.log1p(X_transformed['Monetary'])
        X_transformed['Frequency'] = np.log1p(X_transformed['Frequency'])
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_transformed)
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        rfm_copy['Cluster'] = kmeans.fit_predict(X_scaled)
        
        if len(X_scaled) < 2:
            rfm_copy['UMAP_1'] = 0.0
            rfm_copy['UMAP_2'] = 0.0
            return rfm_copy

        effective_neighbors = max(2, min(n_neighbors, len(X_scaled) - 1))
        try:
            umap_model = UMAP(
                n_neighbors=effective_neighbors, 
                min_dist=min_dist, 
                random_state=42,
                low_memory=True,
                n_jobs=1  # Reduce parallelization to avoid memory issues
            )
            embedding = umap_model.fit_transform(X_scaled)
            rfm_copy['UMAP_1'] = embedding[:, 0]
            rfm_copy['UMAP_2'] = embedding[:, 1]
        except Exception as e:
            print(f"UMAP failed: {e}. Using PCA fallback.")
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2, random_state=42)
            embedding = pca.fit_transform(X_scaled)
            rfm_copy['UMAP_1'] = embedding[:, 0]
            rfm_copy['UMAP_2'] = embedding[:, 1]
        
        return rfm_copy

    def cohort_analysis(self):
        """Performs cohort analysis based on retention."""
        df = self.df[['customer_unique_id', 'order_id', 'order_purchase_timestamp']].drop_duplicates()
        
        # robust cohort calculation
        df['order_month'] = df['order_purchase_timestamp'].dt.to_period('M')
        df['cohort'] = df.groupby('customer_unique_id')['order_purchase_timestamp'] \
                         .transform('min').dt.to_period('M')
        
        cohort_data = df.groupby(['cohort', 'order_month']).agg(n_customers=('customer_unique_id', 'nunique')).reset_index()
        
        # Calculate period number as integer difference
        cohort_data['period_number'] = (cohort_data.order_month.dt.year - cohort_data.cohort.dt.year) * 12 + \
                                       (cohort_data.order_month.dt.month - cohort_data.cohort.dt.month)
        
        cohort_pivot = cohort_data.pivot_table(index='cohort', columns='period_number', values='n_customers')
        cohort_size = cohort_pivot.iloc[:, 0]
        retention_matrix = cohort_pivot.divide(cohort_size, axis=0)
        
        return retention_matrix

    def delivery_analysis(self):
        """Analyzes delivery performance."""
        df = self.df.copy()
        df = df.dropna(subset=['order_delivered_customer_date', 'order_estimated_delivery_date'])
        
        df['delivery_delay'] = (df['order_delivered_customer_date'] - df['order_estimated_delivery_date']).dt.days
        df['is_late'] = df['delivery_delay'] > 0
        
        return df

    def payment_analysis(self):
        """Analyzes payment types."""
        return self.df.groupby('payment_type')['payment_value'].sum().sort_values(ascending=False)

    def product_category_analysis(self):
        """Analyzes top product categories."""
        return self.df.groupby('product_category')['payment_value'].sum().sort_values(ascending=False).head(10)

    def calculate_clv(self, prediction_months=12):
        """
        Calculates Customer Lifetime Value (CLV) using historical behavioral metrics.
        Uses simplified approach: CLV = Avg Order Value × Purchase Frequency × Customer Lifespan
        """
        delivered = self.df[self.df['order_status'] == 'delivered'].copy()
        
        # Calculate per-customer metrics
        customer_metrics = delivered.groupby('customer_unique_id').agg({
            'order_purchase_timestamp': ['min', 'max', 'count'],
            'payment_value': ['sum', 'mean']
        }).reset_index()
        
        customer_metrics.columns = ['customer_unique_id', 'first_purchase', 'last_purchase', 
                                   'frequency', 'total_value', 'avg_order_value']
        
        # Calculate customer lifespan in months
        customer_metrics['lifespan_days'] = (
            customer_metrics['last_purchase'] - customer_metrics['first_purchase']
        ).dt.days
        customer_metrics['lifespan_months'] = customer_metrics['lifespan_days'] / 30.0
        customer_metrics['lifespan_months'] = customer_metrics['lifespan_months'].replace(0, 1)  # Min 1 month
        
        # Purchase frequency (orders per month)
        customer_metrics['frequency_per_month'] = customer_metrics['frequency'] / customer_metrics['lifespan_months']
        
        # Predict future value (simple model: historical frequency × avg order value × prediction period)
        customer_metrics['predicted_clv'] = (
            customer_metrics['frequency_per_month'] * 
            customer_metrics['avg_order_value'] * 
            prediction_months
        )
        
        # Historical CLV (actual spending)
        customer_metrics['historical_clv'] = customer_metrics['total_value']
        
        return customer_metrics[['customer_unique_id', 'frequency', 'avg_order_value', 
                                'frequency_per_month', 'historical_clv', 'predicted_clv']]

    def segment_by_clv(self, clv_df, n_segments=4):
        """Segments customers by predicted CLV using quantile-based approach."""
        clv_copy = clv_df.copy()
        clv_copy['clv_segment'] = pd.qcut(
            clv_copy['predicted_clv'], 
            q=n_segments, 
            labels=[f'Tier_{i+1}' for i in range(n_segments)],
            duplicates='drop'
        )
        return clv_copy
