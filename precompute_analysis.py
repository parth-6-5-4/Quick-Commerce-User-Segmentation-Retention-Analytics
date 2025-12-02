"""
Pre-compute and cache all analysis results to avoid memory issues during dashboard runtime.
Run this script once to generate cached results, then the dashboard loads pre-computed data.
"""
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

# Setup paths
PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT))

from src.data_loader import DataLoader
from src.analysis import Analyzer

def main():
    print("=" * 60)
    print("OLIST E-COMMERCE: PRE-COMPUTING ANALYSIS RESULTS")
    print("=" * 60)
    
    # Create results directory
    results_dir = PROJECT_ROOT / 'results'
    results_dir.mkdir(exist_ok=True)
    print(f"\n✓ Results directory: {results_dir}")
    
    # Load data with caching
    print("\n[1/7] Loading data...")
    loader = DataLoader(str(PROJECT_ROOT), use_cache=True)
    dfs = loader.load_data()
    
    # Work with minimal dataset - just what's needed
    print("\n[2/7] Processing orders (lightweight)...")
    orders = dfs['orders'][['customer_id', 'order_id', 'order_purchase_timestamp', 'order_status']].copy()
    orders['order_purchase_timestamp'] = pd.to_datetime(orders['order_purchase_timestamp'])
    
    # Join only necessary columns
    payments = dfs['payments'].groupby('order_id')['payment_value'].sum().reset_index()
    orders = orders.merge(payments, on='order_id', how='left')
    
    # Join customers for unique ID
    customers = dfs['customers'][['customer_id', 'customer_unique_id']].copy()
    orders = orders.merge(customers, on='customer_id', how='left')
    
    print(f"   ✓ Loaded {len(orders):,} orders, {orders['customer_unique_id'].nunique():,} customers")
    
    # Save geo data (small)
    print("\n[3/7] Processing geo data...")
    geo = dfs['geolocation'].groupby('geolocation_zip_code_prefix').agg({
        'geolocation_lat': 'mean',
        'geolocation_lng': 'mean',
        'geolocation_city': 'first',
        'geolocation_state': 'first'
    }).reset_index()
    geo.to_parquet(results_dir / 'geo_data.parquet', index=False)
    print(f"   ✓ Saved geo_data.parquet")
    
    # Calculate RFM without analyzer (lighter)
    print("\n[4/7] Computing RFM metrics (memory-efficient)...")
    delivered = orders[orders['order_status'] == 'delivered'].copy()
    max_date = delivered['order_purchase_timestamp'].max() + pd.Timedelta(days=1)
    
    rfm = delivered.groupby('customer_unique_id').agg({
        'order_purchase_timestamp': lambda x: (max_date - x.max()).days,
        'order_id': 'nunique',
        'payment_value': 'sum'
    }).reset_index()
    rfm.columns = ['customer_unique_id', 'Recency', 'Frequency', 'Monetary']
    rfm.to_parquet(results_dir / 'rfm.parquet', index=False)
    print(f"   ✓ RFM for {len(rfm):,} customers")
    
    # Simple clustering without UMAP to avoid memory issues
    print("\n[5/7] Running lightweight segmentation (no UMAP)...")
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    
    X = rfm[['Recency', 'Frequency', 'Monetary']].copy()
    X['Monetary'] = np.log1p(X['Monetary'])
    X['Frequency'] = np.log1p(X['Frequency'])
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # KMeans clustering
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    rfm['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # PCA instead of UMAP (much lighter)
    pca = PCA(n_components=2, random_state=42)
    embedding = pca.fit_transform(X_scaled)
    rfm['UMAP_1'] = embedding[:, 0]
    rfm['UMAP_2'] = embedding[:, 1]
    
    rfm.to_parquet(results_dir / 'rfm_clustered.parquet', index=False)
    print(f"   ✓ 5 customer segments with PCA embeddings (lightweight)")
    
    # Calculate CLV
    print("\n[6/7] Computing Customer Lifetime Value...")
    customer_metrics = delivered.groupby('customer_unique_id').agg({
        'order_purchase_timestamp': ['min', 'max', 'count'],
        'payment_value': ['sum', 'mean']
    }).reset_index()
    customer_metrics.columns = ['customer_unique_id', 'first_purchase', 'last_purchase', 
                               'frequency', 'total_value', 'avg_order_value']
    
    customer_metrics['lifespan_days'] = (
        customer_metrics['last_purchase'] - customer_metrics['first_purchase']
    ).dt.days
    customer_metrics['lifespan_months'] = customer_metrics['lifespan_days'] / 30.0
    customer_metrics['lifespan_months'] = customer_metrics['lifespan_months'].replace(0, 1)
    customer_metrics['frequency_per_month'] = customer_metrics['frequency'] / customer_metrics['lifespan_months']
    customer_metrics['predicted_clv'] = (
        customer_metrics['frequency_per_month'] * 
        customer_metrics['avg_order_value'] * 
        12
    )
    customer_metrics['historical_clv'] = customer_metrics['total_value']
    customer_metrics['clv_segment'] = pd.qcut(
        customer_metrics['predicted_clv'], 
        q=4, 
        labels=['Tier_1', 'Tier_2', 'Tier_3', 'Tier_4'],
        duplicates='drop'
    )
    
    clv_cols = ['customer_unique_id', 'frequency', 'avg_order_value', 
                'frequency_per_month', 'historical_clv', 'predicted_clv', 'clv_segment']
    customer_metrics[clv_cols].to_parquet(results_dir / 'clv_segmented.parquet', index=False)
    print(f"   ✓ CLV tiers for {len(customer_metrics):,} customers")
    
    # Simple retention matrix
    print("\n[7/7] Computing cohort retention...")
    df = orders[['customer_unique_id', 'order_id', 'order_purchase_timestamp']].drop_duplicates()
    df['order_month'] = df['order_purchase_timestamp'].dt.to_period('M')
    df['cohort'] = df.groupby('customer_unique_id')['order_purchase_timestamp'].transform('min').dt.to_period('M')
    
    cohort_data = df.groupby(['cohort', 'order_month']).agg(
        n_customers=('customer_unique_id', 'nunique')
    ).reset_index()
    cohort_data['period_number'] = (
        (cohort_data.order_month.dt.year - cohort_data.cohort.dt.year) * 12 +
        (cohort_data.order_month.dt.month - cohort_data.cohort.dt.month)
    )
    
    cohort_pivot = cohort_data.pivot_table(index='cohort', columns='period_number', values='n_customers')
    cohort_size = cohort_pivot.iloc[:, 0]
    retention_matrix = cohort_pivot.divide(cohort_size, axis=0)
    retention_matrix.to_parquet(results_dir / 'retention_matrix.parquet')
    print(f"   ✓ Retention matrix: {retention_matrix.shape}")
    
    # Minimal delivery sample
    print("\n[Extra] Creating delivery sample...")
    delivery_cols = ['order_id', 'order_delivered_customer_date', 'order_estimated_delivery_date']
    delivery_orders = dfs['orders'][delivery_cols].dropna()
    delivery_orders['order_delivered_customer_date'] = pd.to_datetime(delivery_orders['order_delivered_customer_date'])
    delivery_orders['order_estimated_delivery_date'] = pd.to_datetime(delivery_orders['order_estimated_delivery_date'])
    delivery_orders['delivery_delay'] = (
        delivery_orders['order_delivered_customer_date'] - delivery_orders['order_estimated_delivery_date']
    ).dt.days
    delivery_orders['is_late'] = delivery_orders['delivery_delay'] > 0
    
    # Add review scores
    reviews = dfs['reviews'][['order_id', 'review_score']].groupby('order_id')['review_score'].mean().reset_index()
    delivery_orders = delivery_orders.merge(reviews, on='order_id', how='left')
    
    # Sample 20k orders
    delivery_sample = delivery_orders.sample(min(20000, len(delivery_orders)), random_state=42)
    delivery_sample.to_parquet(results_dir / 'delivery_sample.parquet', index=False)
    print(f"   ✓ Delivery sample: {len(delivery_sample):,} orders")
    
    # Product categories (lightweight)
    print("\n[Extra] Product & payment metrics...")
    items = dfs['order_items'][['order_id', 'product_id', 'price']].copy()
    products = dfs['products'][['product_id', 'product_category_name']].copy()
    translation = dfs['category_translation'].copy()
    
    item_cats = items.merge(products, on='product_id', how='left')
    item_cats = item_cats.merge(translation, on='product_category_name', how='left')
    item_cats['category'] = item_cats['product_category_name_english'].fillna(item_cats['product_category_name'])
    
    top_cats = item_cats.groupby('category')['price'].sum().sort_values(ascending=False).head(10)
    top_cats.to_frame('revenue').to_parquet(results_dir / 'top_categories.parquet')
    
    payment_stats = dfs['payments'].groupby('payment_type')['payment_value'].sum().sort_values(ascending=False)
    payment_stats.to_frame('total_value').to_parquet(results_dir / 'payment_stats.parquet')
    print(f"   ✓ Product & payment metrics")
    
    # Save summary
    print("\n[SUMMARY] Generating metadata...")
    summary = {
        'total_rows': len(orders),
        'total_customers': orders['customer_unique_id'].nunique(),
        'total_orders': orders['order_id'].nunique(),
        'total_revenue': orders['payment_value'].sum(),
        'date_range_start': str(orders['order_purchase_timestamp'].min()),
        'date_range_end': str(orders['order_purchase_timestamp'].max())
    }
    pd.DataFrame([summary]).to_parquet(results_dir / 'summary.parquet', index=False)
    
    print("\n" + "=" * 60)
    print("✓ ALL ANALYSIS COMPLETE!")
    print(f"✓ Results saved to: {results_dir}")
    print("✓ Run 'streamlit run dashboard/app.py' to view dashboard")
    print("=" * 60)

if __name__ == "__main__":
    main()
