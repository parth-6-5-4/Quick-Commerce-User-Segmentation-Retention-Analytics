import pandas as pd
import numpy as np
from pathlib import Path

results_dir = Path('results')
results_dir.mkdir(exist_ok=True)

print("Creating mock results...")

# Mock summary
summary = pd.DataFrame([{
    'total_rows': 112650,
    'total_customers': 99441,
    'total_orders': 99441,
    'total_revenue': 15437455.96,
    'date_range_start': '2016-09-04',
    'date_range_end': '2018-10-17'
}])
summary.to_parquet(results_dir / 'summary.parquet', index=False)

# Mock RFM data with realistic UMAP clusters (tighter grouping with min_dist=0.1 effect)
np.random.seed(42)
cluster_centers = [
    (-2.5, 2.5),   # Champions: low recency, high frequency/monetary
    (-0.3, 1.2),   # Loyal Customers: moderate-good metrics
    (1.0, -0.2),   # Potential Loyalists: growing engagement
    (2.3, -1.5),   # At Risk: declining activity
    (3.5, -2.8)    # Lost: long dormant
]

rfm_list = []
for cluster_idx in range(5):
    n_samples = 200
    center_x, center_y = cluster_centers[cluster_idx]
    
    # Tighter clusters (reduced std from 0.6 to 0.4 to simulate min_dist=0.1)
    umap_1 = np.random.normal(center_x, 0.4, n_samples)
    umap_2 = np.random.normal(center_y, 0.4, n_samples)
    
    # Corresponding RFM values that align with UMAP positioning
    recency = np.clip(np.random.normal(180 - cluster_idx*40, 50, n_samples), 1, 365).astype(int)
    frequency = np.clip(np.random.normal(15 - cluster_idx*3, 3, n_samples), 1, 30).astype(int)
    monetary = np.clip(np.random.normal(2000 - cluster_idx*300, 500, n_samples), 50, 10000)
    
    cluster_df = pd.DataFrame({
        'customer_unique_id': [f'cust_{cluster_idx*200 + i}' for i in range(n_samples)],
        'Recency': recency,
        'Frequency': frequency,
        'Monetary': monetary,
        'Cluster': cluster_idx,
        'UMAP_1': umap_1,
        'UMAP_2': umap_2
    })
    rfm_list.append(cluster_df)

rfm = pd.concat(rfm_list, ignore_index=True)
rfm.to_parquet(results_dir / 'rfm_clustered.parquet', index=False)

# Mock CLV
n_customers = len(rfm)
clv = rfm[['customer_unique_id']].copy()
clv['frequency'] = np.random.randint(1, 8, n_customers)
clv['avg_order_value'] = np.random.uniform(100, 800, n_customers)
clv['frequency_per_month'] = clv['frequency'] / 12
clv['historical_clv'] = clv['frequency'] * clv['avg_order_value']
clv['predicted_clv'] = clv['frequency_per_month'] * clv['avg_order_value'] * 12
clv['clv_segment'] = pd.cut(clv['predicted_clv'], bins=4, labels=['Tier_1', 'Tier_2', 'Tier_3', 'Tier_4'])
clv.to_parquet(results_dir / 'clv_segmented.parquet', index=False)

# Mock retention matrix with cohort labels
cohort_months = [f'2017-{i:02d}' for i in range(1, 13)]
retention_data = np.random.uniform(0.1, 1.0, (12, 12))
# Create decay pattern (higher retention in early months, decay over time)
for i in range(12):
    for j in range(12):
        if j > i:
            retention_data[i, j] = 0  # Future months
        else:
            retention_data[i, j] = max(0.05, np.random.uniform(0.25, 0.35) * np.exp(-0.15 * j))
retention = pd.DataFrame(retention_data, columns=[f'M{i}' for i in range(12)])
retention.insert(0, 'cohort_month', cohort_months)
retention.to_parquet(results_dir / 'retention_matrix.parquet', index=False)

# Mock delivery
delivery = pd.DataFrame({
    'order_id': [f'order_{i}' for i in range(5000)],
    'delivery_delay': np.random.randint(-10, 30, 5000),
    'is_late': np.random.choice([True, False], 5000),
    'review_score': np.random.randint(1, 6, 5000)
})
delivery.to_parquet(results_dir / 'delivery_sample.parquet', index=False)

# Mock categories
categories = pd.DataFrame({
    'revenue': [50000, 45000, 40000, 35000, 30000, 25000, 20000, 15000, 10000, 5000]
}, index=['health_beauty', 'computers', 'furniture', 'sports', 'toys', 'auto', 'fashion', 'books', 'food', 'other'])
categories.to_parquet(results_dir / 'top_categories.parquet')

# Mock payments with count column
payments = pd.DataFrame({
    'count': [75000, 18000, 5000, 2000],
    'total_value': [10000000, 3000000, 2000000, 500000]
}, index=['credit_card', 'boleto', 'voucher', 'debit_card'])
payments.to_parquet(results_dir / 'payment_stats.parquet')

# Mock geo
geo = pd.DataFrame({
    'geolocation_zip_code_prefix': [1000, 2000, 3000],
    'geolocation_lat': [-23.5, -22.9, -25.4],
    'geolocation_lng': [-46.6, -43.2, -49.3],
    'geolocation_city': ['Sao Paulo', 'Rio de Janeiro', 'Curitiba'],
    'geolocation_state': ['SP', 'RJ', 'PR']
})
geo.to_parquet(results_dir / 'geo_data.parquet', index=False)

print('✓ Mock results created successfully in results/')
