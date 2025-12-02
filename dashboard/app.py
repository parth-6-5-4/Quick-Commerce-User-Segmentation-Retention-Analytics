import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import DataLoader
from src.analysis import Analyzer

st.set_page_config(page_title="Olist E-Commerce Dashboard", layout="wide")

# --- Data Loading ---
@st.cache_data
def load_precomputed_results():
    """Load pre-computed analysis results for fast dashboard rendering."""
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results'))
    
    if not os.path.exists(results_dir):
        st.error(f"Results directory not found: {results_dir}")
        st.info("Please run: `python precompute_analysis.py` first to generate analysis results.")
        st.stop()
    
    try:
        summary = pd.read_parquet(os.path.join(results_dir, 'summary.parquet')).iloc[0]
        geo_data = pd.read_parquet(os.path.join(results_dir, 'geo_data.parquet'))
        rfm_clustered = pd.read_parquet(os.path.join(results_dir, 'rfm_clustered.parquet'))
        clv_segmented = pd.read_parquet(os.path.join(results_dir, 'clv_segmented.parquet'))
        retention_matrix = pd.read_parquet(os.path.join(results_dir, 'retention_matrix.parquet'))
        delivery_sample = pd.read_parquet(os.path.join(results_dir, 'delivery_sample.parquet'))
        top_categories = pd.read_parquet(os.path.join(results_dir, 'top_categories.parquet'))
        payment_stats = pd.read_parquet(os.path.join(results_dir, 'payment_stats.parquet'))
        
        return {
            'summary': summary,
            'geo_data': geo_data,
            'rfm_clustered': rfm_clustered,
            'clv_segmented': clv_segmented,
            'retention_matrix': retention_matrix,
            'delivery_sample': delivery_sample,
            'top_categories': top_categories,
            'payment_stats': payment_stats
        }
    except Exception as e:
        st.error(f"Error loading results: {e}")
        st.info("Please run: `python precompute_analysis.py` to generate analysis results.")
        st.stop()

try:
    with st.spinner('Loading pre-computed results...'):
        data = load_precomputed_results()
    st.success(f"Loaded results for {int(data['summary']['total_customers']):,} customers, {int(data['summary']['total_orders']):,} orders")
except Exception as e:
    st.error(f"Error loading data: {e}")
    import traceback
    st.code(traceback.format_exc())
    st.stop()

# --- Sidebar ---
st.sidebar.title("Filters")
st.sidebar.info(f"Data: {data['summary']['date_range_start'][:10]} to {data['summary']['date_range_end'][:10]}")

# --- Main Layout ---
st.title("🇧🇷 Olist E-Commerce Analytics Dashboard")

tabs = st.tabs(["Overview", "Customer Segmentation", "CLV Analysis", "Cohort Analysis", "Product & Geo", "Satisfaction & Delivery"])

# --- Tab 1: Overview ---
with tabs[0]:
    st.header("Key Performance Indicators")
    
    col1, col2, col3, col4 = st.columns(4)
    
    summary = data['summary']
    col1.metric("Total Revenue", f"R$ {summary['total_revenue']:,.2f}")
    col2.metric("Total Orders", f"{int(summary['total_orders']):,}")
    col3.metric("Total Customers", f"{int(summary['total_customers']):,}")
    avg_order_value = summary['total_revenue'] / summary['total_orders']
    col4.metric("Avg Order Value", f"R$ {avg_order_value:,.2f}")
    
    st.info("📊 Note: Pre-computed analytics for optimal performance. Run `python precompute_analysis.py` to refresh.")

# --- Tab 2: Customer Segmentation ---
with tabs[1]:
    st.header("RFM Segmentation")
    
    rfm_clustered = data['rfm_clustered']
    
    viz_tabs = st.tabs(["UMAP View", "RFM Cube"])
    
    with viz_tabs[0]:
        fig_umap = px.scatter(
            rfm_clustered,
            x='UMAP_1',
            y='UMAP_2',
            color='Cluster',
            hover_data=['Recency', 'Frequency', 'Monetary'],
            opacity=0.85,
            title="UMAP Projection of Customer Segments"
        )
        st.plotly_chart(fig_umap, use_container_width=True)
    
    with viz_tabs[1]:
        fig_3d = px.scatter_3d(
            rfm_clustered,
            x='Recency',
            y='Frequency',
            z='Monetary',
            color='Cluster',
            opacity=0.7,
            title="3D View of Customer Segments"
        )
        st.plotly_chart(fig_3d, use_container_width=True)
        
    st.subheader("Cluster Insights")
    cluster_stats = rfm_clustered.groupby('Cluster').agg({
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': 'mean',
        'customer_unique_id': 'count'
    }).reset_index()
    st.dataframe(cluster_stats.style.format("{:.2f}"))
    
    st.markdown("""
    **Interpretation:**
    - **Recency**: Days since last purchase (Lower is better)
    - **Frequency**: Number of orders (Higher is better)
    - **Monetary**: Total spend (Higher is better)
    - **UMAP Axes**: Non-linear blend of RFM features to separate segments clearly.
    """)

# --- Tab 3: CLV Analysis ---
with tabs[2]:
    st.header("Customer Lifetime Value (CLV) Analysis")
    
    clv_segmented = data['clv_segmented']
    
    col1, col2 = st.columns(2)
    
    with col1:
        # CLV distribution
        fig_clv_dist = px.histogram(
            clv_segmented,
            x='predicted_clv',
            nbins=50,
            title='Predicted CLV Distribution (12-month horizon)',
            labels={'predicted_clv': 'Predicted CLV (BRL)'}
        )
        fig_clv_dist.add_vline(
            x=clv_segmented['predicted_clv'].median(),
            line_dash="dash",
            annotation_text=f"Median: R$ {clv_segmented['predicted_clv'].median():.2f}"
        )
        st.plotly_chart(fig_clv_dist, use_container_width=True)
        
    with col2:
        # CLV by segment
        segment_stats = clv_segmented.groupby('clv_segment').agg({
            'predicted_clv': 'mean',
            'historical_clv': 'mean',
            'frequency': 'mean',
            'customer_unique_id': 'count'
        }).reset_index()
        segment_stats.columns = ['Segment', 'Avg Predicted CLV', 'Avg Historical CLV', 'Avg Orders', 'Customer Count']
        
        fig_seg = px.bar(
            segment_stats,
            x='Segment',
            y='Avg Predicted CLV',
            color='Avg Orders',
            title='Average CLV by Customer Tier',
            text='Customer Count'
        )
        fig_seg.update_traces(texttemplate='n=%{text}', textposition='outside')
        st.plotly_chart(fig_seg, use_container_width=True)
    
    st.subheader("CLV Segment Breakdown")
    st.dataframe(segment_stats.style.format({
        'Avg Predicted CLV': 'R$ {:.2f}',
        'Avg Historical CLV': 'R$ {:.2f}',
        'Avg Orders': '{:.1f}',
        'Customer Count': '{:,.0f}'
    }))
    
    st.markdown("""
    **Insights:**
    - **Tier_1**: Lowest value customers—consider re-engagement or low-cost retention tactics.
    - **Tier_4**: Highest value customers—VIP treatment, loyalty rewards, personalized offers.
    - **Predicted CLV** = Frequency per month × Avg order value × 12 months (simple model).
    """)

# --- Tab 4: Cohort Analysis ---
with tabs[3]:
    st.header("Customer Retention Cohorts")
    
    retention_matrix = data['retention_matrix']
    
    fig_cohort = px.imshow(
        retention_matrix,
        labels=dict(x="Months Since First Purchase", y="Cohort Month", color="Retention Rate"),
        x=retention_matrix.columns,
        y=retention_matrix.index.astype(str),
        color_continuous_scale="Blues",
        text_auto=".1%"
    )
    fig_cohort.update_layout(title="Monthly Retention Rates")
    st.plotly_chart(fig_cohort, use_container_width=True)

# --- Tab 5: Product & Geo ---
with tabs[4]:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Top Product Categories")
        top_cats = data['top_categories']
        fig_cat = px.bar(top_cats, orientation='h', title="Top 10 Categories by Revenue")
        st.plotly_chart(fig_cat, use_container_width=True)
        
    with col2:
        st.subheader("Geographic Distribution")
        st.info("Geographic visualization requires full dataset. See notebooks for detailed geo analysis.")

# --- Tab 6: Satisfaction & Delivery ---
with tabs[5]:
    st.header("Delivery Performance & Satisfaction")
    
    delivery_df = data['delivery_sample']
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Delivery Delay vs Review Score")
        sample_df = delivery_df.sample(min(3000, len(delivery_df)))
        fig_scatter = px.scatter(
            sample_df, x='delivery_delay', y='review_score',
            trendline="ols",
            title="Impact of Delivery Delay on Review Score"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
        
    with col2:
        st.subheader("Late Delivery Percentage")
        late_counts = delivery_df['is_late'].value_counts()
        fig_pie = px.pie(
            values=late_counts.values, 
            names=['On Time', 'Late'] if False in late_counts.index else ['Late', 'On Time'],
            title="Proportion of Late Deliveries"
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        
    st.subheader("Payment Methods")
    payment_stats = data['payment_stats']
    fig_pay = px.bar(payment_stats, title="Total Revenue by Payment Type")
    st.plotly_chart(fig_pay, use_container_width=True)

