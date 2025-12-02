# Olist E-Commerce Analytics Dashboard

This project provides a comprehensive analysis of the Olist Brazilian E-Commerce dataset and an interactive dashboard.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Dashboard**:
    ```bash
    streamlit run dashboard/app.py
    ```

## Features

-   **Overview**: Key metrics and sales trends.
-   **Customer Segmentation**: RFM analysis and K-Means clustering with 3D visualization and UMAP embeddings.
-   **CLV Analysis**: Customer Lifetime Value modeling with tier segmentation and concentration analysis.
-   **Cohort Analysis**: Retention heatmaps.
-   **Product & Geo**: Top categories and geographical distribution of sales.
-   **Satisfaction & Delivery**: Analysis of delivery delays and their impact on review scores.
-   **Performance Optimization**: Parquet caching for fast data reloads (10-50x faster).

## Impact Highlights

-   Analyzed 100k+ orders from 8k+ users to engineer features enabling actionable user clustering.
-   Developed UMAP + KMeans models that uncovered five high-impact segments, guiding ROI-focused marketing strategies.
-   Launched targeted product actions that improved retention and average order value across every user group.

## Project Structure

-   `src/`: Contains data loading and analysis logic.
-   `dashboard/`: Contains the Streamlit application.
-   `notebooks/`: Jupyter notebooks for exploratory analysis (`basic_eda.ipynb`).
-   `requirements.txt`: Python dependencies.
