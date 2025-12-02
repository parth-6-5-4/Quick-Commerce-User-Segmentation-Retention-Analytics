import pandas as pd
import os

class DataLoader:
    def __init__(self, data_path, use_cache=True):
        self.data_path = data_path
        self.use_cache = use_cache
        self.cache_dir = os.path.join(data_path, 'cache')
        
        # Create cache directory if it doesn't exist
        if self.use_cache and not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)

    def load_data(self, force_refresh=False):
        """Loads all datasets and returns a dictionary of dataframes with parquet caching."""
        files = {
            'customers': 'olist_customers_dataset.csv',
            'geolocation': 'olist_geolocation_dataset.csv',
            'order_items': 'olist_order_items_dataset.csv',
            'payments': 'olist_order_payments_dataset.csv',
            'reviews': 'olist_order_reviews_dataset.csv',
            'orders': 'olist_orders_dataset.csv',
            'products': 'olist_products_dataset.csv',
            'sellers': 'olist_sellers_dataset.csv',
            'category_translation': 'product_category_name_translation.csv'
        }
        
        dfs = {}
        for key, file in files.items():
            parquet_path = os.path.join(self.cache_dir, f'{key}.parquet')
            csv_path = os.path.join(self.data_path, 'dataset', file)
            
            # Try loading from cache first
            if self.use_cache and not force_refresh and os.path.exists(parquet_path):
                try:
                    dfs[key] = pd.read_parquet(parquet_path)
                    print(f"Loaded {key} from cache")
                    continue
                except Exception as e:
                    print(f"Cache read failed for {key}: {e}. Loading from CSV...")
            
            # Load from CSV and cache
            if os.path.exists(csv_path):
                dfs[key] = pd.read_csv(csv_path)
                
                # Save to cache
                if self.use_cache:
                    try:
                        dfs[key].to_parquet(parquet_path, index=False)
                        print(f"Cached {key} to parquet")
                    except Exception as e:
                        print(f"Cache write failed for {key}: {e}")
            else:
                print(f"Warning: {file} not found at {csv_path}")
        
        return dfs

    def preprocess_orders(self, dfs, force_refresh=False):
        """Merges datasets to create a master dataframe with caching."""
        master_cache_path = os.path.join(self.cache_dir, 'master_df.parquet')
        
        # Try loading from cache
        if self.use_cache and not force_refresh and os.path.exists(master_cache_path):
            try:
                master_df = pd.read_parquet(master_cache_path)
                # Convert date columns back to datetime
                date_cols = ['order_purchase_timestamp', 'order_approved_at', 
                           'order_delivered_carrier_date', 'order_delivered_customer_date', 
                           'order_estimated_delivery_date']
                for col in date_cols:
                    if col in master_df.columns:
                        master_df[col] = pd.to_datetime(master_df[col])
                print("Loaded master_df from cache")
                return master_df
            except Exception as e:
                print(f"Master cache read failed: {e}. Rebuilding...")
        
        # Build master dataframe
        orders = dfs['orders'].copy()
        items = dfs['order_items'].copy()
        products = dfs['products'].copy()
        customers = dfs['customers'].copy()
        payments = dfs['payments'].copy()
        reviews = dfs['reviews'].copy()
        translation = dfs['category_translation'].copy()
        
        # Convert dates
        date_cols = ['order_purchase_timestamp', 'order_approved_at', 
                     'order_delivered_carrier_date', 'order_delivered_customer_date', 
                     'order_estimated_delivery_date']
        for col in date_cols:
            orders[col] = pd.to_datetime(orders[col])
            
        # Merge Orders with Items
        master_df = orders.merge(items, on='order_id', how='left')
        
        # Merge with Products
        master_df = master_df.merge(products, on='product_id', how='left')
        
        # Merge with Category Translation
        master_df = master_df.merge(translation, on='product_category_name', how='left')
        # Use English name if available, else original
        master_df['product_category'] = master_df['product_category_name_english'].fillna(master_df['product_category_name'])
        
        # Merge with Customers
        master_df = master_df.merge(customers, on='customer_id', how='left')
        
        # Merge with Payments (Note: One order can have multiple payments, aggregating first)
        # For simplicity in the master view, we might want total payment value per order
        payment_agg = payments.groupby('order_id').agg({
            'payment_value': 'sum',
            'payment_type': lambda x: ', '.join(x.unique()),
            'payment_installments': 'max' # taking max installments
        }).reset_index()
        master_df = master_df.merge(payment_agg, on='order_id', how='left')
        
        # Merge with Reviews (Note: One order can have multiple reviews, taking the latest or average)
        # We'll take the first review score for simplicity or average if multiple
        review_agg = reviews.groupby('order_id').agg({
            'review_score': 'mean',
            'review_comment_message': lambda x: ' | '.join(str(v) for v in x if pd.notnull(v))
        }).reset_index()
        master_df = master_df.merge(review_agg, on='order_id', how='left')
        
        # Cache the master dataframe
        if self.use_cache:
            try:
                master_df.to_parquet(master_cache_path, index=False)
                print("Cached master_df to parquet")
            except Exception as e:
                print(f"Master cache write failed: {e}")
        
        return master_df

    def get_geolocation_data(self, dfs):
        """Returns processed geolocation data."""
        geo = dfs['geolocation'].copy()
        # Aggregate to avoid too many points, e.g., by zip code prefix
        geo_agg = geo.groupby('geolocation_zip_code_prefix').agg({
            'geolocation_lat': 'mean',
            'geolocation_lng': 'mean',
            'geolocation_city': 'first',
            'geolocation_state': 'first'
        }).reset_index()
        return geo_agg
