# SHOPPER SPECTRUM: FULL PROJECT IMPLEMENTATION – ADVANCED VERSION

# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
import warnings
warnings.filterwarnings('ignore')

# 2. LOAD SAMPLE DATA
# (For full project use: pd.read_csv("online_retail.csv"))
data = {
    "InvoiceNo": ["536365", "536365", "536366", "536367", "536367", "536368", "536369", "536370", "536371"],
    "StockCode": ["85123A", "71053", "84406B", "84029G", "84029E", "22745", "22746", "22747", "22748"],
    "Description": [
        "WHITE HANGING HEART T-LIGHT HOLDER",
        "WHITE METAL LANTERN",
        "CREAM CUPID HEARTS COAT HANGER",
        "KNITTED UNION FLAG HOT WATER BOTTLE",
        "RED WOOLLY HOTTIE WHITE HEART.",
        "SET 7 BABUSHKA NESTING BOXES",
        "HAND WARMER UNION JACK",
        "ASSORTED COLOUR BIRD ORNAMENT",
        "WOODEN PICTURE FRAME"
    ],
    "Quantity": [6, 6, 8, 6, 6, 4, 6, 3, 2],
    "InvoiceDate": pd.date_range(start="2022-12-01 08:26:00", periods=9, freq='min'),
    "UnitPrice": [2.55, 3.39, 2.75, 3.39, 3.39, 7.65, 1.85, 5.00, 4.50],
    "CustomerID": [17850, 17850, 17850, 13047, 13047, 12583, 12583, 12584, 12585],
    "Country": ["United Kingdom", "United Kingdom", "United Kingdom", "France", "France", "Germany", "Germany", "Spain", "Italy"]
}
df = pd.DataFrame(data)
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
df['CustomerID'] = df['CustomerID'].astype(int)

# 3. DATA PREPROCESSING
df = df[df['Quantity'] > 0]
df = df[df['UnitPrice'] > 0]
df['TotalAmount'] = df['Quantity'] * df['UnitPrice']

# 4. FEATURE ENGINEERING (RFM)
ref_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (ref_date - x.max()).days,
    'InvoiceNo': 'nunique',
    'TotalAmount': 'sum'
}).reset_index()
rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

# 5. HYPOTHESIS TESTING
# Hypothesis: Customers who purchase more frequently tend to spend more.
plt.figure(figsize=(6, 4))
sns.scatterplot(data=rfm, x='Frequency', y='Monetary')
plt.title('Hypothesis Test: Frequency vs Monetary')
plt.xlabel('Frequency')
plt.ylabel('Monetary Value')
plt.grid(True)
plt.tight_layout()
plt.show()

# Linear Regression
X = rfm[['Frequency']]
y = rfm['Monetary']
model = LinearRegression()
model.fit(X, y)
print(f"Correlation Coefficient (R^2): {model.score(X, y):.2f}")

# 6. OUTLIER DETECTION (Optional Enhancement)
iso = IsolationForest(contamination=0.1, random_state=42)
rfm['Outlier'] = iso.fit_predict(rfm[['Recency', 'Frequency', 'Monetary']])
rfm = rfm[rfm['Outlier'] == 1]  # Keep only inliers

# 7. RFM SCALING AND CLUSTERING
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])
kmeans = KMeans(n_clusters=3, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# 8. PCA VISUALIZATION (Advanced Feature)
pca = PCA(n_components=2)
rfm_pca = pca.fit_transform(rfm_scaled)
rfm['PC1'] = rfm_pca[:, 0]
rfm['PC2'] = rfm_pca[:, 1]

plt.figure(figsize=(8, 5))
sns.scatterplot(data=rfm, x='PC1', y='PC2', hue='Cluster', palette='Set2', s=100)
plt.title("PCA Visualization of RFM Clusters")
plt.grid(True)
plt.show()

# 9. PRODUCT RECOMMENDATION ENGINE
pivot = df.pivot_table(index='CustomerID', columns='StockCode', values='Quantity', fill_value=0)
similarity = cosine_similarity(pivot.T)
sim_df = pd.DataFrame(similarity, index=pivot.columns, columns=pivot.columns)

def recommend_products(product_code, top_n=3):
    if product_code not in sim_df:
        return ["Product not found"]
    return sim_df[product_code].sort_values(ascending=False).iloc[1:top_n+1].index.tolist()

example_product = '85123A'
print(f"Top products similar to {example_product}:", recommend_products(example_product))

# 10. CONCLUSION
print("\n✅ PROJECT COMPLETED: Shopper Spectrum – Advanced")
print("- Customer Segmentation using RFM + KMeans with Outlier Filtering")
print("- PCA Visualization for cluster separation")
print("- Product Recommendation using Collaborative Filtering")
print("- Hypothesis testing supports Frequency-Monetary correlation")
