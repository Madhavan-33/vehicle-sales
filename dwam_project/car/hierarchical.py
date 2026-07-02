import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_excel("D:\dwam_project\car\car-2.xlsx")

# Select relevant numeric-like columns + brand
numeric_cols = ['Units_Sold', 'Horsepower', 'Top_Speed', 'Price']
brand_col = 'Brand'

# Function to extract numeric values from mixed text
def extract_numeric(val):
    if isinstance(val, str):
        val = val.replace('km/h', '').replace('L', '').replace('₹', '')
        parts = val.replace(',', '').split('-')
        nums = [float(p.strip()) for p in parts if p.strip().replace('.', '', 1).isdigit()]
        return np.mean(nums) if nums else np.nan
    return val

# Apply numeric extraction
for col in numeric_cols:
    data[col] = data[col].apply(extract_numeric)

# Drop rows with missing numeric data
df = data[[brand_col] + numeric_cols].dropna()

# Standardize numeric data
scaler = StandardScaler()
scaled = scaler.fit_transform(df[numeric_cols])

# --- Hierarchical clustering ---
linked = linkage(scaled, method='ward')

plt.figure(figsize=(10, 5))
dendrogram(linked, orientation='top', distance_sort='descending', show_leaf_counts=False)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Euclidean Distance")
plt.show()

# --- Agglomerative clustering ---
cluster_model = AgglomerativeClustering(n_clusters=4, metric='euclidean', linkage='ward')
labels = cluster_model.fit_predict(scaled)
df['Cluster'] = labels

# --- PCA for visualization ---
pca = PCA(n_components=2)
reduced = pca.fit_transform(scaled)
df['PCA1'], df['PCA2'] = reduced[:, 0], reduced[:, 1]

# --- Plot with one brand label per cluster ---
plt.figure(figsize=(10, 7))
scatter = plt.scatter(df['PCA1'], df['PCA2'], c=df['Cluster'], cmap='viridis', s=60)
plt.title("Hierarchical Clustering (Labeled by Representative Brand)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

# Add one representative brand per cluster
for cluster_id in sorted(df['Cluster'].unique()):
    subset = df[df['Cluster'] == cluster_id]
    rep = subset.sample(1, random_state=42).iloc[0]  # pick a random representative brand
    plt.text(rep['PCA1'] + 0.05, rep['PCA2'] + 0.05, 
             f"Cluster {cluster_id}: {rep['Brand']}", fontsize=9, fontweight='bold')

plt.colorbar(scatter, label='Cluster')
plt.show()

# Print cluster summary
print("Cluster distribution:")
print(df['Cluster'].value_counts())

# Save results
df.to_excel("clustered_car_data_labeled.xlsx", index=False)
print("\nClustered data saved as 'clustered_car_data_labeled.xlsx'")