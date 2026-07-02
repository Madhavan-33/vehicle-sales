import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt
import seaborn as sns

# --- Step 1: Load dataset ---
# ✅ FIXED PATH ISSUE (use raw string)
data = pd.read_excel(r"D:\dwam_project\truck\truck_sales.xlsx")

# --- Step 2: Identify numeric and brand columns ---
potential_numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = potential_numeric_cols if potential_numeric_cols else ['Price', 'Units_Sold']

brand_col_candidates = [col for col in data.columns if any(x in col.lower() for x in ['brand', 'name', 'model'])]
brand_col = brand_col_candidates[0] if brand_col_candidates else data.columns[0]

print(f"✅ Using numeric columns: {numeric_cols}")
print(f"🚚 Using brand column: {brand_col}")

# --- Step 3: Clean numeric-like text columns ---
def extract_numeric(val):
    if isinstance(val, str):
        val = val.replace('km', '').replace('L', '').replace('₹', '').replace(',', '').replace('-', ' ')
        nums = [float(p) for p in val.split() if p.replace('.', '', 1).isdigit()]
        return np.mean(nums) if nums else np.nan
    return val

for col in numeric_cols:
    data[col] = data[col].apply(extract_numeric)

# --- Step 4: Drop missing numeric data ---
df = data[[brand_col] + numeric_cols].dropna()

# --- Step 5: Standardize numeric data ---
scaler = StandardScaler()
scaled = scaler.fit_transform(df[numeric_cols])

# --- Step 6: Dendrogram ---
linked = linkage(scaled, method='ward')
plt.figure(figsize=(10, 5))
dendrogram(linked, orientation='top', distance_sort='descending', show_leaf_counts=False)
plt.title("Hierarchical Clustering Dendrogram (Truck Sales 2025)")
plt.xlabel("Data Points")
plt.ylabel("Euclidean Distance")
plt.show()

# --- Step 7: Automatically determine optimal cluster count ---
silhouette_scores = {}
for n in range(2, 9):
    model = AgglomerativeClustering(n_clusters=n, linkage='ward')
    labels = model.fit_predict(scaled)
    score = silhouette_score(scaled, labels)
    silhouette_scores[n] = score

best_k = max(silhouette_scores, key=silhouette_scores.get)
print(f"🏆 Optimal number of clusters: {best_k} (Silhouette Method)")

# --- Step 8: Final model ---
cluster_model = AgglomerativeClustering(n_clusters=best_k, linkage='ward')
labels = cluster_model.fit_predict(scaled)
df['Cluster'] = labels

# --- Step 9: PCA for 2D visualization ---
pca = PCA(n_components=2)
reduced = pca.fit_transform(scaled)
df['PCA1'], df['PCA2'] = reduced[:, 0], reduced[:, 1]

# --- Step 10: Plot clusters with distinct colors ---
plt.figure(figsize=(10, 7))
palette = sns.color_palette("Set2", best_k)
sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', data=df, palette=palette, s=70, alpha=0.85)
plt.title("Hierarchical Clustering on Truck Sales Data (Auto-Optimized Clusters)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

# --- Step 11: Label one representative brand per cluster ---
for cluster_id in sorted(df['Cluster'].unique()):
    subset = df[df['Cluster'] == cluster_id]
    rep = subset.sample(1, random_state=42).iloc[0]
    plt.text(rep['PCA1'] + 0.05, rep['PCA2'] + 0.05,
             f"Cluster {cluster_id}: {rep[brand_col]}",
             fontsize=9, fontweight='bold', color=palette[cluster_id])

plt.legend(title="Cluster")
plt.show()

# --- Step 12: Save results ---
df.to_excel("optimized_truck_clusters.xlsx", index=False)
print("\n📊 Clustered truck data saved as 'optimized_truck_clusters.xlsx'")

# --- Step 13: Print cluster summary ---
print("\nCluster distribution:")
print(df['Cluster'].value_counts())

print("\nSilhouette Scores for each k:")
for k, v in silhouette_scores.items():
    print(f"{k} clusters → Score = {v:.4f}")
