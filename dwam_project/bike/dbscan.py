

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# -------------------------------
# Step 1: Load dataset
# -------------------------------
df = pd.read_excel("bike_2.xlsx")   # ensure your file is in the same directory
print("Dataset loaded successfully!\n")
print(df.head())

# -------------------------------
# Step 2: Select numeric columns only
# -------------------------------
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

if len(numeric_cols) == 0:
    # convert any convertible column to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

df_numeric = df[numeric_cols].copy()
df_numeric = df_numeric.dropna(axis=0, thresh=int(0.6 * len(numeric_cols)))  # keep rows with >=60% valid data
df_numeric.fillna(df_numeric.median(), inplace=True)

print(f"\nNumeric columns used for clustering: {numeric_cols}")
print(f"Data shape after cleaning: {df_numeric.shape}")

# -------------------------------
# Step 3: Standardize the data
# -------------------------------
scaler = StandardScaler()
X = scaler.fit_transform(df_numeric)

# -------------------------------
# Step 4: Find optimal eps using k-distance plot
# -------------------------------
k = 4  # usually min_samples - 1
neighbors = NearestNeighbors(n_neighbors=k)
neighbors_fit = neighbors.fit(X)
distances, indices = neighbors_fit.kneighbors(X)
distances = np.sort(distances[:, -1])  # distances to k-th nearest neighbor

eps_suggestion = np.percentile(distances, 90)

plt.figure(figsize=(8, 4))
plt.plot(distances)
plt.axhline(y=eps_suggestion, color='r', linestyle='--', label=f"Suggested eps={eps_suggestion:.3f}")
plt.xlabel("Points sorted by distance")
plt.ylabel(f"{k}-distance")
plt.title("k-distance Graph (use the knee point for eps)")
plt.legend()
plt.grid(True)
plt.show()

print(f"\nSuggested eps (90th percentile): {eps_suggestion:.4f}")

# -------------------------------
# Step 5: Tune eps for best silhouette score
# -------------------------------
min_samples = 4
eps_values = np.linspace(eps_suggestion * 0.5, eps_suggestion * 1.5, 10)

best_score = -1
best_eps = eps_suggestion
best_labels = None

for eps in eps_values:
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
    labels = db.labels_
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    
    if n_clusters >= 2:
        try:
            score = silhouette_score(X, labels)
            if score > best_score:
                best_score = score
                best_eps = eps
                best_labels = labels
        except:
            continue

# Fallback if silhouette not computed
if best_labels is None:
    db = DBSCAN(eps=eps_suggestion, min_samples=min_samples).fit(X)
    best_labels = db.labels_
    best_eps = eps_suggestion

print(f"\nBest eps found: {best_eps:.4f}")
print(f"Silhouette Score: {best_score:.4f}")

# -------------------------------
# Step 6: Final DBSCAN with best eps
# -------------------------------
final_db = DBSCAN(eps=best_eps, min_samples=min_samples).fit(X)
labels = final_db.labels_
df_numeric['Cluster'] = labels

# -------------------------------
# Step 7: Visualize clusters using PCA
# -------------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plt.figure(figsize=(7, 6))
unique_labels = np.unique(labels)
for label in unique_labels:
    mask = (labels == label)
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1], label=f'Cluster {label}', s=40, alpha=0.7)
plt.title(f"DBSCAN Clusters (eps={best_eps:.3f}, min_samples={min_samples})")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid(True)
plt.show()

# -------------------------------
# Step 8: Show cluster summary
# -------------------------------
cluster_counts = pd.Series(labels).value_counts().sort_index()
print("\nCluster Counts:")
print(cluster_counts)

# -------------------------------
# Step 9: Save labeled dataset
# -------------------------------
df_out = df.copy()
df_out['Cluster'] = np.nan
df_out.loc[df_numeric.index, 'Cluster'] = labels

output_file = "bike_2_dbscan_labeled.csv"
df_out.to_csv(output_file, index=False)
print(f"\n✅ Labeled data saved successfully as: {output_file}")