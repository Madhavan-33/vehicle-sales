import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------------------------
# 1️⃣ LOAD TRUCK DATA
# ---------------------------
df = pd.read_excel(r"D:\dwam_project\truck\truck_sales.xlsx")  # ✅ update your file path

print("✅ Data loaded successfully!")

# ---------------------------
# 2️⃣ CLEAN PRICE COLUMN
# ---------------------------
def convert_price(value):
    if pd.isna(value):
        return np.nan
    s = str(value).replace(',', '').strip()
    nums = re.findall(r'[\d.]+', s)
    if not nums:
        return np.nan
    if '-' in s and len(nums) >= 2:
        val = (float(nums[0]) + float(nums[1])) / 2
    else:
        val = float(nums[0])
    if 'Cr' in s or 'cr' in s:
        val *= 1e7
    elif 'L' in s or 'l' in s:
        val *= 1e5
    return val

df['Cleaned_Price'] = df['Price (INR)'].apply(convert_price)

# Clean Load_Capacity
def extract_load(value):
    if pd.isna(value):
        return np.nan
    s = str(value).replace('tons', '').replace('Ton', '').replace('T', '').strip()
    nums = re.findall(r'[\d.]+', s)
    return float(nums[0]) if nums else np.nan

df['Cleaned_Load'] = df['Load_Capacity'].apply(extract_load)

# Drop missing
df = df.dropna(subset=['Cleaned_Price', 'Cleaned_Load']).reset_index(drop=True)

# ---------------------------
# 3️⃣ SCALE FEATURES
# ---------------------------
X = df[['Cleaned_Load', 'Cleaned_Price']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# 4️⃣ K-MEANS CLUSTERING
# ---------------------------
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=20, max_iter=500)
df['Cluster'] = kmeans.fit_predict(X_scaled)
centers = scaler.inverse_transform(kmeans.cluster_centers_)

print(f"\n🚀 Converged after {kmeans.n_iter_} iterations")
print("\n📌 Cluster Centers (Load, Price):")
for i, c in enumerate(centers):
    print(f"Cluster {i}: Load={c[0]:.2f}T | Price=₹{c[1]/1e5:.2f}L")

# Assign segment names by average price
mean_price = df.groupby('Cluster')['Cleaned_Price'].mean().sort_values()
order = mean_price.index.tolist()
cluster_names = {order[0]: 'Budget', order[1]: 'Mid-Range', order[2]: 'Heavy Duty'}
df['Segment'] = df['Cluster'].map(cluster_names)

# ---------------------------
# 5️⃣ BEST TRUCK PER BRAND
# ---------------------------
best_trucks = []
for brand, group in df.groupby('Brand'):
    points = X_scaled[group.index]
    centers_local = kmeans.cluster_centers_[group['Cluster'].values]
    distances = np.linalg.norm(points - centers_local, axis=1)
    group = group.assign(Distance=distances)
    best_row = group.loc[group['Distance'].idxmin()]
    best_trucks.append(best_row)

best_df = pd.DataFrame(best_trucks)

# ---------------------------
# 6️⃣ SCATTER PLOT
# ---------------------------
plt.figure(figsize=(10, 6))
colors = {'Budget': 'skyblue', 'Mid-Range': 'orange', 'Heavy Duty': 'green'}

for seg, color in colors.items():
    sub = df[df['Segment'] == seg]
    plt.scatter(sub['Cleaned_Load'], sub['Cleaned_Price']/1e5,
                label=seg, color=color, alpha=0.6)

# ✅ Best trucks per brand
plt.scatter(best_df['Cleaned_Load'], best_df['Cleaned_Price']/1e5,
            color='red', s=150, marker='*', edgecolor='black', label='Best Truck')

# ✅ Cluster centroids
centroid_points = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centroid_points[:, 0], centroid_points[:, 1]/1e5,
            marker='X', s=400, edgecolor='black', linewidth=2,
            facecolors='yellow', label='Cluster Centroid')

plt.title("🚚 Truck Segmentation by Load Capacity vs Price", fontname='Segoe UI Emoji')
plt.xlabel("Load Capacity (Tons)")
plt.ylabel("Price (₹ Lakhs)")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# ---------------------------
# 7️⃣ BAR CHART — Segment Count
# ---------------------------
plt.figure(figsize=(8, 5))
seg_counts = best_df['Segment'].value_counts().reindex(['Budget', 'Mid-Range', 'Heavy Duty'])
bars = plt.bar(seg_counts.index, seg_counts.values,
               color=['skyblue', 'orange', 'lightgreen'])

plt.title("🏁 Best Truck Count by Segment", fontname='Segoe UI Emoji')
plt.xlabel("Segment Type")
plt.ylabel("Number of Brands")
for bar in bars:
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
             int(bar.get_height()), ha='center', va='bottom', fontsize=11)
plt.tight_layout()
plt.show()

# ---------------------------
# 8️⃣ BAR CHART — Best Trucks (Brand + Model)
# ---------------------------
plt.figure(figsize=(10, 6))
segments = ['Budget', 'Mid-Range', 'Heavy Duty']
colors = ['skyblue', 'orange', 'lightgreen']
seg_counts = best_df['Segment'].value_counts().reindex(segments)

bars = plt.bar(seg_counts.index, seg_counts.values, color=colors, edgecolor='black')

for bar, seg in zip(bars, segments):
    sub = best_df[best_df['Segment'] == seg]
    labels = [f"{row['Brand']} - {row['Model']} ({row['Cleaned_Price']/1e5:.2f} L)"
              for _, row in sub.iterrows()]
    label_text = "\n".join(labels)
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             label_text, ha='center', va='bottom', fontsize=9)

plt.title("🏁 Best Trucks by Segment with Brand & Model", fontname='Segoe UI Emoji')
plt.xlabel("Segment")
plt.ylabel("Number of Brands")
plt.tight_layout()
plt.show()
