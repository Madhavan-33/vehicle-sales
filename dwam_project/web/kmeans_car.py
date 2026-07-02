import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ============================================================
# Helper: Clean price values
# ============================================================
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


# ============================================================
# MAIN FUNCTION FOR STREAMLIT
# ============================================================
def show_kmeans_car(file_path):

    # ---------------------------
    # 1️⃣ Load Dataset
    # ---------------------------
    df = pd.read_excel(file_path)

    # ---------------------------
    # 2️⃣ Clean Price & Horsepower
    # ---------------------------
    df['Cleaned_Price'] = df['Price'].apply(convert_price)
    df['Horsepower'] = pd.to_numeric(df['Horsepower'], errors='coerce')
    df = df.dropna(subset=['Horsepower', 'Cleaned_Price']).reset_index(drop=True)

    # ---------------------------
    # 3️⃣ Scaling
    # ---------------------------
    X = df[['Horsepower', 'Cleaned_Price']]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ---------------------------
    # 4️⃣ K-Means Clustering
    # ---------------------------
    kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42,
                    n_init=20, max_iter=500)
    df['Cluster'] = kmeans.fit_predict(X_scaled)

    # Rename cluster levels by price
    mean_price = df.groupby('Cluster')['Cleaned_Price'].mean().sort_values()
    order = mean_price.index.tolist()
    cluster_names = {
        order[0]: 'Budget',
        order[1]: 'Mid-Range',
        order[2]: 'Luxury'
    }
    df['Segment'] = df['Cluster'].map(cluster_names)

    # ---------------------------
    # 5️⃣ Best Car Per Brand
    # ---------------------------
    best_cars = []

    for brand, group in df.groupby('Brand'):
        points = X_scaled[group.index]
        centers_local = kmeans.cluster_centers_[group['Cluster'].values]
        distances = np.linalg.norm(points - centers_local, axis=1)

        group = group.assign(Distance=distances)
        best_row = group.loc[group['Distance'].idxmin()]
        best_cars.append(best_row)

    best_df = pd.DataFrame(best_cars)

    # ============================================================
    # 6️⃣ FIG 1 – Scatter Plot + Centroids + Best Cars
    # ============================================================
    fig1 = plt.figure(figsize=(10, 6))
    colors = {'Budget': 'skyblue', 'Mid-Range': 'orange', 'Luxury': 'green'}

    for seg, color in colors.items():
        sub = df[df['Segment'] == seg]
        plt.scatter(sub['Horsepower'], sub['Cleaned_Price'] / 1e5,
                    label=seg, color=color, alpha=0.6)

    # Best Cars (star marker)
    plt.scatter(best_df['Horsepower'], best_df['Cleaned_Price'] / 1e5,
                color='red', s=150, marker='*', edgecolor='black',
                label='Best Car')

    # Centroids
    centroid_points = scaler.inverse_transform(kmeans.cluster_centers_)
    plt.scatter(centroid_points[:, 0], centroid_points[:, 1] / 1e5,
                marker='X', s=400, edgecolor='black', linewidth=2,
                facecolors='yellow', label='Cluster Centroid')

    plt.title("🚗 Car Segmentation by Horsepower vs Price")
    plt.xlabel("Horsepower (HP)")
    plt.ylabel("Price (₹ Lakhs)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    # ============================================================
    # 7️⃣ FIG 2 – Segment Count Bar Chart
    # ============================================================
    fig2 = plt.figure(figsize=(8, 5))
    seg_counts = best_df['Segment'].value_counts().reindex(['Budget', 'Mid-Range', 'Luxury'])
    bars = plt.bar(seg_counts.index, seg_counts.values,
                   color=['skyblue', 'orange', 'lightgreen'])

    plt.title("🏁 Best Car Count by Segment")
    plt.xlabel("Segment Type")
    plt.ylabel("Number of Brands")

    for bar in bars:
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 int(bar.get_height()), ha='center', va='bottom', fontsize=11)
    plt.tight_layout()

    # ============================================================
    # 8️⃣ FIG 3 – Best Cars with Brand + Model Labels
    # ============================================================
    fig3 = plt.figure(figsize=(10, 6))
    segments = ['Budget', 'Mid-Range', 'Luxury']
    colors = ['skyblue', 'orange', 'lightgreen']
    seg_counts = best_df['Segment'].value_counts().reindex(segments)

    bars = plt.bar(segments, seg_counts.values, color=colors, edgecolor='black')

    for bar, seg in zip(bars, segments):
        sub = best_df[best_df['Segment'] == seg]
        labels = [
            f"{row['Brand']} - {row['Model']} ({row['Cleaned_Price'] / 1e5:.2f} L)"
            for _, row in sub.iterrows()
        ]
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.1,
                 "\n".join(labels),
                 ha='center',
                 fontsize=9)

    plt.title("🏁 Best Cars by Segment with Brand & Model")
    plt.xlabel("Segment")
    plt.ylabel("Number of Brands")
    plt.tight_layout()

    # ============================================================
    # Return all figures to Streamlit
    # ============================================================
    return fig1, fig2, fig3
