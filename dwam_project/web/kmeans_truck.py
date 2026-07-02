import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------------------------
# Helper Functions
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

def extract_load(value):
    if pd.isna(value):
        return np.nan
    s = str(value).replace('tons', '').replace('Ton', '').replace('T', '').strip()
    nums = re.findall(r'[\d.]+', s)
    return float(nums[0]) if nums else np.nan

# ---------------------------
# Main Function
# ---------------------------
def show_kmeans_truck(file_path):
    df = pd.read_excel(file_path)
    
    # Clean data
    df['Cleaned_Price'] = df['Price (INR)'].apply(convert_price)
    df['Cleaned_Load'] = df['Load_Capacity'].apply(extract_load)
    df = df.dropna(subset=['Cleaned_Price', 'Cleaned_Load']).reset_index(drop=True)
    
    # Scale features
    X = df[['Cleaned_Load', 'Cleaned_Price']]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # K-Means clustering
    kmeans = KMeans(n_clusters=3, init='k-means++', n_init=20, max_iter=500, random_state=42)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    centroids_unscaled = scaler.inverse_transform(kmeans.cluster_centers_)
    
    # Segment names
    mean_price = df.groupby('Cluster')['Cleaned_Price'].mean().sort_values()
    order = mean_price.index.tolist()
    cluster_names = {order[0]: 'Budget', order[1]: 'Mid-Range', order[2]: 'Heavy Duty'}
    df['Segment'] = df['Cluster'].map(cluster_names)
    
    # Best truck per brand
    best_trucks = []
    for brand, group in df.groupby('Brand'):
        points = X_scaled[group.index]
        centers_local = kmeans.cluster_centers_[group['Cluster'].values]
        distances = np.linalg.norm(points - centers_local, axis=1)
        group = group.assign(Distance=distances)
        best_trucks.append(group.loc[group['Distance'].idxmin()])
    best_df = pd.DataFrame(best_trucks).reset_index(drop=True)
    
    colors = {'Budget': 'skyblue', 'Mid-Range': 'orange', 'Heavy Duty': 'green'}
    segments = ['Budget', 'Mid-Range', 'Heavy Duty']
    colors_list = ['skyblue', 'orange', 'lightgreen']
    
    # ---------------------------
    # Figure 1: Scatter plot
    # ---------------------------
    fig1, ax1 = plt.subplots(figsize=(10,6))
    for seg, col in colors.items():
        sub = df[df['Segment'] == seg]
        ax1.scatter(sub['Cleaned_Load'], sub['Cleaned_Price']/1e5, label=seg, color=col, alpha=0.6)
    
    ax1.scatter(best_df['Cleaned_Load'], best_df['Cleaned_Price']/1e5,
                color='red', s=150, marker='*', edgecolor='black', label='Best Truck')
    
    ax1.scatter(centroids_unscaled[:,0], centroids_unscaled[:,1]/1e5,
                marker='X', s=400, edgecolor='black', facecolors='yellow', linewidth=2, label='Cluster Centroid')
    
    ax1.set_title("🚚 Truck Segmentation by Load Capacity vs Price")
    ax1.set_xlabel("Load Capacity (Tons)")
    ax1.set_ylabel("Price (₹ Lakhs)")
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend()
    plt.tight_layout()
    
    # ---------------------------
    # Figure 2: Best truck count per segment
    # ---------------------------
    fig2, ax2 = plt.subplots(figsize=(8,5))
    seg_counts = best_df['Segment'].value_counts().reindex(segments).fillna(0).astype(int)
    bars = ax2.bar(seg_counts.index, seg_counts.values, color=colors_list, edgecolor='black')
    
    ax2.set_title("🏁 Best Truck Count by Segment")
    ax2.set_xlabel("Segment")
    ax2.set_ylabel("Number of Brands")
    
    for bar in bars:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, str(int(bar.get_height())),
                 ha='center', va='bottom', fontsize=11)
    ax2.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    # ---------------------------
    # Figure 3: Single bar per segment with Brand-Model labels
    # ---------------------------
    fig3, ax3 = plt.subplots(figsize=(10,6))
    bars = ax3.bar(segments, [best_df[best_df['Segment']==seg].shape[0] for seg in segments],
                   color=colors_list, edgecolor='black')
    
    for bar, seg in zip(bars, segments):
        sub = best_df[best_df['Segment'] == seg]
        labels = [f"{row['Brand']} - {row['Model']} ({row['Cleaned_Price']/1e5:.2f} L)" 
                  for _, row in sub.iterrows()]
        label_text = "\n".join(labels)
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 label_text, ha='center', va='bottom', fontsize=9)
    
    ax3.set_title("🏁 Best Trucks by Segment with Brand & Model")
    ax3.set_xlabel("Segment")
    ax3.set_ylabel("Number of Brands")
    ax3.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    return fig1, fig2, fig3

# ---------------------------
# Example Usage
# ---------------------------
# file_path = r"D:\dwam_project\truck\truck_sales.xlsx"
# fig1, fig2, fig3 = truck_kmeans_figures(file_path)
# plt.show()
