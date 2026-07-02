import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Create the dataset
data = {
    'Brand': ['Tata Motors', 'Tata Motors', 'Tata Motors', 'Mahindra', 'Mahindra', 'Mahindra', 
              'Ashok Leyland', 'Ashok Leyland', 'Ashok Leyland', 'Eicher (VECV)', 'Eicher (VECV)', 
              'Eicher (VECV)', 'BharatBenz', 'BharatBenz', 'Force Motors', 'Force Motors', 'SML Isuzu'],
    'Model': ['Prima LX 2525', 'Signa 2818', 'Ultra 1918.T', 'Blazo X 55', 'Furio 25T', 'Jeeto PRO 7T',
              'U-Truck 2516', 'Captain 3620', 'Ecomet 1615', 'Pro 2110XP', 'Eicher 6075', 'Eicher Pro 3015',
              '5528TT', '3123R', 'Shakthiman 26', 'Traveller 30', 'FVR 34'],
    'Units_Sold': [10901, 12208, 8284, 17400, 7909, 2214, 5506, 7929, 2313, 1184, 1015, 5075, 1376, 775, 954, 667, 690],
    'Price_INR': [3200000, 2850000, 2400000, 4100000, 2200000, 1500000, 2700000, 3800000, 2250000,
                  1931714, 1600000, 2600000, 4200000, 3100000, 2126508, 2100000, 3741803],
    'Fuel_Efficiency': [6.5, 6.8, 7.2, 4.8, 6.7, 9.0, 6.6, 5.0, 8.0, 9.0, 10.0, 6.0, 4.2, 5.0, 11.0, 10.5, 6.5],
    'Market_Share': [12.4, 13.88, 9.42, 19.78, 8.99, 2.52, 6.26, 9.02, 2.63, 1.35, 1.15, 5.77, 1.56, 0.88, 1.08, 0.76, 0.78],
    'Load_Capacity_T': [25, 28, 19, 55, 25, 7, 25, 36, 10.5, 7, 6, 30, 55, 31, 5, 3.5, 18]
}

df = pd.DataFrame(data)

# Set up the plotting style
plt.style.use('seaborn-v0_8')
fig = plt.figure(figsize=(18, 12))

# Create subplots
ax1 = plt.subplot2grid((2, 3), (0, 0))  # Pie Chart
ax2 = plt.subplot2grid((2, 3), (0, 1))  # Bar Chart 1
ax3 = plt.subplot2grid((2, 3), (0, 2))  # Bar Chart 2
ax4 = plt.subplot2grid((2, 3), (1, 0))  # Line Graph
ax5 = plt.subplot2grid((2, 3), (1, 1))  # Box Plot 1
ax6 = plt.subplot2grid((2, 3), (1, 2))  # Box Plot 2

# Graph 1: Market Share Pie Chart (Exploded)
brand_market_share = df.groupby('Brand')['Market_Share'].sum()
colors_pie = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57', '#FF9FF3', '#54A0FF']
explode = [0.1 if i == brand_market_share.idxmax() else 0 for i in brand_market_share.index]

wedges, texts, autotexts = ax1.pie(brand_market_share.values, labels=brand_market_share.index, 
                                   autopct='%1.1f%%', colors=colors_pie, explode=explode, 
                                   startangle=90, shadow=True)
ax1.set_title('Market Share Distribution by Brand', fontsize=14, fontweight='bold', color='#2E86AB')

# Make labels attractive
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(10)

# Graph 2: Brand-wise Total Sales Bar Chart
brand_sales = df.groupby('Brand')['Units_Sold'].sum().sort_values(ascending=True)
colors_bar = plt.cm.viridis(np.linspace(0, 1, len(brand_sales)))
bars = ax2.barh(brand_sales.index, brand_sales.values, color=colors_bar, edgecolor='black', alpha=0.8)

ax2.set_xlabel('Total Units Sold', fontsize=12, fontweight='bold')
ax2.set_ylabel('Brand', fontsize=12, fontweight='bold')
ax2.set_title('Total Sales by Brand (Horizontal Bar Chart)', fontsize=14, fontweight='bold', color='#2E86AB')

# Add value labels on bars
for bar in bars:
    width = bar.get_width()
    ax2.text(width + 100, bar.get_y() + bar.get_height()/2, f'{width:,}', 
             ha='left', va='center', fontweight='bold', fontsize=10)

# Graph 3: Average Price by Brand Bar Chart
brand_prices = df.groupby('Brand')['Price_INR'].mean().sort_values(ascending=False)
colors_price = plt.cm.plasma(np.linspace(0, 1, len(brand_prices)))
bars2 = ax3.bar(brand_prices.index, brand_prices.values/1000000, color=colors_price, edgecolor='black', alpha=0.8)

ax3.set_xlabel('Brand', fontsize=12, fontweight='bold')
ax3.set_ylabel('Average Price (INR Millions)', fontsize=12, fontweight='bold')
ax3.set_title('Average Price by Brand', fontsize=14, fontweight='bold', color='#2E86AB')
ax3.tick_params(axis='x', rotation=45)

# Add value labels on bars
for bar in bars2:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2, height + 0.1, f'₹{height:.1f}M', 
             ha='center', va='bottom', fontweight='bold', fontsize=9)

# Graph 4: Fuel Efficiency vs Price Line Graph
brand_avg = df.groupby('Brand').agg({'Fuel_Efficiency': 'mean', 'Price_INR': 'mean'}).reset_index()

# Create line graph with markers
ax4.plot(brand_avg['Brand'], brand_avg['Fuel_Efficiency'], marker='o', linewidth=3, 
         markersize=8, label='Fuel Efficiency (kmpl)', color='#FF6B6B')
ax4.set_xlabel('Brand', fontsize=12, fontweight='bold')
ax4.set_ylabel('Fuel Efficiency (kmpl)', fontsize=12, fontweight='bold', color='#FF6B6B')
ax4.tick_params(axis='x', rotation=45)
ax4.grid(True, alpha=0.3)

# Create twin axis for price
ax4_twin = ax4.twinx()
ax4_twin.plot(brand_avg['Brand'], brand_avg['Price_INR']/1000000, marker='s', linewidth=3, 
              markersize=6, label='Price (INR Millions)', color='#4ECDC4')
ax4_twin.set_ylabel('Price (INR Millions)', fontsize=12, fontweight='bold', color='#4ECDC4')

ax4.set_title('Fuel Efficiency vs Price by Brand', fontsize=14, fontweight='bold', color='#2E86AB')

# Combine legends
lines1, labels1 = ax4.get_legend_handles_labels()
lines2, labels2 = ax4_twin.get_legend_handles_labels()
ax4.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

# Graph 5: Box Plot - Price Distribution by Brand
price_data = [df[df['Brand'] == brand]['Price_INR']/1000000 for brand in df['Brand'].unique()]
box_plot1 = ax5.boxplot(price_data, labels=df['Brand'].unique(), patch_artist=True)
ax5.set_xlabel('Brand', fontsize=12, fontweight='bold')
ax5.set_ylabel('Price (INR Millions)', fontsize=12, fontweight='bold')
ax5.set_title('Price Distribution by Brand (Box Plot)', fontsize=14, fontweight='bold', color='#2E86AB')
ax5.tick_params(axis='x', rotation=45)

# Color the boxes
colors_box = plt.cm.Set3(np.linspace(0, 1, len(price_data)))
for patch, color in zip(box_plot1['boxes'], colors_box):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

# Graph 6: Box Plot - Fuel Efficiency Distribution by Brand
efficiency_data = [df[df['Brand'] == brand]['Fuel_Efficiency'] for brand in df['Brand'].unique()]
box_plot2 = ax6.boxplot(efficiency_data, labels=df['Brand'].unique(), patch_artist=True)
ax6.set_xlabel('Brand', fontsize=12, fontweight='bold')
ax6.set_ylabel('Fuel Efficiency (kmpl)', fontsize=12, fontweight='bold')
ax6.set_title('Fuel Efficiency Distribution by Brand (Box Plot)', fontsize=14, fontweight='bold', color='#2E86AB')
ax6.tick_params(axis='x', rotation=45)

# Color the boxes
for patch, color in zip(box_plot2['boxes'], colors_box):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

plt.tight_layout()
plt.subplots_adjust(top=0.92)
plt.show()

print("Dashboard 1 created successfully! Showing comprehensive sales analysis.")