import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Create monthly sales data
months = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August']
brands = ['Tata Motors', 'Mahindra', 'Ashok Leyland', 'Eicher (VECV)', 'BharatBenz', 'Force Motors', 'SML Isuzu']

# Generate sample monthly data
np.random.seed(42)
monthly_data = []
for month in months:
    for brand in brands:
        base_sales = {
            'Tata Motors': 8000, 'Mahindra': 9000, 'Ashok Leyland': 5000,
            'Eicher (VECV)': 2000, 'BharatBenz': 800, 'Force Motors': 600, 'SML Isuzu': 500
        }
        sales = base_sales[brand] + np.random.randint(-500, 1000)
        monthly_data.append({'Month': month, 'Brand': brand, 'Units_Sold': sales})

df_monthly = pd.DataFrame(monthly_data)

# Set up the plotting style
plt.style.use('seaborn-v0_8-darkgrid')
fig = plt.figure(figsize=(16, 12))
fig.suptitle('MONTHLY TRUCK SALES TRENDS 2025\nTime Series & Performance Analysis', 
             fontsize=18, fontweight='bold', color='#A23B72', y=0.98)

# Create subplots
ax1 = plt.subplot2grid((2, 2), (0, 0))  # Line Graph - Monthly Trends
ax2 = plt.subplot2grid((2, 2), (0, 1))  # Bar Chart - Quarterly Summary
ax3 = plt.subplot2grid((2, 2), (1, 0))  # Pie Chart - Quarter Distribution
ax4 = plt.subplot2grid((2, 2), (1, 1))  # Box Plot - Monthly Variation

# Graph 1: Line Graph - Monthly Sales Trends by Brand
colors_line = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57', '#FF9FF3', '#54A0FF']
markers = ['o', 's', '^', 'D', 'v', '<', '>']

for i, brand in enumerate(brands):
    brand_data = df_monthly[df_monthly['Brand'] == brand]
    ax1.plot(brand_data['Month'], brand_data['Units_Sold'], 
             marker=markers[i], linewidth=2.5, markersize=6, 
             label=brand, color=colors_line[i])

ax1.set_xlabel('Month', fontsize=12, fontweight='bold')
ax1.set_ylabel('Units Sold', fontsize=12, fontweight='bold')
ax1.set_title('Monthly Sales Trends by Brand (Line Graph)', fontsize=14, fontweight='bold', color='#A23B72')
ax1.legend(loc='upper left', bbox_to_anchor=(1, 1))
ax1.tick_params(axis='x', rotation=45)
ax1.grid(True, alpha=0.3)

# Add quarter separators
for i, month in enumerate(months):
    if month in ['March', 'June']:  # End of quarters
        ax1.axvline(x=i, color='gray', linestyle='--', alpha=0.5)

# Graph 2: Bar Chart - Quarterly Performance
# Add quarter information
quarter_map = {
    'January': 'Q1', 'February': 'Q1', 'March': 'Q1',
    'April': 'Q2', 'May': 'Q2', 'June': 'Q2',
    'July': 'Q3', 'August': 'Q3'
}
df_monthly['Quarter'] = df_monthly['Month'].map(quarter_map)

quarterly_sales = df_monthly.groupby(['Brand', 'Quarter'])['Units_Sold'].sum().unstack()

# Create grouped bar chart
x = np.arange(len(brands))
width = 0.25
quarters = ['Q1', 'Q2', 'Q3']

for i, quarter in enumerate(quarters):
    sales_data = quarterly_sales[quarter].values if quarter in quarterly_sales.columns else [0]*len(brands)
    ax2.bar(x + i*width, sales_data, width, label=quarter, 
            color=colors_line[i], edgecolor='black', alpha=0.8)

ax2.set_xlabel('Brand', fontsize=12, fontweight='bold')
ax2.set_ylabel('Total Units Sold', fontsize=12, fontweight='bold')
ax2.set_title('Quarterly Sales Performance by Brand (Grouped Bar Chart)', 
              fontsize=14, fontweight='bold', color='#A23B72')
ax2.set_xticks(x + width)
ax2.set_xticklabels(brands, rotation=45)
ax2.legend()

# Add value labels on bars
for i, brand in enumerate(brands):
    for j, quarter in enumerate(quarters):
        if quarter in quarterly_sales.columns:
            height = quarterly_sales[quarter].iloc[i]
            if height > 0:
                ax2.text(i + j*width, height + 100, f'{height:,}', 
                        ha='center', va='bottom', fontweight='bold', fontsize=8)

# Graph 3: Pie Chart - Quarter-wise Sales Distribution
quarter_totals = df_monthly.groupby('Quarter')['Units_Sold'].sum()
colors_quarter = ['#FF6B6B', '#4ECDC4', '#45B7D1']
explode_quarter = [0.05, 0.05, 0.05]

wedges, texts, autotexts = ax3.pie(quarter_totals.values, labels=quarter_totals.index, 
                                   autopct='%1.1f%%', colors=colors_quarter, explode=explode_quarter,
                                   startangle=90, shadow=True)
ax3.set_title('Sales Distribution by Quarter', fontsize=14, fontweight='bold', color='#A23B72')

# Make labels attractive
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')

# Graph 4: Box Plot - Monthly Sales Variation by Brand
sales_by_brand = [df_monthly[df_monthly['Brand'] == brand]['Units_Sold'] for brand in brands]
box_plot = ax4.boxplot(sales_by_brand, labels=brands, patch_artist=True)
ax4.set_xlabel('Brand', fontsize=12, fontweight='bold')
ax4.set_ylabel('Units Sold', fontsize=12, fontweight='bold')
ax4.set_title('Monthly Sales Variation by Brand (Box Plot)', fontsize=14, fontweight='bold', color='#A23B72')
ax4.tick_params(axis='x', rotation=45)

# Color the boxes
for patch, color in zip(box_plot['boxes'], colors_line):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

# Add mean value markers
for i, brand_sales in enumerate(sales_by_brand):
    mean_val = brand_sales.mean()
    ax4.plot(i+1, mean_val, 'D', color='red', markersize=8, markeredgecolor='black')
    ax4.text(i+1, mean_val + 200, f'Mean: {mean_val:.0f}', 
             ha='center', va='bottom', fontweight='bold', fontsize=8)

plt.tight_layout()
plt.subplots_adjust(top=0.94)
plt.show()

print("Dashboard 2 created successfully! Showing monthly trends and comparative analysis.")
print("\nKey Features:")
print("✓ Line Graphs - Sales trends over time")
print("✓ Bar Charts - Comparative performance")
print("✓ Pie Charts - Distribution analysis") 
print("✓ Box Plots - Variation and outliers detection")