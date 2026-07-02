import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ========================
# Load dataset
# ========================
df = pd.read_excel('car-2.ods', engine='odf')
df.columns = df.columns.str.strip()
df['Units_Sold'] = pd.to_numeric(df['Units_Sold'], errors='coerce').fillna(0)

months_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul']
df['Month'] = pd.Categorical(df['Month'], categories=months_order, ordered=True)

# ========================
# 1. Bar Graph: Month-wise Units Sold by Brand
# ========================
monthly_brand_sales = df.pivot_table(
    index='Month', columns='Brand', values='Units_Sold', aggfunc='sum'
).reindex(months_order)

plt.figure(figsize=(16, 8))
monthly_brand_sales.plot(kind='bar', stacked=False, width=0.8)
plt.title('📊 Month-wise Units Sold by Brand', fontsize=18, fontweight='bold')
plt.xlabel('Month', fontsize=14)
plt.ylabel('Units Sold', fontsize=14)
plt.xticks(rotation=0)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# ========================
# 2. Pie Chart: Total Units Sold by Brand (Top + Others)
# ========================
brand_sales = df.groupby('Brand')['Units_Sold'].sum().sort_values(ascending=False)
top_brands = brand_sales.head(5)
others = pd.Series(brand_sales[5:].sum(), index=['Others'])
brand_sales_final = pd.concat([top_brands, others])
colors = plt.cm.Pastel1(np.linspace(0, 1, len(brand_sales_final)))

plt.figure(figsize=(8, 8))
plt.pie(brand_sales_final.values, labels=brand_sales_final.index, autopct='%1.1f%%',
        startangle=90, colors=colors, explode=[0.05]*len(brand_sales_final))
plt.title('🥧 Market Share: Top Brands + Others', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# ========================
# 3. Line Graph: Total Units Sold Trend Month-wise
# ========================
monthly_sales = df.groupby('Month')['Units_Sold'].sum().reindex(months_order)

plt.figure(figsize=(10, 6))
plt.plot(months_order, monthly_sales.values, marker='o', color='blue', linewidth=2)
plt.title('📈 Monthly Units Sold Trend', fontsize=16, fontweight='bold')
plt.xlabel('Month', fontsize=14)
plt.ylabel('Units Sold', fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ========================
# 4. Bar Graph: Total Units Sold by Body Type
# ========================
body_type_sales = df.groupby('Body_Type')['Units_Sold'].sum().sort_values(ascending=False)
colors = plt.cm.Pastel2(np.linspace(0, 1, len(body_type_sales)))

plt.figure(figsize=(10, 6))
plt.bar(body_type_sales.index, body_type_sales.values, color=colors, edgecolor='black')
plt.title('📦 Total Units Sold by Body Type', fontsize=16, fontweight='bold')
plt.xlabel('Body Type', fontsize=14)
plt.ylabel('Units Sold', fontsize=14)
plt.xticks(rotation=45)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()
  