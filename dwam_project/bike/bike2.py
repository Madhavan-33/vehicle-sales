import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ========================
# Load the dataset
# ========================
df = pd.read_csv('bike_2.csv')

# Convert numeric columns and handle missing values
cols_to_convert = ['Engine Capacity (cc)', 'Sales Volume', 'YoY Growth (%)',
                   'MoM Growth (%)', 'Market Share (%)', 'Price (INR)', 'Fuel Efficiency (kmpl)']
for col in cols_to_convert:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df['Engine Capacity (cc)'].fillna(df['Engine Capacity (cc)'].median(), inplace=True)
df['Fuel Efficiency (kmpl)'].fillna(df['Fuel Efficiency (kmpl)'].median(), inplace=True)

# ========================
# Dashboard Charts
# ========================



# Chart 2: Sales Distribution by Segment (Pie Chart)
plt.figure(figsize=(8, 8))
segment_sales = df.groupby('Segment')['Sales Volume'].sum().sort_values(ascending=False)
explode = [0.1 if i == 0 else 0 for i in range(len(segment_sales))]
colors = plt.cm.Pastel1(np.linspace(0, 1, len(segment_sales)))
plt.pie(segment_sales.values, labels=segment_sales.index, autopct='%1.1f%%', colors=colors,
        startangle=90, explode=explode)
plt.title('📊 Sales Distribution by Segment', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# Chart 3: Price vs Fuel Efficiency by Propulsion Type (Line/Scatter)
plt.figure(figsize=(10, 6))
propulsion_types = df['Propulsion Type'].unique()
colors = {'ICE': '#FF6B6B', 'Electric': '#4ECDC4'}
for propulsion in propulsion_types:
    subset = df[df['Propulsion Type'] == propulsion]
    plt.scatter(subset['Price (INR)'], subset['Fuel Efficiency (kmpl)'], 
                alpha=0.6, label=propulsion, s=50, c=colors.get(propulsion, '#000000'))
plt.title('⚡ Price vs Fuel Efficiency by Propulsion Type', fontsize=14, fontweight='bold')
plt.xlabel('Price (INR)')
plt.ylabel('Fuel Efficiency (kmpl)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Chart 4: Engine Capacity by Segment (Box Plot)
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='Segment', y='Engine Capacity (cc)', palette='coolwarm')
plt.title('🔧 Engine Capacity by Segment', fontsize=14, fontweight='bold')
plt.xlabel('Segment')
plt.ylabel('Engine Capacity (cc)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Chart 5: Sales by Geographic Region (Bar Chart)
plt.figure(figsize=(10, 6))
region_sales = df.groupby('Geographic Region')['Sales Volume'].sum().sort_values(ascending=False)
colors = plt.cm.viridis(np.linspace(0, 1, len(region_sales)))
plt.barh(region_sales.index, region_sales.values, color=colors, alpha=0.8)
plt.title('🌍 Sales by Geographic Region', fontsize=14, fontweight='bold')
plt.xlabel('Sales Volume')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# Chart 6: YoY Growth by Manufacturer (Box Plot)
plt.figure(figsize=(10, 6))
top_manufacturers = df['Manufacturer'].value_counts().head(8).index
manufacturer_growth = df[df['Manufacturer'].isin(top_manufacturers)]
sns.boxplot(data=manufacturer_growth, x='Manufacturer', y='YoY Growth (%)', palette='Set2')
plt.title('📈 YoY Growth by Manufacturer', fontsize=14, fontweight='bold')
plt.xlabel('Manufacturer')
plt.ylabel('YoY Growth (%)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Chart 7: Target Audience Preferences (Stacked Bar Chart)
plt.figure(figsize=(10, 6))
audience_segment = pd.crosstab(df['Target Audience'], df['Segment'])
audience_segment.plot(kind='bar', stacked=True, colormap='tab10', ax=plt.gca())
plt.title('👥 Target Audience Preferences', fontsize=14, fontweight='bold')
plt.xlabel('Target Audience')
plt.ylabel('Number of Models')
plt.xticks(rotation=45)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# Chart 8: Dominant Market Trends (Pie Chart)
plt.figure(figsize=(8, 8))
trend_counts = df['Market Trends'].value_counts()
explode = [0.1] + [0] * (len(trend_counts) - 1)
colors = plt.cm.Pastel2(np.linspace(0, 1, len(trend_counts)))
plt.pie(trend_counts.values, labels=trend_counts.index, autopct='%1.1f%%', 
        colors=colors, startangle=90, explode=explode)
plt.title('📈 Dominant Market Trends', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# Chart 9: Customer Opinion Distribution (Bar Chart)
plt.figure(figsize=(10, 6))
opinion_dist = df['Customer Opinion'].value_counts()
colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFD700']
bars = plt.bar(opinion_dist.index, opinion_dist.values, color=colors[:len(opinion_dist)], alpha=0.8)
plt.title('😊 Customer Opinion Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Customer Opinion')
plt.ylabel('Number of Models')
for i, v in enumerate(opinion_dist.values):
    plt.text(i, v + 0.1, str(v), ha='center', va='bottom')
plt.tight_layout()
plt.show()
