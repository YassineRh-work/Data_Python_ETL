import pandas as pd 
import numpy as np 

df = pd.read_csv('sales_and_customer_insights.csv')  # or drag file into VS Code
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nData types & missing values:")
print(df.info())
print("\nBasic stats:")
print(df.describe())

#date_conversion_to_datetime
df['Launch_Date'] = pd.to_datetime(df['Launch_Date'])
df['Peak_Sales_Date'] = pd.to_datetime(df['Peak_Sales_Date'])
print(df[['Launch_Date', 'Peak_Sales_Date']].head())

#customer_activity
df['R_score'] = pd.qcut(df['Time_Between_Purchases'], 5, labels=[5,4,3,2,1])  # Recency: lower days = better
df['F_score'] = pd.qcut(df['Purchase_Frequency'], 5, labels=[1,2,3,4,5])      # Frequency: higher = better
df['M_score'] = pd.qcut(df['Average_Order_Value'], 5, labels=[1,2,3,4,5])    # Monetary: higher = better
df['RFM_Score'] = df['R_score'].astype(str) + df['F_score'].astype(str) + df['M_score'].astype(str)

# Business segments
df['High_Value'] = df['Lifetime_Value'] > df['Lifetime_Value'].quantile(0.75)  # Top 25%
df['At_Risk'] = (df['Churn_Probability'] > 0.7) & df['High_Value']

print("✅ New columns created!")
print("\nRFM Distribution (Top 10):")
print(df['RFM_Score'].value_counts().head(10))
print(f"\nHigh Value customers: {df['High_Value'].sum():,}")
print(f"At Risk customers: {df['At_Risk'].sum():,}")

df['RFM_Score'] = df['R_score'].astype(str) + df['F_score'].astype(str) + df['M_score'].astype(str)
print("Top RFM segments:")
print(df['RFM_Score'].value_counts().head(10))

# High Value: Top 25% Lifetime_Value
df['High_Value'] = df['Lifetime_Value'] > df['Lifetime_Value'].quantile(0.75)
print("High Value customers:", df['High_Value'].sum())

# At Risk: High churn + High value
df['At_Risk'] = (df['Churn_Probability'] > 0.7) & df['High_Value']
print("At Risk customers:", df['At_Risk'].sum())

# Table of insights
print("Avg Lifetime Value:", df['Lifetime_Value'].mean())
print("Avg Churn Rate:", df['Churn_Probability'].mean())

# Best performing groups
print("Best Region by LTV:", df.groupby('Region')['Lifetime_Value'].mean().idxmax())
print("Best Retention Strategy:", df.groupby('Retention_Strategy')['Lifetime_Value'].mean().idxmax())

# Churn by RFM
churn_by_rfm = df.groupby('RFM_Score')['Churn_Probability'].mean().sort_values(ascending=False)
print("Highest churn RFM:", churn_by_rfm.head())

import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. RFM Scatterplot
sns.scatterplot(data=df, x='F_score', y='M_score', hue='At_Risk', 
                size='R_score', sizes=(50, 200), ax=axes[0,0])
axes[0,0].set_title('RFM: Champions vs At-Risk')

# 2. LTV by Region
region_ltv = df.groupby('Region')['Lifetime_Value'].mean()
region_ltv.plot(kind='bar', ax=axes[0,1], color='steelblue')
axes[0,1].set_title('Avg LTV by Region')

# 3. Churn Heatmap
pivot = df.pivot_table('Churn_Probability', 'Most_Frequent_Category', 'Retention_Strategy')
sns.heatmap(pivot, annot=True, cmap='Reds', ax=axes[1,0])
axes[1,0].set_title('Churn by Category x Strategy')

# 4. Value Distribution
plt.tight_layout()
plt.savefig('rfm_dashboard.png', dpi=300, bbox_inches='tight')
plt.show()
