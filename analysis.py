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
