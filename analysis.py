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

# Palette professionnelle (bleu/vert = positif, rouge = risque)
colors_good = sns.color_palette("Blues", 3)[2]
colors_risk = sns.color_palette("Reds", 3)[2]
colors_neutral = 'steelblue'

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('🚀 Dashboard RFM & Churn - Insights Clients VIP', fontsize=16, fontweight='bold')

# 1. RFM amélioré : Top segments + At-Risk mis en évidence
top_rfm = df['RFM_Score'].value_counts().head(7)
bars = axes[0,0].bar(range(len(top_rfm)), top_rfm.values, 
                     color=['gold' if s in ['555','554','545'] else colors_neutral for s in top_rfm.index])
axes[0,0].set_title('🏆 Top 7 Segments RFM (Champions en Or)', fontweight='bold')
axes[0,0].set_xticks(range(len(top_rfm)))
axes[0,0].set_xticklabels(top_rfm.index, rotation=45)
for i, bar in enumerate(bars):
    height = bar.get_height()
    axes[0,0].text(bar.get_x() + bar.get_width()/2., height + 20, 
                   f'{int(height)}', ha='center', va='bottom')

# At-Risk overlay (barres rouges)
risk_count = df['At_Risk'].sum()
axes[0,0].bar(7, risk_count, color=colors_risk, alpha=0.7, label=f'At-Risk: {risk_count:,}')
axes[0,0].legend()

# 2. LTV par Région + Meilleure mise en évidence
region_ltv = df.groupby('Region')['Lifetime_Value'].mean().sort_values(ascending=False)
colors_region = ['gold' if region_ltv.index[0] == r else colors_neutral for r in region_ltv.index]
region_ltv.plot(kind='bar', ax=axes[0,1], color=colors_region, alpha=0.8)
axes[0,1].set_title(f'💰 LTV Moyen par Région\n⭐ {region_ltv.index[0]}: {region_ltv.iloc[0]:.0f}€', fontweight='bold')
axes[0,1].tick_params(axis='x', rotation=0)

# 3. Heatmap Churn + Seuils critiques
pivot = df.pivot_table('Churn_Probability', 'Most_Frequent_Category', 'Retention_Strategy', aggfunc='mean')
sns.heatmap(pivot, annot=True, fmt='.1%', cmap='RdYlGn_r', center=0.5, ax=axes[1,0],
            cbar_kws={'label': 'Prob. Churn'})
axes[1,0].set_title('🔥 Churn par Catégorie x Stratégie\n(Vert=bien, Rouge=ALERTE >50%)', fontweight='bold')

# 4. KPI Business (CORRIGÉ)
ltv_mean = df['Lifetime_Value'].mean()
churn_mean = df['Churn_Probability'].mean()
high_count = df['High_Value'].sum()
risk_count = df['At_Risk'].sum()

values = [ltv_mean, churn_mean, high_count, risk_count]
labels = ['LTV Moyenne', 'Churn Moyen', 'VIP (Top25%)', '🚨 À Sauver']
colors_kpi = [colors_good, colors_risk, colors_good, colors_risk]

bars_kpi = axes[1,1].bar(labels, values, color=colors_kpi, alpha=0.8)
axes[1,1].set_title('📊 KPI Clés Business', fontweight='bold')
axes[1,1].tick_params(axis='x', rotation=45)

# Annotations avec formatage
for i, bar in enumerate(bars_kpi):
    height = bar.get_height()
    if i == 0:  # LTV en €
        axes[1,1].text(bar.get_x() + bar.get_width()/2., height * 1.01, 
                       f'{height:.0f}€', ha='center', va='bottom', fontweight='bold')
    elif i == 1:  # Churn en %
        axes[1,1].text(bar.get_x() + bar.get_width()/2., height * 1.01, 
                       f'{height:.1%}', ha='center', va='bottom', fontweight='bold')
    else:  # Entiers
        axes[1,1].text(bar.get_x() + bar.get_width()/2., height * 1.01, 
                       f'{int(height):,}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('dashboard_rfm_pro.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print("✅ Dashboard PRO sauvegardé : dashboard_rfm_pro.png")

# CALCULS 18 KPI (TOUS en 1 bloc)
ca_total = df['Lifetime_Value'].sum()
panier_moyen = df['Average_Order_Value'].mean()
nb_clients = len(df)
frequence_achat = df['Purchase_Frequency'].sum() / nb_clients
churn_moyen = df['Churn_Probability'].mean() * 100

top_region = df.groupby('Region')['Lifetime_Value'].sum().idxmax()
top_categ = df.groupby('Most_Frequent_Category')['Lifetime_Value'].sum().idxmax()
nb_vip = (df['Lifetime_Value'] > df['Lifetime_Value'].quantile(0.8)).sum()

print("✅ Calculs KPI terminés")

# 2. DASHBOARD avec ANNOTATIONS (votre style exact)
plt.rcParams['font.family'] = 'DejaVu Sans'  # Fix warning emoji
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('🚀 18 KPI SIMPLES avec Annotations', fontsize=18, fontweight='bold')

# 1️⃣ COMMERCIAL
kpi_com = [ca_total/1e6, panier_moyen, frequence_achat, nb_clients/1e3, churn_moyen]
bars1 = axes[0,0].bar(['CA(M€)', 'Panier€', 'Fréq/C', 'Clients(K)', 'Churn%'], kpi_com, 
                      color=['#1f77b4']*4 + ['#d62728'], alpha=0.8)
for bar, v in zip(bars1, kpi_com):
    axes[0,0].text(bar.get_x()+bar.get_width()/2., bar.get_height()*1.02, f'{v:.1f}', 
                   ha='center', va='bottom', fontweight='bold', fontsize=11)
axes[0,0].set_title('💰 Commercial', fontweight='bold', pad=20)

# 2️⃣ CAMEMBERT RÉGIONS
region_ca = df.groupby('Region')['Lifetime_Value'].sum()
wedges, texts, autotexts = axes[0,1].pie(region_ca.values, labels=region_ca.index, 
                                         autopct=lambda p: f'{p:.0f}%\n{region_ca.values[int(len(region_ca)*p/100)]:,.0f}€',
                                         startangle=90, textprops={'fontsize':10, 'fontweight':'bold'})
axes[0,1].set_title(f'Répartition CA\n⭐ {top_region}', fontweight='bold', pad=20)

# 3️⃣ LEADERS
tops = [region_ca[top_region]/1e6, df.groupby('Most_Frequent_Category')['Lifetime_Value'].sum()[top_categ]/1e6, nb_vip/1e3]
bars2 = axes[0,2].bar(['Top Région', 'Top Catégorie', 'VIP(K)'], tops, color='#ff7f0e', alpha=0.8)
for bar, v in zip(bars2, tops):
    axes[0,2].text(bar.get_x()+bar.get_width()/2., bar.get_height()*1.02, f'{v:.1f}', 
                   ha='center', va='bottom', fontweight='bold', fontsize=11)
axes[0,2].set_title('🏆 Leaders', fontweight='bold', pad=20)

# 4️⃣ ÉVOLUTION (optionnel)
if 'Launch_Date' in df.columns:
    df['Year'] = pd.to_datetime(df['Launch_Date']).dt.year
    ca_year = df.groupby('Year')['Lifetime_Value'].sum()
    line = ca_year.plot(ax=axes[1,0], marker='o', linewidth=4, color='#2ca02c')
    for year, value in ca_year.items():
        axes[1,0].annotate(f'{value/1e6:.1f}M', (year, value), xytext=(0,10), 
                          textcoords='offset points', fontweight='bold', fontsize=11)
axes[1,0].set_title('📈 Croissance CA', fontweight='bold', pad=20)

# 5️⃣ PANIER RÉGION
region_panier = df.groupby('Region')['Average_Order_Value'].mean()
bars3 = region_panier.plot(kind='bar', ax=axes[1,1], color='#ff7f0e')
for container in [bars3]:
    for bar, v in zip(container.patches, region_panier.values):
        axes[1,1].text(bar.get_x()+bar.get_width()/2., bar.get_height()*1.02, f'{v:.0f}€', 
                       ha='center', va='bottom', fontweight='bold', fontsize=11)
plt.setp(axes[1,1].get_xticklabels(), rotation=45)
axes[1,1].set_title('🛒 Panier/Région', fontweight='bold')

# 6️⃣ CHURN CATÉGORIE
churn_cat = df.groupby('Most_Frequent_Category')['Churn_Probability'].mean()
bars4 = churn_cat.plot(kind='bar', ax=axes[1,2], color='#d62728', alpha=0.7)
for bar, v in zip(bars4.patches, churn_cat.values):
    axes[1,2].text(bar.get_x()+bar.get_width()/2., bar.get_height()*1.02, f'{v:.1%}', 
                   ha='center', va='bottom', fontweight='bold', fontsize=11)
plt.setp(axes[1,2].get_xticklabels(), rotation=45)
axes[1,2].set_title('⚠️ Churn/Catégorie', fontweight='bold')

plt.tight_layout()
plt.savefig('dashboard_final.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ Dashboard FINAL sauvé : dashboard_final.png")
print(f"Top insights : {top_region}, {top_categ}, {nb_vip:,} VIP")