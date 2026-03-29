import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler

sns.set_theme(style="whitegrid")

df1 = pd.read_csv('ITA105_Lab_3_Sports.csv')
print(df1.describe())

mms = MinMaxScaler()
ss = StandardScaler()

df1_minmax = pd.DataFrame(mms.fit_transform(df1), columns=df1.columns)
df1_zscore = pd.DataFrame(ss.fit_transform(df1), columns=df1.columns)

col_b1 = 'chieu_cao_cm'
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
sns.histplot(df1[col_b1], kde=True, color='gray')
plt.title('Original')

plt.subplot(1, 3, 2)
sns.histplot(df1_minmax[col_b1], kde=True, color='blue')
plt.title('Min-Max Scaling')

plt.subplot(1, 3, 3)
sns.histplot(df1_zscore[col_b1], kde=True, color='green')
plt.title('Z-Score Normalization')
plt.tight_layout()
plt.show()

df2 = pd.read_csv('ITA105_Lab_3_Health.csv')
plt.figure(figsize=(10, 4))
sns.boxplot(data=df2)
plt.show()

df2_minmax = pd.DataFrame(mms.fit_transform(df2), columns=df2.columns)
df2_zscore = pd.DataFrame(ss.fit_transform(df2), columns=df2.columns)

df3 = pd.read_csv('ITA105_Lab_3_Finance.csv')
df3_minmax = pd.DataFrame(mms.fit_transform(df3), columns=df3.columns)
df3_zscore = pd.DataFrame(ss.fit_transform(df3), columns=df3.columns)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.scatterplot(data=df3, x='doanh_thu_musd', y='loi_nhuan_musd', color='red')
plt.title('Before Scaling')

plt.subplot(1, 2, 2)
sns.scatterplot(data=df3_zscore, x='doanh_thu_musd', y='loi_nhuan_musd', color='blue')
plt.title('After Z-Score')
plt.show()

df4 = pd.read_csv('ITA105_Lab_3_Gaming.csv')
df4 = df4[df4['gio_choi'] >= 0] 
df4_zscore = pd.DataFrame(ss.fit_transform(df4), columns=df4.columns)

plt.figure(figsize=(10, 5))
sns.histplot(df4['diem_tich_luy'], color='orange', label='Original', kde=True, alpha=0.5)
sns.histplot(df4_zscore['diem_tich_luy'], color='purple', label='Z-Score', kde=True, alpha=0.5)
plt.legend()
plt.show()