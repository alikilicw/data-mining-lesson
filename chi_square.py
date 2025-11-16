import pandas as pd
from scipy.stats import chi2_contingency

df = pd.read_csv('bank-data.csv', sep = ';')


bins = [0, 30, 40, 50, 60, 100]
labels = ['18-30', '31-40', '41-50', '51-60', '61+']
df['age_category'] = pd.cut(df['age'], bins=bins, labels=labels, right=False)

df['y_binary'] = df['y'].apply(lambda x: 1 if x == 'yes' else 0)

print(df['y_binary'])

contingency_table = pd.crosstab(df['age_category'], df['y'])

chi2, p, dof, expected = chi2_contingency(contingency_table)

print(f"Chi2 Değeri: {chi2}")
print(f"P Değeri: {p}")
print(f"Serbestlik Derecesi (dof): {dof}")
print(f"Beklenen Frekanslar: \n{expected}")