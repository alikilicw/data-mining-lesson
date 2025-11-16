import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

df = pd.read_csv("bank-data.csv", sep=';')

label_encoders = {}
for column in df.columns:
    if df[column].dtype == 'object':
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

inertia = []
for k in range(2, 10):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(scaled_data)
    inertia.append(kmeans.inertia_)

plt.plot(range(2,10), inertia, marker='o')
plt.xlabel('Küme Sayısı (k)')
plt.ylabel('Inertia (Toplam Hata)')
plt.title('Elbow Yöntemi')
plt.show()

kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(scaled_data)

df['cluster'] = clusters

print("\nKüme Merkezleri:")
print(kmeans.cluster_centers_)

print("\nKüme Dağılımı:")
print(df['cluster'].value_counts())
