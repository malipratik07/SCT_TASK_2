import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load dataset from GitHub URL
url = "https://raw.githubusercontent.com/Sivabarani/mall-customer-segment-dataset/main/Mall_Customers.csv"
df = pd.read_csv(url)

# Basic overview
print(df.head())
print(df.info())

# Rename 'Genre' to 'Gender' for consistency
df.rename(columns={'Genre': 'Gender'}, inplace=True)

# Drop 'CustomerID' as it's not useful for clustering
df.drop('CustomerID', axis=1, inplace=True)

# Encode Gender (Male = 1, Female = 0)
df['Gender'] = LabelEncoder().fit_transform(df['Gender'])

# Select features for clustering
features = ['Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features]

# Scale features for K-Means
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method to determine optimal k
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot the elbow
plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method For Optimal k")
plt.xlabel("Number of clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.show()

# Fit KMeans with chosen k (let's assume 5 from elbow)
k = 5
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Silhouette Score (optional for validation)
score = silhouette_score(X_scaled, df['Cluster'])
print(f"Silhouette Score: {score:.2f}")

# Visualize clusters (2D: Annual Income vs Spending Score)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)', hue='Cluster', palette='Set2', s=100)
plt.title("Customer Segments (by K-Means)")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(title='Cluster')
plt.grid(True)
plt.show()

# Optional: Cluster-wise summary
cluster_summary = df.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean()
print("\nCluster Summary:\n", cluster_summary)
