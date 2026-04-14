import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
data = pd.read_csv("C:/Users/Surji/Downloads/archive (12)/Mall_Customers.csv")

# Display basic information about the dataset
print("Dataset Information:")
print(data.info())
print("\nFirst 5 rows:")
print(data.head())
print("\nDataset shape:", data.shape)

# Check for missing values
print("\nMissing values:")
print(data.isnull().sum())

# Select features for clustering (Annual Income and Spending Score)
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Determine optimal number of clusters using Elbow Method
wcss = []  # Within-Cluster Sum of Square
silhouette_scores = []
k_range = range(2, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)
    
    # Calculate silhouette score
    if k > 1:  # Silhouette score requires at least 2 clusters
        silhouette_avg = silhouette_score(X_scaled, kmeans.labels_)
        silhouette_scores.append(silhouette_avg)

# Plot Elbow Method
plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
plt.plot(k_range, wcss, 'bo-')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Within-Cluster Sum of Squares (WCSS)')
plt.title('Elbow Method for Optimal k')
plt.grid(True)

# Plot Silhouette Scores
plt.subplot(1, 2, 2)
plt.plot(range(2, 11), silhouette_scores, 'ro-')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Scores for Different k Values')
plt.grid(True)

plt.tight_layout()
plt.show()

# Based on the elbow method and silhouette scores, choose optimal k
optimal_k = 5  # This is typically the optimal number for this dataset

# Apply K-means with optimal k
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels to the original data
data['Cluster'] = clusters

# Get cluster centers in original scale
cluster_centers = scaler.inverse_transform(kmeans.cluster_centers_)

# Analyze the clusters
print(f"\nCluster Analysis (k={optimal_k}):")
print("=" * 50)

cluster_stats = data.groupby('Cluster').agg({
    'Annual Income (k$)': ['mean', 'std', 'min', 'max'],
    'Spending Score (1-100)': ['mean', 'std', 'min', 'max'],
    'CustomerID': 'count'
}).round(2)

cluster_stats.columns = ['Income_Mean', 'Income_Std', 'Income_Min', 'Income_Max',
                        'Spending_Mean', 'Spending_Std', 'Spending_Min', 'Spending_Max',
                        'Count']
print(cluster_stats)

# Visualize the clusters
plt.figure(figsize=(15, 5))

# Scatter plot with clusters
plt.subplot(1, 2, 1)
colors = ['red', 'blue', 'green', 'cyan', 'magenta', 'orange', 'purple', 'brown', 'pink', 'gray']
for i in range(optimal_k):
    plt.scatter(data[data['Cluster'] == i]['Annual Income (k$)'],
               data[data['Cluster'] == i]['Spending Score (1-100)'],
               s=50, c=colors[i], label=f'Cluster {i}', alpha=0.7)

# Ploted cluster centers
plt.scatter(cluster_centers[:, 0], cluster_centers[:, 1], s=200, c='yellow', 
           marker='X', edgecolors='black', label='Centroids')

plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer Segments - K-means Clustering')
plt.legend()
plt.grid(True)

# Box plot for cluster comparison
plt.subplot(1, 2, 2)
data_melted = pd.melt(data, id_vars=['Cluster'], 
                     value_vars=['Annual Income (k$)', 'Spending Score (1-100)'],
                     var_name='Feature', value_name='Value')

sns.boxplot(x='Cluster', y='Value', hue='Feature', data=data_melted)
plt.title('Distribution of Features Across Clusters')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()

# Interpret the clusters
print("\nCluster Interpretation:")
print("=" * 50)

cluster_descriptions = {
    0: "High Income, Low Spending - Conservative spenders with high income",
    1: "Medium Income, Medium Spending - Average customers",
    2: "Low Income, High Spending - Budget-conscious but frequent shoppers",
    3: "Low Income, Low Spending - Price-sensitive customers",
    4: "High Income, High Spending - Premium customers"
}

for cluster_num in range(optimal_k):
    cluster_data = data[data['Cluster'] == cluster_num]
    print(f"\nCluster {cluster_num} ({len(cluster_data)} customers):")
    print(f"Description: {cluster_descriptions[cluster_num]}")
    print(f"Avg Income: ${cluster_data['Annual Income (k$)'].mean():.2f}k")
    print(f"Avg Spending Score: {cluster_data['Spending Score (1-100)'].mean():.2f}")

# Additional analysis: Age distribution across clusters
plt.figure(figsize=(12, 6))
sns.boxplot(x='Cluster', y='Age', data=data)
plt.title('Age Distribution Across Customer Segments')
plt.grid(True)
plt.show()

# Gender distribution across clusters
gender_cluster = pd.crosstab(data['Cluster'], data['Gender'])
print("\nGender Distribution Across Clusters:")
print(gender_cluster)

# Save the clustered data
data.to_csv('Mall_Customers_Clustered.csv', index=False)
print("\nClustered data saved to 'Mall_Customers_Clustered.csv'")

# Print sample customers from each cluster
print("\nSample customers from each cluster:")
for cluster_num in range(optimal_k):
    sample_customers = data[data['Cluster'] == cluster_num].head(2)
    print(f"\nCluster {cluster_num} samples:")
    print(sample_customers[['CustomerID', 'Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)', 'Cluster']])
