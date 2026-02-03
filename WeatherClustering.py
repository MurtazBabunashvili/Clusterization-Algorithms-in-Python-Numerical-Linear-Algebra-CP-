import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

np.random.seed(42)


# K-Means Implementation
class KMeans:
    def __init__(self, n_clusters=4, max_iter=100):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.centroids = None
        self.labels = None

    def fit(self, X):
        # Randomly initialize centroids
        idx = np.random.choice(len(X), self.n_clusters, replace=False)
        self.centroids = X[idx].copy()

        for _ in range(self.max_iter):
            # Assign points to nearest centroid (L2 distance)
            distances = np.sqrt(((X[:, np.newaxis] - self.centroids) ** 2).sum(axis=2))
            self.labels = np.argmin(distances, axis=1)

            # Update centroids
            new_centroids = np.array([X[self.labels == k].mean(axis=0)
                                      for k in range(self.n_clusters)])

            # Check convergence
            if np.allclose(self.centroids, new_centroids):
                break
            self.centroids = new_centroids

        return self


# DBSCAN Implementation
class DBSCAN:
    def __init__(self, eps=6, min_samples=2):
        self.eps = eps
        self.min_samples = min_samples
        self.labels = None

    def fit(self, X):
        n = len(X)
        self.labels = np.full(n, -1)  # -1 means noise
        cluster_id = 0

        for i in range(n):
            if self.labels[i] != -1:
                continue

            # Find neighbors (L1/Manhattan distance)
            distances = np.abs(X - X[i]).sum(axis=1)
            neighbors = np.where(distances <= self.eps)[0]

            if len(neighbors) < self.min_samples:
                continue  # Mark as noise

            # Start new cluster
            self.labels[i] = cluster_id
            seed_set = list(neighbors)

            while seed_set:
                j = seed_set.pop(0)
                if self.labels[j] == -1:
                    self.labels[j] = cluster_id
                if self.labels[j] != -1:
                    continue

                self.labels[j] = cluster_id
                distances = np.abs(X - X[j]).sum(axis=1)
                new_neighbors = np.where(distances <= self.eps)[0]

                if len(new_neighbors) >= self.min_samples:
                    seed_set.extend(new_neighbors)

            cluster_id += 1

        return self


# Generate Georgia climate data
def generate_georgia_data():
    regions = []
    names = []

    # Tbilisi (Continental)
    for i in range(3):
        matrix = np.array([
            [2, 10, 24, 13], [70, 65, 55, 68], [20, 45, 40, 35], [3, 4, 3, 3]
        ]) + np.random.randn(4, 4) * 1.5
        regions.append(matrix)
        names.append(f"Tbilisi_{i + 1}")

    # Batumi (Subtropical)
    for i in range(3):
        matrix = np.array([
            [8, 13, 23, 16], [80, 78, 75, 82], [150, 120, 100, 140], [4, 3, 3, 4]
        ]) + np.random.randn(4, 4) * 2
        regions.append(matrix)
        names.append(f"Batumi_{i + 1}")

    # Stepantsminda
    for i in range(3):
        matrix = np.array([
            [-8, 3, 15, 5], [75, 70, 60, 72], [30, 50, 70, 45], [5, 5, 4, 5]
        ]) + np.random.randn(4, 4) * 2
        regions.append(matrix)
        names.append(f"Stepantsminda_{i + 1}")

    # Kakheti
    for i in range(3):
        matrix = np.array([
            [0, 12, 26, 14], [65, 55, 45, 60], [15, 35, 25, 20], [4, 4, 3, 3]
        ]) + np.random.randn(4, 4) * 1.5
        regions.append(matrix)
        names.append(f"Kakheti_{i + 1}")

    return np.array(regions), names


# Generate data
regions, names = generate_georgia_data()
X = regions.reshape(len(regions), -1)
X_scaled = StandardScaler().fit_transform(X)

# Apply clustering
kmeans = KMeans(n_clusters=4).fit(X_scaled)
dbscan = DBSCAN(eps=6, min_samples=2).fit(X_scaled)

print(f"K-Means found {len(set(kmeans.labels))} clusters")
print(f"DBSCAN found {len(set(dbscan.labels)) - (1 if -1 in dbscan.labels else 0)} clusters")

# Visualize
fig = plt.figure(figsize=(16, 10))

# K-Means scatter
ax1 = plt.subplot(2, 3, 1)
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
for i, name in enumerate(names):
    ax1.scatter(i, kmeans.labels[i], c=colors[kmeans.labels[i]],
                s=200, edgecolors='black', linewidths=2)
    ax1.text(i, kmeans.labels[i] + 0.15, name.split('_')[0],
             ha='center', fontsize=8, rotation=45)
ax1.set_title('K-Means (L2 norm) - 4 clusters', fontweight='bold', fontsize=12)
ax1.set_xlabel('Region')
ax1.set_ylabel('Cluster')
ax1.grid(True, alpha=0.3)

# DBSCAN scatter
ax2 = plt.subplot(2, 3, 2)
unique = set(dbscan.labels)
colors_db = plt.cm.Spectral(np.linspace(0, 1, len(unique)))
for i, name in enumerate(names):
    color = 'gray' if dbscan.labels[i] == -1 else colors_db[dbscan.labels[i]]
    ax2.scatter(i, dbscan.labels[i], c=[color], s=200,
                edgecolors='black', linewidths=2)
    ax2.text(i, dbscan.labels[i] + 0.15, name.split('_')[0],
             ha='center', fontsize=8, rotation=45)
ax2.set_title(f'DBSCAN (L1 norm) - {len(unique) - (1 if -1 in unique else 0)} clusters',
              fontweight='bold', fontsize=12)
ax2.set_xlabel('Region')
ax2.set_ylabel('Cluster')
ax2.grid(True, alpha=0.3)

# Heatmaps for K-Means clusters
seasons = ['Win', 'Spr', 'Sum', 'Aut']
metrics = ['Temp°C', 'Humid%', 'Rain mm', 'Wind m/s']

for cluster_id in range(4):
    ax = plt.subplot(2, 3, cluster_id + 3)
    cluster_data = regions[kmeans.labels == cluster_id]

    if len(cluster_data) > 0:
        mean_matrix = np.mean(cluster_data, axis=0)
        sns.heatmap(mean_matrix, annot=True, fmt='.1f', cmap='RdYlBu_r',
                    ax=ax, cbar=False, xticklabels=seasons,
                    yticklabels=metrics, linewidths=1, linecolor='white')
        ax.set_title(f'Cluster {cluster_id} ({len(cluster_data)} regions)',
                     fontweight='bold')

plt.tight_layout()
plt.savefig('georgia_climate_clusters.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: georgia_climate_clusters.png")
plt.show()