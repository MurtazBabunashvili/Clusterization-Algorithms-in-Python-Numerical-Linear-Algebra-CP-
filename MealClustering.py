import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, AffinityPropagation
from sklearn.preprocessing import StandardScaler

class KMeans:
    def __init__(self, k=5, max_iters=100, norm='euclidean', random_state=42):
        self.k = k #Number of clusters
        self.max_iters = max_iters #maximum iterations to avoid errors
        self.norm = norm #Norm for example Euclidean, manhattan, infinity norm etc.
        self.random_state = random_state
        self.centroids = None
        self.labels_ = None
        self.cost_history = []

    # This function calculates distance based on norm
    def _compute_distance(self, x1, x2):
        if self.norm == 'euclidean':  # L2 norm
            return np.sqrt(np.sum((x1 - x2) ** 2))
        elif self.norm == 'manhattan':  # L1 norm
            return np.sum(np.abs(x1 - x2))
        elif self.norm == 'chebyshev':  # L∞ norm
            return np.max(np.abs(x1 - x2))
        else:
            raise ValueError(f"Unknown norm: {self.norm}")

    def _compute_cost(self, X, labels, centroids):
        # Compute total within-cluster distance
        cost = 0
        for i, x in enumerate(X):
            cost += self._compute_distance(x, centroids[labels[i]])
        return cost

    def fit(self, X):
        #Fit k-means to data X
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape

        # Initialize centroids randomly from given data
        random_indices = np.random.choice(n_samples, self.k, replace=False)
        self.centroids = X[random_indices].copy()

        for iteration in range(self.max_iters):
            #Assign each point to nearest centroid
            labels = np.zeros(n_samples, dtype=int)
            for i, x in enumerate(X):
                distances = [self._compute_distance(x, centroid)
                             for centroid in self.centroids]
                labels[i] = np.argmin(distances)

            # Compute new centroids (update)
            new_centroids = np.zeros((self.k, n_features))
            for j in range(self.k):
                cluster_points = X[labels == j]
                if len(cluster_points) > 0:
                    new_centroids[j] = cluster_points.mean(axis=0)
                else:
                    # If cluster is empty, reinitialize randomly
                    new_centroids[j] = X[np.random.choice(n_samples)]

            # Compute cost
            cost = self._compute_cost(X, labels, new_centroids)
            self.cost_history.append(cost)

            # Check convergence (if data remains same)
            if np.allclose(self.centroids, new_centroids, rtol=1e-6):
                print(f"Converged at iteration {iteration}")
                break

            self.centroids = new_centroids

        self.labels_ = labels
        return self

    def predict(self, X):
        """Predict cluster labels for new data"""
        labels = np.zeros(len(X), dtype=int)
        for i, x in enumerate(X):
            distances = [self._compute_distance(x, centroid)
                         for centroid in self.centroids]
            labels[i] = np.argmin(distances)
        return labels


"""This section is about data! I initialized some test data in order to use them while testing."""
meals_data = {
    'meal': [
        # This cluster is for people who don't have time to make any food / are living financially
        'Doshiraki', 'Egg', 'Salt sticks', 'Sausage',
        'Lobiani', 'Khachapuri', 'Potato',

        # Cluster for students who love preparing their own meals
        'Chakhokhbili', 'Ostri', 'Elarji',
        'Pelamushi', 'Satsivi', 'Lobio',

        # This cluster is for people who enrolled in university to go to the gym and instead of calculating subject points, they calculate protein intake
        'Eggs (3)', 'Tuna Salad', 'Greek Yogurt',
        'Protein Smoothie', 'Egg Fried Rice', 'Chicken Breast',
        'Beef', 'Omelette',

        # Weekend Treat cluster (Next time I will not cheat meal)
        'Hamburger', 'Pizza', 'Steak',
        'Shawarma', 'BBQ', 'Sushi',

        # Cluster for people who know cheap but good meals
        'Oats', 'Mchadi and Sulguni', 'Canned Soup and Bread',
        'Pelamushi', 'Matsoni with bread', 'Lobiani',

        # Healthy meals cluster
        'Matsoni with Oats', 'Honey and Nuts', 'Rice and Beans', 'Fresh fruit and nuts',
        'Pear/Apple', 'Elarji'
    ],

    'cost_per_serving': [
        # Prices for foods of broke students
        1.1, 0.4, 1.5, 2.00, 1.5, 2, 1.00,
        # Prices for long time preparation meals
        3.5, 4.0, 3.0, 2.5, 5.0, 3.0,
        # Protein oriented student
        1.2, 2.5, 1.0, 1.8, 2.2, 3.0, 3.5, 1.5,
        # One last time student
        4.0, 5.5, 7.0, 4.5, 6.0, 8.0,
        # Cheap + good meal
        0.8, 1.5, 2.0, 1.2, 1.0, 1.8,
        # Healthy Budget
        1.2, 1.5, 1.0, 1.3, 0.7, 1.8
    ],

    'prep_time_min': [
        # Broke & Busy
        5.0, 6.0, 1.0, 8.0, 20.0, 25.0, 15.0,
        # Meal Preparation
        40.0, 35.0, 25.0, 20.0, 50.0, 30.0,
        # Protein Bro
        6.0, 10.0, 2.0, 5.0, 15.0, 20.0, 25.0, 7.0,
        # Weekend Treat
        10.0, 20.0, 25.0, 12.0, 30.0, 25.0,
        # Cheap + delicious combo
        5.0, 15.0, 10.0, 20.0, 5.0, 20.0,
        # Healthy Budget
        7.0, 5.0, 20.0, 5.0, 3.0, 25.0
    ],

    'calories': [
        # Broke & Busy
        400.0, 210.0, 150.0, 320.0, 450.0, 550.0, 250.0,
        # Meal Preparation
        380.0, 420.0, 350.0, 300.0, 600.0, 330.0,
        # Protein Bro
        210.0, 280.0, 150.0, 250.0, 400.0, 350.0, 500.0, 220.0,
        # Weekend Treat
        700.0, 850.0, 650.0, 600.0, 750.0, 500.0,
        # Cheap but good meals
        250.0, 400.0, 300.0, 200.0, 280.0, 450.0,
        # Healthy meals
        220.0, 300.0, 330.0, 250.0, 100.0, 350.0
    ],

    'protein_g': [
        # Broke & Busy
        8, 13, 3, 10, 14, 18, 5,
        # Meal Prep
        25, 30, 20, 8, 28, 15,
        # Protein bro
        18, 25, 10, 20, 16, 32, 40, 22,
        # Weekend Treat (cheat meals)
        25, 22, 45, 28, 35, 30,
        # cheap + good meals
        9, 16, 12, 6, 10, 14,
        # Healthy meals
        12, 8, 15, 9, 1, 18
    ],

    'shelf_life_days': [
        # Broke & Busy
        180, 14, 7, 5, 365, 30, 90,

        # Meal Prep King
        5, 14, 3, 5, 5, 2,

        # Protein Bro
        14, 3, 7, 5, 7, 3, 7, 14,

        # Weekend Treat
        3, 5, 2, 3, 2, 3,

        # Cheap but Good Meals
        60, 180, 365, 3, 7, 7,

        # Healthy Budget
        90, 7, 90, 5, 90, 3
    ],

    'satisfaction_score': [
        # Broke & Busy
        5, 4, 6, 7, 6, 3, 7,

        # Meal Prep King
        8, 7, 9, 8, 9, 8,

        # Protein Bro
        6, 6, 7, 7, 7, 7, 5, 7,

        # Weekend Treat
        9, 10, 10, 9, 10, 9,

        # Cheap but Good Meals
        6, 6, 5, 7, 6, 7,

        # Healthy Budget
        7, 8, 6, 7, 8, 7
    ],

}

df = pd.DataFrame(meals_data)

# Extract numeric features for clustering (excluding 'meal' column)
X = df[['cost_per_serving', 'prep_time_min', 'calories',
        'protein_g', 'shelf_life_days', 'satisfaction_score']].values

# Scale all features to similar range
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#Clustering with different norms

print("ALGORITHM 1: K-MEANS (FROM SCRATCH) - Euclidean Norm (L2)")

kmeans_l2 = KMeans(k=5, norm='euclidean', random_state=42)
kmeans_l2.fit(X_scaled)
df['kmeans_l2_cluster'] = kmeans_l2.labels_

print(f"\nClusters found: {len(np.unique(kmeans_l2.labels_))}")
print(f"Final cost: {kmeans_l2.cost_history[-1]:.2f}")

print("\n" + "=" * 70)
print("ALGORITHM 2: DBSCAN - Manhattan Norm (L1)")
print("=" * 70)

# DBSCAN with Manhattan distance

dbscan = DBSCAN(eps=2.0, min_samples=3, metric='manhattan')
df['dbscan_cluster'] = dbscan.fit_predict(X_scaled)

n_clusters_dbscan = len(set(df['dbscan_cluster'])) - (1 if -1 in df['dbscan_cluster'] else 0)
n_noise = list(df['dbscan_cluster']).count(-1)
print(f"\nClusters found: {n_clusters_dbscan}")
print(f"Noise points: {n_noise}")

print("\n" + "=" * 70)
print("ALGORITHM 3: AFFINITY PROPAGATION - Chebyshev Norm (L∞)")
print("=" * 70)

# Compute similarity matrix using Chebyshev distance (L∞)
n_samples = X_scaled.shape[0]
similarity_matrix = np.zeros((n_samples, n_samples))

for i in range(n_samples):
    for j in range(n_samples):
        if i != j:
            # Negative Chebyshev distance as similarity
            similarity_matrix[i, j] = -np.max(np.abs(X_scaled[i] - X_scaled[j]))

# Set preference (diagonal) to median similarity
preference = np.median(similarity_matrix)
for i in range(n_samples):
    similarity_matrix[i, i] = preference

ap = AffinityPropagation(affinity='precomputed', random_state=42, max_iter=500)
df['ap_cluster'] = ap.fit_predict(similarity_matrix)

n_clusters_ap = len(set(df['ap_cluster']))
print(f"\nClusters found: {n_clusters_ap}")
print(f"Exemplars: {len(ap.cluster_centers_indices_)}")

# PART 4: ANALYSIS & COMPARISON


print("\n" + "-" * 70)
print("CLUSTER ANALYSIS - K-MEANS (L2 Norm)")

for cluster_id in sorted(df['kmeans_l2_cluster'].unique()):
    cluster_meals = df[df['kmeans_l2_cluster'] == cluster_id]
    print(f"\n--- CLUSTER {cluster_id} ({len(cluster_meals)} meals) ---")
    print("Meals:", ", ".join(cluster_meals['meal'].values[:5]))
    if len(cluster_meals) > 5:
        print(f"       ... and {len(cluster_meals) - 5} more")
    print(f"Avg Cost: GEL{cluster_meals['cost_per_serving'].mean():.2f}")
    print(f"Avg Prep Time: {cluster_meals['prep_time_min'].mean():.1f} min")
    print(f"Avg Protein: {cluster_meals['protein_g'].mean():.1f}g")
    print(f"Avg Satisfaction: {cluster_meals['satisfaction_score'].mean():.1f}/10")

print("\n" + "=" * 70)
print("COMPARISON TABLE")
print("=" * 70)

comparison_data = []
for cluster_id in sorted(df['kmeans_l2_cluster'].unique()):
    cluster_meals = df[df['kmeans_l2_cluster'] == cluster_id]
    comparison_data.append({
        'Cluster': f'C{cluster_id}',
        'Size': len(cluster_meals),
        'Avg Cost (GEL)': f"{cluster_meals['cost_per_serving'].mean():.2f}",
        'Avg Time (min)': f"{cluster_meals['prep_time_min'].mean():.0f}",
        'Avg Protein (g)': f"{cluster_meals['protein_g'].mean():.0f}",
        'Satisfaction': f"{cluster_meals['satisfaction_score'].mean():.1f}/10"
    })

comparison_df = pd.DataFrame(comparison_data)
print("\n" + comparison_df.to_string(index=False))

print("\n" + "=" * 70)
print("ALGORITHM COMPARISON")
print("=" * 70)

algo_comparison = pd.DataFrame({
    'Algorithm': ['K-Means (L2)', 'DBSCAN (L1)', 'Affinity Prop (L∞)'],
    'Norm Used': ['Euclidean', 'Manhattan', 'Chebyshev'],
    'Clusters Found': [
        len(np.unique(kmeans_l2.labels_)),
        n_clusters_dbscan,
        n_clusters_ap
    ],
    'Noise Points': [0, n_noise, 0],
    'Requires k?': ['Yes', 'No', 'No']
})

print("\n" + algo_comparison.to_string(index=False))

#Visual output (saved as png)
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Student Budget Meal Clustering - Comparison', fontsize=16, fontweight='bold')

# Cost vs Prep Time
axes[0, 0].scatter(df['cost_per_serving'], df['prep_time_min'],
                   c=df['kmeans_l2_cluster'], cmap='viridis', s=100, alpha=0.7)
axes[0, 0].set_xlabel('Cost per Serving (GEL)', fontweight='bold')
axes[0, 0].set_ylabel('Prep Time (min)', fontweight='bold')
axes[0, 0].set_title('K-Means (L2): Cost vs Time')
axes[0, 0].grid(True, alpha=0.3)

# Protein vs Calories
axes[0, 1].scatter(df['protein_g'], df['calories'],
                   c=df['kmeans_l2_cluster'], cmap='viridis', s=100, alpha=0.7)
axes[0, 1].set_xlabel('Protein (g)', fontweight='bold')
axes[0, 1].set_ylabel('Calories', fontweight='bold')
axes[0, 1].set_title('K-Means (L2): Protein vs Calories')
axes[0, 1].grid(True, alpha=0.3)

# Satisfaction vs Cost
axes[0, 2].scatter(df['cost_per_serving'], df['satisfaction_score'],
                   c=df['kmeans_l2_cluster'], cmap='viridis', s=100, alpha=0.7)
axes[0, 2].set_xlabel('Cost per Serving (GEL)', fontweight='bold')
axes[0, 2].set_ylabel('Satisfaction Score', fontweight='bold')
axes[0, 2].set_title('K-Means (L2): Cost vs Satisfaction')
axes[0, 2].grid(True, alpha=0.3)

# DBSCAN Results
axes[1, 0].scatter(df['cost_per_serving'], df['prep_time_min'],
                   c=df['dbscan_cluster'], cmap='tab10', s=100, alpha=0.7)
axes[1, 0].set_xlabel('Cost per Serving (GEL)', fontweight='bold')
axes[1, 0].set_ylabel('Prep Time (min)', fontweight='bold')
axes[1, 0].set_title(f'DBSCAN (L1): {n_clusters_dbscan} clusters, {n_noise} noise')
axes[1, 0].grid(True, alpha=0.3)

# Affinity Propagation Results
axes[1, 1].scatter(df['cost_per_serving'], df['prep_time_min'],
                   c=df['ap_cluster'], cmap='tab10', s=100, alpha=0.7)
axes[1, 1].set_xlabel('Cost per Serving (GEL)', fontweight='bold')
axes[1, 1].set_ylabel('Prep Time (min)', fontweight='bold')
axes[1, 1].set_title(f'Affinity Prop (L∞): {n_clusters_ap} clusters')
axes[1, 1].grid(True, alpha=0.3)

# K-means convergence
axes[1, 2].plot(kmeans_l2.cost_history, linewidth=2, color='darkblue')
axes[1, 2].set_xlabel('Iteration', fontweight='bold')
axes[1, 2].set_ylabel('Cost Function', fontweight='bold')
axes[1, 2].set_title('K-Means Convergence (L2 norm)')
axes[1, 2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('meal_clustering_results.png', dpi=300, bbox_inches='tight')

# PART 6: MEAL RECOMMENDATIONS

print("\n" + "-" * 70)
print("💡 PRACTICAL MEAL RECOMMENDATIONS")

# Find best meals in each category
print("\n🏆 BEST BUDGET MEALS (Cost < 2 GEL, Satisfaction > 6):")
budget_meals = df[(df['cost_per_serving'] < 2) & (df['satisfaction_score'] > 6)]
for _, meal in budget_meals.iterrows():
    print(f"  • {meal['meal']}: GEL{meal['cost_per_serving']:.2f}, "
          f"{meal['prep_time_min']}min, {meal['satisfaction_score']}/10")

print("\n⚡ QUICK & NUTRITIOUS (< 15min, Protein > 15g):")
quick_meals = df[(df['prep_time_min'] < 15) & (df['protein_g'] > 15)]
for _, meal in quick_meals.iterrows():
    print(f"  • {meal['meal']}: {meal['prep_time_min']}min, "
          f"{meal['protein_g']}g protein, GEL{meal['cost_per_serving']:.2f}")

print("\n💪 HIGH PROTEIN OPTIONS (Protein > 30g):")
protein_meals = df[df['protein_g'] > 30].sort_values('cost_per_serving')
for _, meal in protein_meals.iterrows():
    print(f"  • {meal['meal']}: {meal['protein_g']}g protein, "
          f"GEL{meal['cost_per_serving']:.2f}, {meal['prep_time_min']}min")