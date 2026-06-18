from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def apply_pca(X_scaled, n_components=2):
    """Reduces dataset dimensions using Principal Component Analysis."""
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    return X_pca, pca

def find_optimal_clusters(X_pca, max_k=10):
    """Calculates WCSS (Inertia) and Silhouette Scores for a range of K values."""
    wcss = []
    silhouette_scores = {}
    
    for k in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_pca)
        wcss.append(kmeans.inertia_)
        
        # Silhouette score requires at least 2 clusters
        if k > 1:
            score = silhouette_score(X_pca, kmeans.labels_)
            silhouette_scores[k] = score
            
    return wcss, silhouette_scores

def train_kmeans(X_pca, n_clusters):
    """Fits the final K-Means model to the compressed PCA features."""
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_pca)
    return kmeans, labels