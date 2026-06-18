import matplotlib.pyplot as plt
import seaborn as sns

def plot_and_save_clusters(X_pca, labels, output_path):
    """Generates a 2D scatter plot of the clusters and saves it."""
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=labels, palette='Set1')
    plt.title("Customer Segments (PCA Space)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.savefig(output_path)
    plt.close()