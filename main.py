# main.py
import os
from src.preprocessing import load_and_clean_data, preprocess_features
from src.clustering import apply_pca, train_kmeans
from src.visualization import plot_and_save_clusters

def main():
    print("🚀 Starting Customer Segmentation Pipeline...")
    
    # 1. Define data and output paths
    data_path = "data/customers.csv"
    output_plot_path = "outputs/clusters.png"
    
    # Ensure outputs directory exists
    os.makedirs("outputs", exist_ok=True)
    
    # 2. Load and Clean Data
    print("📦 Loading and cleaning data...")
    df = load_and_clean_data(data_path)
    
    # 3. Preprocess and Scale Features
    print("⚖️ Preprocessing and scaling features...")
    X_scaled, scaler = preprocess_features(df, id_column="CustomerID")
    
    # 4. Dimensionality Reduction (PCA)
    print("📉 Applying PCA...")
    X_pca, pca = apply_pca(X_scaled, n_components=2)
    
    # 5. Train K-Means (Using 5 clusters as our baseline)
    print("🤖 Training K-Means model...")
    kmeans, labels = train_kmeans(X_pca, n_clusters=5)
    
    # Add cluster tags back to original data
    df['Cluster'] = labels
    
    # 6. Visualize and Save Results
    print("📊 Generating cluster visualizations...")
    plot_and_save_clusters(X_pca, labels, output_plot_path)
    
    # 7. Display Profile Summary in Terminal
    print("\n🔍 --- Customer Segment Profiles (Averages) ---")
    cluster_summary = df.groupby("Cluster").mean(numeric_only=True)
    print(cluster_summary)
    
    print(f"\n✅ Pipeline complete! Cluster plot saved to '{output_plot_path}'")

if __name__ == "__main__":
    main()