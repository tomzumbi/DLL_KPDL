import sys
import os
import yaml

# =========================
# FIX IMPORT PATH (src)
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

# =========================
# IMPORT MODULE
# =========================
from src.data.loader import load_data
from src.data.cleaner import clean_data
from src.features.builder import build_rfm
from src.mining.association import create_basket, run_association
from src.mining.clustering import run_kmeans
from src.models.supervised import train_model
from src.evaluation.metrics import evaluate_model
from src.evaluation.report import print_top_rules
from src.visualization.plots import plot_clusters


def main():
    print("=== START PIPELINE ===")

    # =========================
    # LOAD CONFIG (fix path)
    # =========================
    config_path = os.path.join(BASE_DIR, "configs", "params.yaml")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    print("Loaded config")

    # =========================
    # LOAD DATA
    # =========================
    data_path = os.path.join(BASE_DIR, config['data']['raw_path'])

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data not found: {data_path}")

    df = load_data(data_path)
    df = clean_data(df)

    print("Data shape:", df.shape)

    # =========================
    # 1. ASSOCIATION RULES
    # =========================
    print("\n=== ASSOCIATION RULES ===")

    basket = create_basket(df)

    rules = run_association(
        basket,
        config['association']['min_support'],
        config['association']['min_confidence']
    )

    print_top_rules(rules)

    # =========================
    # 2. CLUSTERING
    # =========================
    print("\n=== CLUSTERING ===")

    rfm = build_rfm(df)
    rfm, model_kmeans = run_kmeans(rfm, config['clustering']['n_clusters'])

    print("Cluster counts:")
    print(rfm['Cluster'].value_counts())

    plot_clusters(rfm)

    # =========================
    # 3. CLASSIFICATION
    # =========================
    print("\n=== CLASSIFICATION ===")

    X = rfm[['Recency', 'Frequency', 'Monetary']]
    y = rfm['Cluster']

    model, X_test, y_test = train_model(
        X, y, config['model']['test_size']
    )

    report = evaluate_model(model, X_test, y_test)
    print("\nClassification Report:\n", report)

    print("\n=== DONE ===")


if __name__ == "__main__":
    main()