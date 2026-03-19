from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def run_kmeans(rfm, k):
    print("Running KMeans...")

    scaler = StandardScaler()
    X = scaler.fit_transform(rfm)

    model = KMeans(n_clusters=k, random_state=42)
    labels = model.fit_predict(X)

    rfm['Cluster'] = labels
    return rfm, model