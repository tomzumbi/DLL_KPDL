import matplotlib.pyplot as plt
import seaborn as sns

def plot_clusters(rfm):
    sns.scatterplot(
        x=rfm['Recency'],
        y=rfm['Monetary'],
        hue=rfm['Cluster']
    )
    plt.title("Customer Clusters")
    plt.show()