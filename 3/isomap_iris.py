import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import Isomap, trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph

from iris_visualization import load_data, COLORS
from pca_iris import pca_iris


def isomap_iris(X, n_neighbors=3):
    """Isomap: k-nearest-neighbour graph -> geodesic distances -> 2-D MDS."""
    return Isomap(n_neighbors=n_neighbors, n_components=2).fit_transform(X)


def graph_components(X, n_neighbors=3):
    """Number of connected components of the k-nearest-neighbour graph."""
    graph = kneighbors_graph(X, n_neighbors)
    return connected_components(graph, directed=False)


def embedding_scores(X, Y, y):
    """Compression and classification criteria for a 2-D embedding Y of X."""
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    return {
        "distance correlation": pearsonr(pdist(X), pdist(Y))[0],
        "trustworthiness": trustworthiness(X, Y, n_neighbors=5),
        "5-NN accuracy": cross_val_score(KNeighborsClassifier(5), Y, y, cv=cv).mean(),
        "LDA accuracy": cross_val_score(LinearDiscriminantAnalysis(), Y, y, cv=cv).mean(),
        "silhouette": silhouette_score(Y, y),
    }


def plot_embeddings(Y_pca, Y_iso, y, classes):
    """PCA (left) and Isomap with 3 nearest neighbours (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, Y, title in ((axes[0], Y_pca, "PCA (first two PCs)"),
                         (axes[1], Y_iso, "Isomap (3 nearest neighbours)")):
        for c in range(3):
            ax.scatter(Y[y == c, 0], Y[y == c, 1], s=22, color=COLORS[c],
                       label=classes[c])
        ax.set_title(title)
        ax.set_xlabel("component 1")
        ax.set_ylabel("component 2")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"figure.dpi": 150, "font.size": 11})
    X, y, classes, features = load_data()

    n_comp, labels = graph_components(X, 3)
    print("connected components of the 3-NN graph:", n_comp, np.bincount(labels))

    Y_pca = pca_iris(X).transform(X)[:, :2]
    Y_iso = isomap_iris(X, 3)
    for name, Y in (("PCA", Y_pca), ("Isomap", Y_iso)):
        print(name, {k: round(v, 4) for k, v in embedding_scores(X, Y, y).items()})

    plot_embeddings(Y_pca, Y_iso, y, classes).savefig("media/isomap_vs_pca.png")
