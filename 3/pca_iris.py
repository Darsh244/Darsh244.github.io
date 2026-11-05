import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D 
from sklearn.decomposition import PCA

from iris_visualization import load_data, COLORS


def pca_iris(X):
    """PCA of the Iris data. Rows of components_ are the PCs phi_i^T, and
    transform(X) = (X - mu) A^T gives the coordinates along the PCs."""
    return PCA(n_components=4).fit(X)


def plot_pc_1d(Y, y, classes):
    """Marginalize onto the first PC."""
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for c in range(3):
        ax.scatter(Y[y == c, 0], np.full((y == c).sum(), c), s=22,
                   color=COLORS[c], label=classes[c])
    ax.set_yticks([])
    ax.set_xlabel("PC1")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_pc_2d(Y, y, classes):
    """Marginalize onto the first two PCs."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in range(3):
        ax.scatter(Y[y == c, 0], Y[y == c, 1], s=22, color=COLORS[c],
                   label=classes[c])
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_pc_3d(Y, y, classes):
    """Marginalize onto the first three PCs."""
    fig = plt.figure(figsize=(7, 5.5))
    ax = fig.add_subplot(projection="3d")
    for c in range(3):
        ax.scatter(Y[y == c, 0], Y[y == c, 1], Y[y == c, 2], s=22,
                   color=COLORS[c], label=classes[c])
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.legend(fontsize=9)
    ax.view_init(elev=18, azim=-60)
    fig.tight_layout()
    return fig


def variance_explained(X, pca):
    """Fraction of the variance explained by the first k PCs (k = 1..4),
    from the eigenvalues and from the Frobenius norm of the residual."""
    Xc = (X - X.mean(axis=0)).T                  
    lam = pca.explained_variance_                
    ratio = lam / lam.sum()
    frob = []
    for k in range(1, 5):
        A = pca.components_[:k]                  
        Xk = A.T @ (A @ Xc)                      
        frob.append(1 - np.linalg.norm(Xc - Xk) ** 2 / np.linalg.norm(Xc) ** 2)
    return ratio, np.cumsum(ratio), np.array(frob)


if __name__ == "__main__":
    plt.rcParams.update({"figure.dpi": 150, "font.size": 11})
    X, y, classes, features = load_data()

    pca = pca_iris(X)
    Y = pca.transform(X)
    print("mean", np.round(pca.mean_, 4))
    print("eigenvalues", np.round(pca.explained_variance_, 4))
    print("PCs (one per row)\n", np.round(pca.components_, 4))

    plot_pc_1d(Y, y, classes).savefig("media/pca_1d.png")
    plot_pc_2d(Y, y, classes).savefig("media/pca_2d.png")
    plot_pc_3d(Y, y, classes).savefig("media/pca_3d.png")

    ratio, cum, frob = variance_explained(X, pca)
    print("fraction of variance", np.round(ratio, 4))
    print("cumulative (eigenvalues)", np.round(cum, 4))
    print("cumulative (Frobenius)  ", np.round(frob, 4))
    print("PCs needed for 50%:", int(np.argmax(cum >= 0.5)) + 1)
