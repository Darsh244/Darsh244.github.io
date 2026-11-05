import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from ucimlrepo import fetch_ucirepo
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

COLORS = ["tab:blue", "tab:orange", "tab:green"]


def load_data():
    """Iris data: 150 samples, 4 features (cm), 3 classes of 50 samples each."""
    iris = fetch_ucirepo(id=53)

    X = iris.data.features.to_numpy()
    y = iris.data.targets.to_numpy().ravel()

    classes = ["setosa", "versicolor", "virginica"]
    
    features = ["sepal length", "sepal width", "petal length", "petal width"]

    y = np.unique(y, return_inverse=True)[1]

    return X, y, classes, features


def plot_1d(X, y, classes, features):
    """Marginalize onto one feature at a time: one histogram per feature."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for j, ax in enumerate(axes.ravel()):
        bins = np.linspace(X[:, j].min(), X[:, j].max(), 25)
        for c in range(3):
            ax.hist(X[y == c, j], bins=bins, alpha=0.65, color=COLORS[c],
                    label=classes[c])
        ax.set_xlabel(f"{features[j]} (cm)")
        ax.set_ylabel("count")
    axes[0, 0].legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_2d(X, y, classes, features, pairs=((0, 1), (2, 3))):
    """Marginalize onto two features: scatter plots of the chosen pairs."""
    fig, axes = plt.subplots(1, len(pairs), figsize=(11, 4.6))
    for ax, (i, j) in zip(axes, pairs):
        for c in range(3):
            ax.scatter(X[y == c, i], X[y == c, j], s=22, color=COLORS[c],
                       label=classes[c])
        ax.set_xlabel(f"{features[i]} (cm)")
        ax.set_ylabel(f"{features[j]} (cm)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_3d(X, y, classes, features, dims=(0, 2, 3)):
    """Marginalize onto three features: a 3-D scatter plot."""
    fig = plt.figure(figsize=(7, 5.5))
    ax = fig.add_subplot(projection="3d")
    for c in range(3):
        ax.scatter(*[X[y == c, d] for d in dims], s=22, color=COLORS[c],
                   label=classes[c])
    ax.set_xlabel(f"{features[dims[0]]} (cm)")
    ax.set_ylabel(f"{features[dims[1]]} (cm)")
    ax.set_zlabel(f"{features[dims[2]]} (cm)")
    ax.legend(fontsize=9)
    ax.view_init(elev=18, azim=-60)
    fig.tight_layout()
    return fig


def count_errors(X, y, dims):
    """Samples misclassified by a linear classifier fitted on the chosen features."""
    model = LinearDiscriminantAnalysis().fit(X[:, dims], y)
    return int((model.predict(X[:, dims]) != y).sum())


if __name__ == "__main__":
    plt.rcParams.update({"figure.dpi": 150, "font.size": 11})
    X, y, classes, features = load_data()

    for j, f in enumerate(features):
        print(f, [(X[y == c, j].min(), X[y == c, j].max()) for c in range(3)])

    for j in (2, 3):
        lo = X[y == 2, j].min()
        hi = X[y == 1, j].max()
        n1 = ((X[y == 1, j] >= lo) & (X[y == 1, j] <= hi)).sum()
        n2 = ((X[y == 2, j] >= lo) & (X[y == 2, j] <= hi)).sum()
        print(features[j], f"overlap [{lo}, {hi}]:", n1, "versicolor,", n2, "virginica")

    for dims in ([0], [1], [2], [3], [0, 1], [2, 3], [0, 2, 3]):
        print([features[d] for d in dims], count_errors(X, y, dims))

    plot_1d(X, y, classes, features).savefig("media/iris_1d.png")
    plot_2d(X, y, classes, features).savefig("media/iris_2d.png")
    plot_3d(X, y, classes, features).savefig("media/iris_3d.png")