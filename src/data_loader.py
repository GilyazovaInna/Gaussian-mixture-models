import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)
    print(f"[INFO] Папка создана: {DATA_DIR}")

def generate_well_separated(n_samples=300, seed=42):
    """Разделённые кластеры."""
    rng = np.random.default_rng(seed)

    means = np.array([[0, 0], [4, 4], [-4, 4]])
    covs = np.array([
        [[0.4, 0.0], [0.0, 0.4]],
        [[0.4, 0.1], [0.1, 0.5]],
        [[0.5, -0.1], [-0.1, 0.4]]
    ])

    X, y = [], []
    samples_per_cluster = n_samples // 3

    for i in range(3):
        Xi = rng.multivariate_normal(means[i], covs[i], samples_per_cluster)
        yi = np.full(samples_per_cluster, i)
        X.append(Xi)
        y.append(yi)

    X = np.vstack(X)
    y = np.concatenate(y)

    df = pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "label": y})

    out_path = os.path.join(DATA_DIR, "syn_well_separated.csv")
    df.to_csv(out_path, index=False)

    print(f"[OK] Сохранено: {out_path}")
    return X, y


def generate_overlapping(n_samples=300, seed=42):
    """Перекрывающиеся кластеры."""
    rng = np.random.default_rng(seed)

    means = np.array([[0, 0], [1.5, 1.5], [3, 0]])
    covs = np.array([
        np.eye(2) * 1.2,
        np.eye(2) * 1.0,
        np.eye(2) * 1.3
    ])

    X, y = [], []
    samples_per_cluster = n_samples // 3

    for i in range(3):
        Xi = rng.multivariate_normal(means[i], covs[i], samples_per_cluster)
        yi = np.full(samples_per_cluster, i)
        X.append(Xi)
        y.append(yi)

    X = np.vstack(X)
    y = np.concatenate(y)

    df = pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "label": y})

    out_path = os.path.join(DATA_DIR, "syn_overlapping.csv")
    df.to_csv(out_path, index=False)

    print(f"[OK] Сохранено: {out_path}")
    return X, y


def generate_varied(n_samples=300, seed=42):
    rng = np.random.default_rng(seed)

    means = np.array([
        [0, 0],
        [5, 3],
        [-3, 6]
    ])
    covs = [
        [[1.5, 0.2], [0.2, 2.0]],
        [[0.6, 0.1], [0.1, 0.6]],
        [[2.0, -0.3], [-0.3, 1.2]]
    ]

    samples_per_cluster = n_samples // 3
    X, y = [], []

    for i in range(3):
        Xi = rng.multivariate_normal(means[i], covs[i], samples_per_cluster)
        yi = np.full(samples_per_cluster, i)

        X.append(Xi)
        y.append(yi)

    return np.vstack(X), np.hstack(y)

def load_iris_data():
    iris = load_iris()
    return iris.data, iris.target, iris.feature_names


def load_wine_data():
    wine = load_wine()
    return wine.data, wine.target, wine.feature_names

def prepare_data(X, y=None, seed=42):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if y is None:
        return X_scaled, None

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y, test_size=0.4, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
