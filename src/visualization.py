import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from matplotlib.patches import Ellipse
import os

# Создаём папку для сохранения
if not os.path.exists("plots"):
    os.makedirs("plots")

# -------------------------------
# Общие настройки оформления
# -------------------------------
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["figure.figsize"] = (7, 6)
plt.rcParams["font.size"] = 12
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12


# ================================================================
# 1. ВИЗУАЛИЗАЦИЯ КЛАСТЕРОВ (2D проекция)
# ================================================================
def plot_clusters_2D(X, labels, centers=None, title="Кластеры", save_as=None):
    """
    2D визуализация кластеров в пространстве PCA.
    """
    if X.shape[1] > 2:
        pca = PCA(n_components=2)
        X_proj = pca.fit_transform(X)
        if centers is not None:
            centers = pca.transform(centers)
    else:
        X_proj = X

    plt.figure()
    n_clusters = len(np.unique(labels))
    colors = plt.cm.get_cmap("tab10", n_clusters)

    for k in range(n_clusters):
        plt.scatter(
            X_proj[labels == k, 0],
            X_proj[labels == k, 1],
            s=40,
            color=colors(k),
            alpha=0.85,
            edgecolor="black",
            linewidth=0.5,
            label=f"Кластер {k+1}"
        )

    if centers is not None:
        plt.scatter(
            centers[:, 0], centers[:, 1],
            s=200, c='black', marker='X',
            label="Центры кластеров"
        )

    plt.title(title)
    plt.xlabel("Компонента 1 PCA")
    plt.ylabel("Компонента 2 PCA")
    plt.legend(frameon=True)
    plt.tight_layout()

    if save_as:
        plt.savefig(f"plots/{save_as}.png", dpi=200)

    plt.show()


# ================================================================
# 2. КОНТУРЫ ГАУССИАН
# ================================================================
def plot_gaussian_contours(X, model, title="Контуры гауссиан", save_as=None):

    if X.shape[1] > 2:
        pca = PCA(n_components=2)
        X_proj = pca.fit_transform(X)
        means = pca.transform(model.means_)
    else:
        X_proj = X
        means = model.means_

    plt.figure()
    plt.scatter(X_proj[:, 0], X_proj[:, 1], s=30, c='lightgray', alpha=0.6)

    for k in range(model.n_components):

        # выбираем ковариацию
        if model.covariance_type == 'full':
            cov = model.covariances_[k][:2, :2]
        elif model.covariance_type == 'diag':
            cov = np.diag(model.covariances_[k][:2])
        elif model.covariance_type == 'spherical':
            cov = np.eye(2) * model.covariances_[k]
        else:
            continue

        # эллипс ковариаций
        vals, vecs = np.linalg.eigh(cov)
        angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
        width, height = 2 * np.sqrt(vals)

        ell = Ellipse(
            xy=means[k],
            width=width,
            height=height,
            angle=angle,
            edgecolor='red',
            lw=2,
            fill=False
        )
        plt.gca().add_patch(ell)

    plt.title(title)
    plt.xlabel("Компонента 1 PCA")
    plt.ylabel("Компонента 2 PCA")

    if save_as:
        plt.savefig(f"plots/{save_as}.png", dpi=200)

    plt.show()


# ================================================================
# 3. SOFT ASSIGNMENTS
# ================================================================
def plot_soft_assignments(X, responsibilities, title="Вероятностные принадлежности (soft assignment)", save_as=None):

    if X.shape[1] > 2:
        X_proj = PCA(n_components=2).fit_transform(X)
    else:
        X_proj = X

    n_components = responsibilities.shape[1]

    for k in range(n_components):
        plt.figure()
        plt.scatter(
            X_proj[:, 0],
            X_proj[:, 1],
            s=40,
            c=responsibilities[:, k],
            cmap="viridis",
            alpha=0.75,
            edgecolor="black",
            linewidth=0.2
        )
        plt.colorbar(label="Вероятность γ(zₙₖ)")
        plt.title(f"{title} — Компонента {k+1}")
        plt.xlabel("Компонента 1 PCA")
        plt.ylabel("Компонента 2 PCA")

        if save_as:
            plt.savefig(f"plots/{save_as}_component{k+1}.png", dpi=200)

        plt.show()


# ================================================================
# 4. ЛОГ-ПРАВДОПОДОБИЕ ПО ИТЕРАЦИЯМ
# ================================================================
def plot_log_likelihood(log_likelihood, title="Лог-правдоподобие по итерациям", save_as=None):

    plt.figure(figsize=(7, 4))
    plt.plot(log_likelihood, marker='o', linewidth=2)
    plt.xlabel("Итерация")
    plt.ylabel("Лог-правдоподобие")
    plt.title(title)
    plt.grid(True)

    if save_as:
        plt.savefig(f"plots/{save_as}.png", dpi=200)

    plt.show()


# ================================================================
# 5. МЕТРИКИ ОТ K
# ================================================================
def plot_metrics_vs_K(df, metrics=["LogLikelihood", "BIC", "AIC"],
                      title="Метрики в зависимости от числа кластеров K", save_as=None):

    plt.figure(figsize=(7, 4))

    for m in metrics:
        if m in df.columns:
            plt.plot(df['K'], df[m], marker='o', linewidth=2, label=m)

    plt.xlabel("Число кластеров K")
    plt.ylabel("Значение метрики")
    plt.title(title)
    plt.legend()
    plt.grid(True)

    if save_as:
        plt.savefig(f"plots/{save_as}.png", dpi=200)

    plt.show()


# ================================================================
# 6. КАЧЕСТВО ОТ ТИПА КОВАРИАЦИИ
# ================================================================
def plot_quality_vs_cov(df, metric="ARI",
                        title="Метрика качества в зависимости от типа ковариации",
                        save_as=None):

    cov_types = df["Covariance"].unique()
    values = [df[df["Covariance"] == t][metric].mean() for t in cov_types]

    plt.figure(figsize=(7, 4))
    plt.bar(cov_types, values, color="skyblue", edgecolor="black")

    plt.xlabel("Тип ковариации")
    plt.ylabel(metric)
    plt.title(title)

    if save_as:
        plt.savefig(f"plots/{save_as}.png", dpi=200)

    plt.show()


# --------------------------
# Пример использования
# --------------------------
if __name__ == "__main__":
    from experiments import experiment_varying_K, generate_well_separated
    from gmm import GMM

    X, y_true = generate_well_separated()
    model = GMM(n_components=3, covariance_type='full', max_iter=50)
    model.fit(X)

    plot_clusters_2D(X, model.predict(X), centers=model.means_, save_as="clusters_2D")
    plot_gaussian_contours(X, model, save_as="gaussian_contours")
    plot_soft_assignments(X, model.predict_proba(X), save_as="soft_assignment")
    plot_log_likelihood(model.log_likelihood_, save_as="log_likelihood")
# ============================================================
# Boxplot лог-правдоподобия по запускам (для 8.4, Рис. 8.5)
# ============================================================

def plot_loglik_boxplot(df, value_col="ЛогПравдоподобие",
                        group_col="Метод инициализации",
                        title="Распределение лог-правдоподобия по запускам",
                        save_as=None):
    """
    Рисует boxplot лог-правдоподобия для разных методов инициализации.
    df: DataFrame, где есть столбцы value_col и group_col.
    """
    plt.figure(figsize=(7, 5))
    groups = df[group_col].unique()
    data = [df[df[group_col] == g][value_col].dropna().values for g in groups]

    plt.boxplot(data, labels=groups, showmeans=True)
    plt.xlabel("Метод инициализации")
    plt.ylabel("Лог-правдоподобие")
    plt.title(title)
    plt.grid(alpha=0.3)

    if save_as is not None:
        if not os.path.exists("plots"):
            os.makedirs("plots")
        plt.savefig(os.path.join("plots", f"{save_as}.png"), dpi=300, bbox_inches="tight")
    plt.show()


# ============================================================
# Время и число итераций в зависимости от K (для 8.7, Рис. 8.7)
# ============================================================

def plot_time_iter_vs_K(df, title="Время обучения и число итераций в зависимости от K",
                        save_as=None):
    """
    df: DataFrame со столбцами 'K', 'Время_обучения_сек', 'Итерации'
    Строит два графика на общей оси X (K):
      - время обучения
      - число итераций EM
    """
    K = df["K"].values
    time_vals = df["Время_обучения_сек"].values
    iters = df["Итерации"].values

    fig, ax1 = plt.subplots(figsize=(7, 5))

    # Левый Y — время
    ax1.plot(K, time_vals, marker="o")
    ax1.set_xlabel("Число компонент K")
    ax1.set_ylabel("Время обучения, с")
    ax1.grid(alpha=0.3)

    # Правый Y — число итераций
    ax2 = ax1.twinx()
    ax2.plot(K, iters, marker="s", linestyle="--")
    ax2.set_ylabel("Число итераций EM")

    plt.title(title)

    if save_as is not None:
        if not os.path.exists("plots"):
            os.makedirs("plots")
        plt.savefig(os.path.join("plots", f"{save_as}.png"), dpi=300, bbox_inches="tight")
    plt.show()
