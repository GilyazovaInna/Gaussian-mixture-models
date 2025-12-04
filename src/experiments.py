import os
import time
import numpy as np
import pandas as pd

from data_loader import (
    generate_well_separated,
    generate_overlapping,
    generate_varied,
)
from gmm import GMM

from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from visualization import (
    plot_clusters_2D,
    plot_log_likelihood,
    plot_metrics_vs_K,
    plot_quality_vs_cov,
    plot_gaussian_contours,      
    plot_soft_assignments,       
    plot_loglik_boxplot,         
    plot_time_iter_vs_K,        
)
from results_tables import format_mean, format_cov

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
PLOTS_DIR = os.path.join(PROJECT_DIR, "plots")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

def evaluate_gmm(model, X, y_true=None):
    y_pred = model.predict(X)

    unique_labels = len(np.unique(y_pred))
    if unique_labels < 2:
        sil = np.nan 
    else:
        sil = silhouette_score(X, y_pred)

    ari = adjusted_rand_score(y_true, y_pred) if y_true is not None else np.nan
    nmi = normalized_mutual_info_score(y_true, y_pred) if y_true is not None else np.nan

    return {
        "ARI": ari,
        "NMI": nmi,
        "Silhouette": sil,
        "LogLik": model.log_likelihood_[-1],
        "Iterations": model.n_iter_
    }

def count_gmm_params(model, n_features):
    """
    Оценка числа параметров GMM для AIC/BIC.
    """
    K = model.n_components
    d = n_features
    cov_type = model.covariance_type

    if cov_type == "full":
        cov_params_per = d * (d + 1) / 2
    elif cov_type == "diag":
        cov_params_per = d
    elif cov_type == "spherical":
        cov_params_per = 1
    else:
        cov_params_per = d * (d + 1) / 2

    p = K * d + K * cov_params_per + (K - 1)
    return p


def compute_aic_bic(model, metrics, n_samples, n_features):
    """
    Вычисляем AIC и BIC по лог-правдоподобию и числу параметров.
    """
    n_params = count_gmm_params(model, n_features)
    ll = metrics["LogLik"]

    aic = 2 * n_params - 2 * ll
    bic = n_params * np.log(n_samples) - 2 * ll
    return aic, bic

def run_basic_experiment():
    print("\n=== 8.1 Базовый эксперимент ===")

    X, y_true = generate_well_separated(n_samples=300, seed=42)

    model = GMM(
        n_components=3,
        covariance_type="full",
        max_iter=100,
        tol=1e-6,
        random_state=42,
    )

    t0 = time.time()
    model.fit(X)
    elapsed = time.time() - t0

    metrics = evaluate_gmm(model, X, y_true)
    aic, bic = compute_aic_bic(model, metrics, X.shape[0], X.shape[1])

    rows = []
    for k in range(model.n_components):
        rows.append({
            "Эксперимент": "Базовый",
            "Кластер": k + 1,
            "Вес компоненты π_k": model.weights_[k],
            "Среднее μ_k": format_mean(model.means_[k]),
            "Ковариация Σ_k": format_cov(model.covariances_[k]),
        })

    df_params = pd.DataFrame(rows)
    df_params_path = os.path.join(RESULTS_DIR, "basic_experiment_params.csv")
    df_params.to_csv(df_params_path, index=False)

    df_metrics = pd.DataFrame([{
        "Эксперимент": "Базовый",
        "K": model.n_components,
        "Тип ковариации": model.covariance_type,
        "ARI": metrics["ARI"],
        "NMI": metrics["NMI"],
        "Силуэт": metrics["Silhouette"],
        "ЛогПравдоподобие": metrics["LogLik"],
        "AIC": aic,
        "BIC": bic,
        "Итерации": metrics["Iterations"],
        "Время_обучения_сек": elapsed,
    }])
    df_metrics_path = os.path.join(RESULTS_DIR, "basic_experiment_metrics.csv")
    df_metrics.to_csv(df_metrics_path, index=False)

    plot_clusters_2D(
        X,
        model.predict(X),
        centers=model.means_,
        title="Кластеры (базовый эксперимент, K=3)",
        save_as="basic_clusters",
    )

    plot_log_likelihood(
        model.log_likelihood_,
        title="Лог-правдоподобие EM (базовый эксперимент)",
        save_as="basic_loglik",
    )

    plot_gaussian_contours(
        X,
        model,
        title="Контуры гауссовских компонент (базовый эксперимент)",
        save_as="gaussian_contours",
    )

    plot_soft_assignments(
        X,
        model.predict_proba(X),
        title="Вероятностные карты компонент (soft assignment)",
        save_as="soft_assignment",
    )


    print("  → Таблицы:")
    print(f"    - {df_params_path}")
    print(f"    - {df_metrics_path}")
    print("  → Графики:")
    print("    - plots/basic_clusters.png")
    print("    - plots/basic_loglik.png")

def run_k_experiment():
    print("\n=== 8.2 Влияние числа компонент K ===")

    X, y_true = generate_overlapping(n_samples=300, seed=42)

    rows = []
    for K in range(1, 9):
        model = GMM(
            n_components=K,
            covariance_type="full",
            max_iter=150,
            tol=1e-6,
            random_state=42,
        )
        t0 = time.time()
        model.fit(X)
        elapsed = time.time() - t0

        metrics = evaluate_gmm(model, X, y_true)
        aic, bic = compute_aic_bic(model, metrics, X.shape[0], X.shape[1])

        row = {
            "K": K,
            "ARI": metrics["ARI"],
            "NMI": metrics["NMI"],
            "Силуэт": metrics["Silhouette"],
            "ЛогПравдоподобие": metrics["LogLik"],
            "AIC": aic,
            "BIC": bic,
            "Итерации": metrics["Iterations"],
            "Время_обучения_сек": elapsed,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, "experiment_K.csv")
    df.to_csv(csv_path, index=False)

    plot_metrics_vs_K(
        df,
        metrics=["ЛогПравдоподобие", "AIC", "BIC"],
        title="Метрики в зависимости от числа компонент K",
        save_as="LL_vs_K",
    )

    print(f"  → Таблица по K: {csv_path}")
    print("  → График: plots/LL_vs_K.png")

def run_covariance_experiment():
    print("\n=== 8.3 Сравнение типов ковариации ===")

    X, y_true = generate_varied(n_samples=300, seed=42)
    cov_types = ["full", "diag", "spherical"]

    rows = []
    for cov in cov_types:
        model = GMM(
            n_components=3,
            covariance_type=cov,
            max_iter=150,
            tol=1e-6,
            random_state=42,
        )
        t0 = time.time()
        model.fit(X)
        elapsed = time.time() - t0

        metrics = evaluate_gmm(model, X, y_true)
        aic, bic = compute_aic_bic(model, metrics, X.shape[0], X.shape[1])

        rows.append({
            "Covariance": cov,          
            "Тип ковариации": cov,      
            "ARI": metrics["ARI"],
            "NMI": metrics["NMI"],
            "Силуэт": metrics["Silhouette"],
            "ЛогПравдоподобие": metrics["LogLik"],
            "AIC": aic,
            "BIC": bic,
            "Итерации": metrics["Iterations"],
            "Время_обучения_сек": elapsed,
        })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, "experiment_covariance.csv")
    df.to_csv(csv_path, index=False)

    plot_quality_vs_cov(
        df,
        metric="ARI",
        title="ARI в зависимости от типа ковариации",
        save_as="covariance_ARI",
    )

    print(f"  → Таблица типов ковариации: {csv_path}")
    print("  → График: plots/covariance_ARI.png")

def run_init_experiment(n_runs=20):
    print("\n=== 8.4 Влияние инициализации ===")

    X, y_true = generate_overlapping(n_samples=300, seed=0)

    rows = []
    for init in ["random", "kmeans"]:
        for run in range(n_runs):
            model = GMM(
                n_components=3,
                covariance_type="full",
                max_iter=150,
                tol=1e-6,
                init_means=init,
                random_state=run,
            )
            t0 = time.time()
            model.fit(X)
            elapsed = time.time() - t0

            metrics = evaluate_gmm(model, X, y_true)

            rows.append({
                "Запуск": run + 1,
                "Метод инициализации": init,
                "ARI": metrics["ARI"],
                "NMI": metrics["NMI"],
                "Силуэт": metrics["Silhouette"],
                "ЛогПравдоподобие": metrics["LogLik"],
                "Итерации": metrics["Iterations"],
                "Время_обучения_сек": elapsed,
            })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, "experiment_init.csv")
    df.to_csv(csv_path, index=False)

    plot_loglik_boxplot(
        df,
        value_col="ЛогПравдоподобие",
        group_col="Метод инициализации",
        title="Распределение лог-правдоподобия по запускам EM",
        save_as="loglik_boxplot_inits",
    )


    print(f"  → Таблица по инициализациям: {csv_path}")
    print("    (среднее и σ по каждой метрике для random/kmeans)")


def run_noise_experiment():
    print("\n=== 8.5 Чувствительность к шуму ===")

    X, y_true = generate_well_separated(n_samples=300, seed=42)

    model_clean = GMM(
        n_components=3,
        covariance_type="full",
        max_iter=120,
        tol=1e-6,
        random_state=42,
    )
    model_clean.fit(X)
    metrics_clean = evaluate_gmm(model_clean, X, y_true)

    rng = np.random.default_rng(123)
    n_noise = 50
    low = X.min(axis=0)
    high = X.max(axis=0)
    noise = rng.uniform(low=low, high=high, size=(n_noise, X.shape[1]))

    X_noisy = np.vstack([X, noise])
    y_noisy = np.hstack([y_true, -1 * np.ones(n_noise, dtype=int)])

    model_noisy = GMM(
        n_components=3,
        covariance_type="full",
        max_iter=120,
        tol=1e-6,
        random_state=42,
    )
    model_noisy.fit(X_noisy)
    metrics_noisy = evaluate_gmm(model_noisy, X_noisy, y_noisy)

    df = pd.DataFrame([
        {
            "Сценарий": "Без шума",
            **metrics_clean,
        },
        {
            "Сценарий": "С шумом",
            **metrics_noisy,
        },
    ])
    csv_path = os.path.join(RESULTS_DIR, "experiment_noise.csv")
    df.to_csv(csv_path, index=False)

    plot_clusters_2D(
        X_noisy,
        model_noisy.predict(X_noisy),
        centers=model_noisy.means_,
        title="Кластеры с добавленным шумом",
        save_as="clusters_with_noise",
    )

    print(f"  → Таблица clean vs noisy: {csv_path}")
    print("  → График: plots/clusters_with_noise.png")

def run_soft_hard_experiment():
    print("\n=== 8.6 Soft vs Hard assignment ===")

    X, y_true = generate_overlapping(n_samples=300, seed=42)

    model = GMM(
        n_components=3,
        covariance_type="full",
        max_iter=150,
        tol=1e-6,
        random_state=42,
    )
    model.fit(X)

    proba = model.predict_proba(X)
    y_hard = model.predict(X)

    max_p = proba.max(axis=1)
    y_soft = y_hard.copy()
    y_soft[max_p < 0.6] = -1

    ari_hard = adjusted_rand_score(y_true, y_hard)
    ari_soft = adjusted_rand_score(y_true, y_soft)

    sil_hard = silhouette_score(X, y_hard)
    sil_soft = silhouette_score(X, y_soft)

    df = pd.DataFrame([
        {"Режим": "Hard", "ARI": ari_hard, "Силуэт": sil_hard},
        {"Режим": "Soft (с порогом 0.6)", "ARI": ari_soft, "Силуэт": sil_soft},
    ])
    csv_path = os.path.join(RESULTS_DIR, "experiment_soft_hard.csv")
    df.to_csv(csv_path, index=False)

    print(f"  → Таблица soft vs hard: {csv_path}")

def run_speed_experiment():
    print("\n=== Скорость сходимости и вычислительная сложность ===")

    X, y_true = generate_varied(n_samples=400, seed=7)

    rows = []
    for K in range(2,  nine := 9):  
        model = GMM(
            n_components=K,
            covariance_type="full",
            max_iter=200,
            tol=1e-6,
            random_state=42,
        )
        t0 = time.time()
        model.fit(X)
        elapsed = time.time() - t0

        rows.append({
            "K": K,
            "Итерации": model.n_iter_,
            "Время_обучения_сек": elapsed,
            "Время_на_итерацию_сек": elapsed / max(model.n_iter_, 1),
        })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, "experiment_speed.csv")
    df.to_csv(csv_path, index=False)

    plot_metrics_vs_K(
        df,
        metrics=["Время_обучения_сек"],
        title="Время обучения GMM в зависимости от K",
        save_as="time_vs_K",
    )

    print(f"  → Таблица скорости: {csv_path}")
    print("  → График: plots/time_vs_K.png")


def build_summary():
   
    print("\n=== Сводная таблица результатов ===")

    summary_rows = []

    try:
        df_basic = pd.read_csv(os.path.join(RESULTS_DIR, "basic_experiment_metrics.csv"))
        for _, r in df_basic.iterrows():
            summary_rows.append({
                "Набор данных": "syn_well_separated",
                "Эксперимент": "Базовый",
                "K": r["K"],
                "Тип ковариации": r["Тип ковариации"],
                "ARI": r["ARI"],
                "NMI": r["NMI"],
                "Силуэт": r["Силуэт"],
                "ЛогПравдоподобие": r["ЛогПравдоподобие"],
            })
    except FileNotFoundError:
        pass

    try:
        df_K = pd.read_csv(os.path.join(RESULTS_DIR, "experiment_K.csv"))
        for _, r in df_K.iterrows():
            summary_rows.append({
                "Набор данных": "syn_overlapping",
                "Эксперимент": "K-сweep",
                "K": r["K"],
                "Тип ковариации": "full",
                "ARI": r["ARI"],
                "NMI": r["NMI"],
                "Силуэт": r["Силуэт"],
                "ЛогПравдоподобие": r["ЛогПравдоподобие"],
            })
    except FileNotFoundError:
        pass

    try:
        df_cov = pd.read_csv(os.path.join(RESULTS_DIR, "experiment_covariance.csv"))
        for _, r in df_cov.iterrows():
            summary_rows.append({
                "Набор данных": "syn_varied",
                "Эксперимент": "Covariance",
                "K": 3,
                "Тип ковариации": r["Тип ковариации"],
                "ARI": r["ARI"],
                "NMI": r["NMI"],
                "Силуэт": r["Силуэт"],
                "ЛогПравдоподобие": r["ЛогПравдоподобие"],
            })
    except FileNotFoundError:
        pass

    if not summary_rows:
        print("  → Нет данных для сводной таблицы")
        return

    df_summary = pd.DataFrame(summary_rows)
    csv_path = os.path.join(RESULTS_DIR, "summary_all_experiments.csv")
    df_summary.to_csv(csv_path, index=False)
    print(f"  → Сводная таблица сохранена: {csv_path}")

def run_all():
  
    run_basic_experiment()
    run_k_experiment()
    run_covariance_experiment()
    run_init_experiment()
    run_noise_experiment()
    run_soft_hard_experiment()
    run_speed_experiment()
    build_summary()


if __name__ == "__main__":
    run_all()
