import pandas as pd
import numpy as np


def format_mean(mean):
    return "(" + "; ".join(f"{v:.4f}" for v in mean) + ")"


def format_cov(cov):
    rows = [" ".join(f"{x:.4f}" for x in row) for row in cov]
    return "[" + "; ".join(rows) + "]"


class ResultsTableBuilder:

    def __init__(self):
        self.rows = []

    def add_experiment_result(
        self,
        experiment_id,
        K,
        covariance_type,
        init_method,
        means,
        covariances,
        weights,
        log_likelihood,
        aic,
        bic,
        ari,
        nmi,
        silhouette,
        train_time,
        n_iter
    ):
        means = np.asarray(means)
        covariances = np.asarray(covariances)
        weights = np.asarray(weights)

        for cluster in range(K):
            self.rows.append({
                "Эксперимент": experiment_id,
                "K": K,
                "Кластер": cluster,
                "Тип ковариации": covariance_type,
                "Инициализация": init_method,
                "Вес": round(float(weights[cluster]), 4),
                "Среднее": format_mean(means[cluster]),
                "Ковариация": format_cov(covariances[cluster]),
                "Логправдоподобие": log_likelihood,
                "AIC": aic,
                "BIC": bic,
                "ARI": ari,
                "NMI": nmi,
                "Силуэт": silhouette,
                "Время (сек)": train_time,
                "Итерации": n_iter
            })

    def build(self):
        return pd.DataFrame(self.rows)

    def save_csv(self, path):
        df = self.build()
        df.to_csv(path, index=False)

    def save_latex(self, path):
        df = self.build()
        latex = df.to_latex(index=False, escape=False)
        with open(path, "w", encoding="utf-8") as f:
            f.write(latex)

if __name__ == "__main__":
    table = ResultsTableBuilder()

    table.add_experiment_result(
        experiment_id="test",
        K=3,
        covariance_type="full",
        init_method="kmeans",
        means=[[0, 1], [2, 3], [4, 5]],
        covariances=[np.eye(2), np.eye(2)*2, np.eye(2)*0.5],
        weights=[0.3, 0.4, 0.3],
        log_likelihood=-1234.56,
        aic=2500.12,
        bic=2600.89,
        ari=0.82,
        nmi=0.76,
        silhouette=0.41,
        train_time=0.83,
        n_iter=12
    )

    print(table.build())
