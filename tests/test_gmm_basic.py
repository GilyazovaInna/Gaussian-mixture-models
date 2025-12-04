import numpy as np
from scipy.stats import multivariate_normal

class GMM:
    def __init__(self, n_components=3, covariance_type='full', tol=1e-6, max_iter=100, reg_covar=1e-6, init_means='random', random_state=None):
        """
        n_components: число гауссиан (K)
        covariance_type: тип ковариации ('full', 'diag', 'spherical')
        tol: порог изменения лог-правдоподобия для остановки
        max_iter: максимум итераций EM
        reg_covar: регуляризация ковариаций для численной устойчивости
        init_means: способ инициализации ('random', 'kmeans')
        random_state: для воспроизводимости
        """
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.tol = tol
        self.max_iter = max_iter
        self.reg_covar = reg_covar
        self.init_means = init_means
        self.random_state = random_state
        
        self.means_ = None      # µ_k
        self.covariances_ = None # Σ_k
        self.weights_ = None     # π_k
        self.converged_ = False
        self.n_iter_ = 0
        self.log_likelihood_ = []
    def _initialize_parameters(self, X):
        n_samples, n_features = X.shape
        rng = np.random.default_rng(self.random_state)
        
        # Инициализация весов: равномерно
        self.weights_ = np.full(self.n_components, 1 / self.n_components)
        
        # Инициализация средних
        if self.init_means == 'random':
            self.means_ = X[rng.choice(n_samples, self.n_components, replace=False)]
        else:
            # k-means или другие методы можно добавить позже
            self.means_ = X[rng.choice(n_samples, self.n_components, replace=False)]
        
        # Инициализация ковариаций
        if self.covariance_type == 'full':
            self.covariances_ = np.array([np.cov(X, rowvar=False) + self.reg_covar*np.eye(n_features) for _ in range(self.n_components)])
        elif self.covariance_type == 'diag':
            var = np.var(X, axis=0) + self.reg_covar
            self.covariances_ = np.array([np.diag(var) for _ in range(self.n_components)])
        elif self.covariance_type == 'spherical':
            var = np.mean(np.var(X, axis=0)) + self.reg_covar
            self.covariances_ = np.array([np.eye(n_features) * var for _ in range(self.n_components)])
    def _e_step(self, X):
        n_samples = X.shape[0]
        responsibilities = np.zeros((n_samples, self.n_components))
        
        for k in range(self.n_components):
            rv = multivariate_normal(mean=self.means_[k], cov=self.covariances_[k], allow_singular=True)
            responsibilities[:, k] = self.weights_[k] * rv.pdf(X)
        
        # Нормировка, чтобы суммы по k были равны 1
        responsibilities_sum = responsibilities.sum(axis=1)[:, np.newaxis]
        responsibilities /= responsibilities_sum
        return responsibilities
    def _m_step(self, X, responsibilities):
        n_samples, n_features = X.shape
        Nk = responsibilities.sum(axis=0)
        
        # Обновление средних
        self.means_ = (responsibilities.T @ X) / Nk[:, np.newaxis]
        
        # Обновление ковариаций
        self.covariances_ = np.zeros_like(self.covariances_)
        for k in range(self.n_components):
            diff = X - self.means_[k]
            weighted_diff = responsibilities[:, k][:, np.newaxis] * diff
            if self.covariance_type == 'full':
                self.covariances_[k] = (weighted_diff.T @ diff) / Nk[k] + self.reg_covar*np.eye(n_features)
            elif self.covariance_type == 'diag':
                self.covariances_[k] = np.diag(np.sum(weighted_diff * diff, axis=0) / Nk[k] + self.reg_covar)
            elif self.covariance_type == 'spherical':
                self.covariances_[k] = np.eye(n_features) * (np.sum(weighted_diff * diff) / (Nk[k]*n_features) + self.reg_covar)
        
        # Обновление весов
        self.weights_ = Nk / n_samples
    def fit(self, X):
        self._initialize_parameters(X)
        prev_log_likelihood = None
        
        for i in range(self.max_iter):
            responsibilities = self._e_step(X)
            self._m_step(X, responsibilities)
            
            # Лог-правдоподобие
            log_likelihood = np.sum(np.log(np.sum([self.weights_[k] * multivariate_normal.pdf(X, mean=self.means_[k], cov=self.covariances_[k], allow_singular=True) for k in range(self.n_components)], axis=0)))
            self.log_likelihood_.append(log_likelihood)
            
            # Проверка сходимости
            if prev_log_likelihood is not None and abs(log_likelihood - prev_log_likelihood) < self.tol:
                self.converged_ = True
                break
            prev_log_likelihood = log_likelihood
        
        self.n_iter_ = i + 1
    def predict_proba(self, X):
        return self._e_step(X)

    def predict(self, X):
        responsibilities = self._e_step(X)
        return np.argmax(responsibilities, axis=1)
