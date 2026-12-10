import numpy as np
from scipy.stats import norm


class Bayesian_Optimization:
    def __init__(self, l, sigma, kernel='rbf'):
        self.l = l
        self.sigma = sigma
        self.kernel = kernel
        self.kernels = {'rbf': self.RBF, 'matern': self.Matern52}
        self.acquisitions = {'ei': self.ei, 'pi': self.pi}
        if kernel not in self.kernels:
            raise ValueError(
                f"Kernel '{kernel}' is not supported. Please choose from list: {list(self.kernels.keys())}"
            )
        self.kernel_name = kernel
        self.X_train = []
        self.y_train = []

    def Matern52(self, x_a, x_b):
        diff = x_a[:, None, :] - x_b[None, :, :]
        sq_dist = np.sum(np.power(diff, 2), -1)
        r = np.sqrt(sq_dist + 1e-12)
        sqrt5 = np.sqrt(5.0)
        K = (
            self.sigma**2
            * (1 + (sqrt5 * r / self.l) + (5 * sq_dist / (3 * self.l**2)))
            * np.exp(-sqrt5 * r / self.l)
        )
        return K

    def RBF(self, x_a, x_b):
        diff = x_a[:, None, :] - x_b[None, :, :]
        K = self.sigma**2 * np.exp(
            -np.sum(np.power(diff, 2), -1) / (2 * self.l**2)
        )
        return K

    def predict(self, X_train, y_train, X_s):
        kernel = self.kernels[self.kernel]
        K = kernel(X_train, X_train) + 1e-8 * np.eye(len(X_train))
        K_s = kernel(X_s, X_train)
        y_mean = np.mean(y_train)
        y_train = y_train - y_mean
        K_inv = np.linalg.inv(K)
        mu = K_s @ K_inv @ y_train + y_mean
        K_ss_diag = np.full(len(X_s), self.sigma**2)
        variance_reduction = np.sum(K_s * (K_s @ K_inv.T), axis=1)
        std = np.sqrt(np.clip(K_ss_diag - variance_reduction, 1e-9, None))
        return mu, std

    def pi(self, mu, std, y_max, xi=0.01):
        std += 1e-9
        Z = (mu - y_max - xi) / std
        return norm.cdf(Z)

    def ei(self, mu, std, y_max, xi=0.01):
        std += 1e-9
        Z = (mu - y_max - xi) / std
        return (mu - y_max - xi) * norm.cdf(Z) + std * norm.pdf(Z)

    def optimize(self, objective_func, bounds, n_iters, n_pre_samples=5, acq_type='ei'):
        acq_func = self.acquisitions[acq_type]
        n_dim = bounds.shape[0]
        X_init = np.random.uniform(bounds[:, 0], bounds[:, 1], (n_pre_samples, n_dim))
        y_init = [objective_func(x) for x in X_init]
        self.X_train = list(X_init)
        self.y_train = list(y_init)

        for i in range(n_iters):
            X_arr = np.array(self.X_train)
            y_arr = np.array(self.y_train)
            Xs_new = np.random.uniform(bounds[:, 0], bounds[:, 1], (1500, n_dim))
            mu, std = self.predict(X_arr, y_arr, Xs_new)
            y_max = np.max(y_arr)
            scores = acq_func(mu, std, y_max)
            best_idx = np.argmax(scores)
            next_X = Xs_new[best_idx]
            next_y = objective_func(next_X)
            self.X_train.append(next_X)
            self.y_train.append(next_y)
            print(f"Iteration {i + 1}/{n_iters} | Best y: {np.max(self.y_train):.4f}")

        best_idx_final = np.argmax(self.y_train)
        return self.X_train[best_idx_final], self.y_train[best_idx_final]
