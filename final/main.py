import time
import numpy as np
import matplotlib.pyplot as plt
from bayesian_opt import Bayesian_Optimization
from benchmarks import BENCHMARKS


def plot_bo_results(bo, func, bounds, best_x, n_iters, title):
    grid_n = 80
    x1 = np.linspace(bounds[0, 0], bounds[0, 1], grid_n)
    x2 = np.linspace(bounds[1, 0], bounds[1, 1], grid_n)
    X1, X2 = np.meshgrid(x1, x2)
    grid_pts = np.column_stack([X1.ravel(), X2.ravel()])

    Z_true = np.array([func(pt) for pt in grid_pts]).reshape(X1.shape)
    X_train = np.array(bo.X_train)
    y_train = np.array(bo.y_train)
    mu_neg, std = bo.predict(X_train, y_train, grid_pts)
    Z_surrogate = (-mu_neg).reshape(X1.shape)
    Z_std = std.reshape(X1.shape)

    fig = plt.figure(figsize=(16, 5))

    ax1 = fig.add_subplot(1, 3, 1, projection='3d')
    ax1.plot_surface(X1, X2, Z_true, cmap='viridis', edgecolor='none', alpha=0.9)
    ax1.scatter(
        best_x[0], best_x[1], func(best_x),
        color='lime', edgecolor='black', marker='*', s=180, zorder=10
    )
    ax1.set_title('Original Function (Ground Truth)')

    ax2 = fig.add_subplot(1, 3, 2, projection='3d')
    ax2.plot_surface(X1, X2, Z_surrogate, cmap='magma', edgecolor='none', alpha=0.9)
    ax2.scatter(
        X_train[:, 0], X_train[:, 1], -y_train,
        color='white', edgecolor='black', s=20
    )
    ax2.scatter(
        best_x[0], best_x[1], func(best_x),
        color='lime', edgecolor='black', marker='*', s=180, zorder=10
    )
    ax2.set_title(f'BO Surrogate Model ({n_iters} iters)')

    ax3 = fig.add_subplot(1, 3, 3)
    cf = ax3.contourf(X1, X2, Z_std, levels=20, cmap='Blues')
    plt.colorbar(cf, ax=ax3, label='Uncertainty (std)')
    ax3.plot(
        X_train[:, 0], X_train[:, 1],
        linestyle='--', color='white', alpha=0.6, lw=0.8
    )
    ax3.scatter(
        X_train[:, 0], X_train[:, 1],
        color='white', edgecolor='black', s=25, zorder=5
    )
    ax3.scatter(
        best_x[0], best_x[1],
        color='lime', edgecolor='black', marker='*', s=220, zorder=10
    )
    ax3.set_title('Uncertainty & Path')

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    for cfg in BENCHMARKS:
        func = cfg['func']
        bounds = cfg['bounds']
        bo = Bayesian_Optimization(l=cfg['l'], sigma=cfg['sigma'], kernel='rbf')

        t0 = time.perf_counter()
        best_x, best_neg_y = bo.optimize(
            objective_func=lambda x, f=func: -f(x),
            bounds=bounds,
            n_iters=cfg['n_iters'],
            n_pre_samples=5,
            acq_type=cfg['acq_type'],
        )
        elapsed = time.perf_counter() - t0
        best_y = -best_neg_y

        print(f"\n[{cfg['name']} — Bayesian Optimization ({cfg['acq_type'].upper()})]")
        print(f"Found minimum (x1, x2): [{best_x[0]:.4f}, {best_x[1]:.4f}]")
        print(f"G(x): {best_y:.4f}")
        print(f"Execution Time: {elapsed:.4f} s")
        print(f"Iterations: {cfg['n_iters']} | Func Evaluations: {len(bo.y_train)}\n")

        plot_bo_results(bo, func, bounds, best_x, cfg['n_iters'], cfg['name'])
