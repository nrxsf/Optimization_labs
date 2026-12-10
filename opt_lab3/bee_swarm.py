import numpy as np


def bee_swarm_algorithm(fitness_func, population, limit, ppos, max_iter=200):
    D = len(ppos) * 2
    SN = population // 2
    L, U = -1000.0, 1000.0
    calls = 0

    X = np.random.uniform(L, U, (SN, D))
    fit = np.zeros(SN)
    for i in range(SN):
        fit[i] = fitness_func(X[i])
        calls += 1

    trials = np.zeros(SN)
    best_idx = np.argmax(fit)
    g_best_x = X[best_idx].copy()
    g_best_val = fit[best_idx]

    for _ in range(max_iter):
        for i in range(SN):
            j = np.random.randint(0, D)
            k = np.random.choice([n for n in range(SN) if n != i])
            v = X[i].copy()
            v[j] += np.random.uniform(-1, 1) * (X[i, j] - X[k, j])
            v[j] = np.clip(v[j], L, U)
            v_fit = fitness_func(v)
            calls += 1
            if v_fit > fit[i]:
                X[i], fit[i], trials[i] = v, v_fit, 0
            else:
                trials[i] += 1

        total_fit = np.sum(fit)
        probs = fit / total_fit if total_fit > 0 else np.ones(SN) / SN
        for _ in range(SN):
            i = np.random.choice(range(SN), p=probs)
            j = np.random.randint(0, D)
            k = np.random.choice([n for n in range(SN) if n != i])
            v = X[i].copy()
            v[j] += np.random.uniform(-1, 1) * (X[i, j] - X[k, j])
            v[j] = np.clip(v[j], L, U)
            v_fit = fitness_func(v)
            calls += 1
            if v_fit > fit[i]:
                X[i], fit[i], trials[i] = v, v_fit, 0
            else:
                trials[i] += 1

        current_best_idx = np.argmax(fit)
        if fit[current_best_idx] > g_best_val:
            g_best_val = fit[current_best_idx]
            g_best_x = X[current_best_idx].copy()

        for i in range(SN):
            if trials[i] > limit:
                X[i] = np.random.uniform(L, U, D)
                fit[i] = fitness_func(X[i])
                calls += 1
                trials[i] = 0

    return g_best_x, g_best_val, calls
