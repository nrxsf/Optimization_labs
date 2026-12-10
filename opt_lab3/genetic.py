import numpy as np


def genetic_algorithm(
    fitness_func,
    ppos,
    population_size,
    crossover_type,
    c_cross,
    mutation_type,
    c_mut,
    selection_type,
    max_iter,
):
    D = len(ppos) * 2
    L, U = -1000.0, 1000.0
    calls = 0

    pop = np.random.uniform(L, U, (population_size, D))
    fitness = np.zeros(population_size)
    for i in range(population_size):
        fitness[i] = fitness_func(pop[i])
        calls += 1

    best_idx = np.argmax(fitness)
    g_best_x = pop[best_idx].copy()
    g_best_val = fitness[best_idx]

    for _ in range(max_iter):
        new_pop = []
        for _ in range(population_size // 2):
            parents = []
            for _ in range(2):
                if selection_type == 'tournament':
                    idx = np.random.choice(population_size, 3, replace=False)
                    best_p = idx[np.argmax(fitness[idx])]
                    parents.append(pop[best_p])
                else:  # 'roulette'
                    f_min = np.min(fitness)
                    f_adj = fitness - f_min + 1e-6
                    probs = f_adj / np.sum(f_adj)
                    best_p = np.random.choice(population_size, p=probs)
                    parents.append(pop[best_p])

            p1, p2 = parents
            if np.random.rand() < c_cross:
                if crossover_type == 'arithmetic':
                    alpha = np.random.rand()
                    c1 = alpha * p1 + (1 - alpha) * p2
                    c2 = (1 - alpha) * p1 + alpha * p2
                else:  # 'uniform'
                    mask = np.random.rand(D) > 0.5
                    c1 = np.where(mask, p1, p2)
                    c2 = np.where(mask, p2, p1)
            else:
                c1, c2 = p1.copy(), p2.copy()

            for child in (c1, c2):
                if np.random.rand() < c_mut:
                    if mutation_type == 'gaussian':
                        child += np.random.normal(0, (U - L) * 0.05, D)
                    else:  # 'random'
                        mut_idx = np.random.randint(D)
                        child[mut_idx] = np.random.uniform(L, U)
                child = np.clip(child, L, U)
                new_pop.append(child)

        pop = np.array(new_pop)
        for i in range(population_size):
            fitness[i] = fitness_func(pop[i])
            calls += 1

        current_best_idx = np.argmax(fitness)
        if fitness[current_best_idx] > g_best_val:
            g_best_val = fitness[current_best_idx]
            g_best_x = pop[current_best_idx].copy()

    return g_best_x, g_best_val, calls
