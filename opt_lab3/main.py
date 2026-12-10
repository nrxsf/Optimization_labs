import time
import matplotlib.pyplot as plt
from fitness import city_coords, city_tree, fitness1, fitness2, populations, ppos
from greedy import greedy_algorithm_1, greedy_algorithm_2
from bee_swarm import bee_swarm_algorithm
from genetic import genetic_algorithm


def plot_solution(coords, solution, radii, title):
    centers = solution.reshape(-1, 2)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(
        coords[:, 0], coords[:, 1], s=0.2, c='gray', alpha=0.4, label='Cities'
    )
    ax.scatter(
        centers[:, 0], centers[:, 1], marker='x', c='blue', s=30, label='Defense Centers'
    )
    for (x, y), r in zip(centers, radii):
        circle = plt.Circle((x, y), r, color='green', fill=True, alpha=0.2)
        border = plt.Circle((x, y), r, color='green', fill=False, lw=1.0)
        ax.add_patch(circle)
        ax.add_patch(border)

    ax.set_xlim(-1200, 1200)
    ax.set_ylim(-1200, 1200)
    ax.set_xlabel('X coordinates')
    ax.set_ylabel('Y coordinates')
    ax.set_title(title)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.show()


def run_benchmark(task_name, fitness_func, greedy_fn):
    results = []

    t0 = time.perf_counter()
    sol_g, val_g, calls_g = greedy_fn()
    dt_g = time.perf_counter() - t0
    results.append(('Greedy', val_g, calls_g, dt_g, sol_g))

    t0 = time.perf_counter()
    sol_b, val_b, calls_b = bee_swarm_algorithm(
        fitness_func, population=200, limit=2000, ppos=ppos, max_iter=400
    )
    dt_b = time.perf_counter() - t0
    results.append(('Bee Swarm', val_b, calls_b, dt_b, sol_b))

    t0 = time.perf_counter()
    sol_ga, val_ga, calls_ga = genetic_algorithm(
        fitness_func=fitness_func,
        ppos=ppos,
        population_size=200,
        crossover_type='uniform',
        c_cross=1.0,
        mutation_type='random',
        c_mut=0.2,
        selection_type='tournament',
        max_iter=100,
    )
    dt_ga = time.perf_counter() - t0
    results.append(('Genetic', val_ga, calls_ga, dt_ga, sol_ga))

    print(f"\n=== {task_name} ===")
    print(f"{'Algorithm':<12} | {'Best Fitness':<14} | {'Calls':<8} | {'Time (s)':<10}")
    print("-" * 52)
    for name, val, calls, dt, sol in results:
        print(f"{name:<12} | {int(val):<14} | {calls:<8} | {dt:<10.2f}")
        plot_solution(city_coords, sol, ppos, f"{task_name} — {name}")


if __name__ == '__main__':
    run_benchmark(
        "Task 1 (Max Covered Cities)",
        fitness1,
        lambda: greedy_algorithm_1(city_coords, ppos, city_tree),
    )
    run_benchmark(
        "Task 2 (Max Covered Population)",
        fitness2,
        lambda: greedy_algorithm_2(city_coords, populations, ppos, city_tree),
    )
