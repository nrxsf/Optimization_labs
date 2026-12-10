import numpy as np
from fitness import fitness1, fitness2


def build_density_map(dots, tree, radius, weights=None):
    print("Building density map via KDTree...")
    if weights is None:
        densities = np.array(
            [len(tree.query_ball_point(dot, radius)) for dot in dots],
            dtype=np.float64,
        )
    else:
        densities = np.array(
            [weights[tree.query_ball_point(dot, radius)].sum() for dot in dots],
            dtype=np.float64,
        )
    return densities


def _greedy_core(dots, ppos_list, tree, fitness_func, weights=None):
    calls_count = 0
    answer = np.zeros(len(ppos_list) * 2)
    sorted_ppos = sorted(
        list(enumerate(ppos_list)), key=lambda x: x[1], reverse=True
    )
    under_ppo_mask = np.zeros(len(dots), dtype=bool)
    avg_radius = float(np.mean(ppos_list))
    densities = build_density_map(dots, tree, avg_radius, weights=weights)
    current_max_fit = 0
    total_ppos = len(sorted_ppos)

    for i, (orig_idx, radius) in enumerate(sorted_ppos):
        best_fit_for_this_ppo = -1
        best_coords = np.array([0.0, 0.0])

        candidate_indices = np.where(~under_ppo_mask)[0]
        if len(candidate_indices) == 0:
            print(f" [!] System №{orig_idx}: all points covered, skipping.")
            continue

        cand_densities = densities[candidate_indices].copy()
        total_density = cand_densities.sum()
        if total_density > 0:
            probs = cand_densities / total_density
        else:
            probs = np.ones(len(candidate_indices)) / len(candidate_indices)

        sample_size = min(2000, len(candidate_indices))
        sample_indices = np.random.choice(
            candidate_indices, size=sample_size, replace=False, p=probs
        )

        for idx in sample_indices:
            current_center = dots[idx]
            answer[2 * orig_idx] = current_center[0]
            answer[2 * orig_idx + 1] = current_center[1]
            current_fit = fitness_func(answer)
            calls_count += 1

            if current_fit > best_fit_for_this_ppo:
                best_fit_for_this_ppo = current_fit
                best_coords = current_center.copy()

        answer[2 * orig_idx] = best_coords[0]
        answer[2 * orig_idx + 1] = best_coords[1]

        new_covered = tree.query_ball_point(best_coords, radius)
        under_ppo_mask[new_covered] = True
        densities[new_covered] = 0.0
        current_max_fit = best_fit_for_this_ppo

        progress = ((i + 1) / total_ppos) * 100
        print(
            f"[{progress:6.2f}%] System №{orig_idx} (r={radius:.1f}) "
            f"at ({best_coords[0]:.1f}, {best_coords[1]:.1f}). "
            f"Fitness: {current_max_fit}"
        )

    return answer, current_max_fit, calls_count


def greedy_algorithm_1(dots, ppos_list, tree):
    print("Launching Greedy Algorithm for first task...")
    return _greedy_core(dots, ppos_list, tree, fitness1, weights=None)


def greedy_algorithm_2(dots, populations, ppos_list, tree):
    print("Launching Greedy Algorithm for second task...")
    return _greedy_core(dots, ppos_list, tree, fitness2, weights=populations)
