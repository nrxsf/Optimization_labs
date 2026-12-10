import numpy as np
import pandas as pd


def generate_dataset(n_cities=100_000, n_ppo=20, seed=42):
    rng = np.random.default_rng(seed)

    clusters = [
        ((-450, 500), 180, 0.22),
        ((300, 200), 120, 0.28),
        ((150, -300), 75, 0.16),
        ((-250, -600), 70, 0.18),
        ((650, 600), 220, 0.16),
    ]

    coords_list = []
    for (cx, cy), std, weight in clusters:
        count = int(n_cities * weight)
        pts = rng.normal(loc=[cx, cy], scale=std, size=(count, 2))
        coords_list.append(pts)

    coords = np.vstack(coords_list)
    if len(coords) < n_cities:
        extra = rng.uniform(-1000, 1000, size=(n_cities - len(coords), 2))
        coords = np.vstack([coords, extra])

    coords = np.clip(coords[:n_cities], -1000.0, 1000.0)
    populations = rng.integers(100, 900, size=n_cities)

    cities_df = pd.DataFrame({
        'X_cord': coords[:, 0],
        'Y_cord': coords[:, 1],
        'population': populations,
    })
    cities_df.to_csv('cities_data.csv', index=False)

    radii = rng.uniform(10.0, 100.0, size=n_ppo)
    ppo_df = pd.DataFrame({'radius': radii})
    ppo_df.to_csv('ppo.csv', index=False)


if __name__ == '__main__':
    generate_dataset()
