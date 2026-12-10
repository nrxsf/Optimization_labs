import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from generate_data import generate_dataset

if not (os.path.exists('cities_data.csv') and os.path.exists('ppo.csv')):
    generate_dataset()

city_data = pd.read_csv('cities_data.csv')
ppos = pd.read_csv('ppo.csv').values.ravel()
city_coords = city_data[['X_cord', 'Y_cord']].values
city_tree = cKDTree(city_coords)
populations = city_data['population'].values


def fitness1(setup):
    setup = setup.reshape(-1, 2)
    indexes = set()
    for i, coords in enumerate(setup):
        cities_under_ppo = city_tree.query_ball_point(coords, ppos[i])
        indexes.update(cities_under_ppo)
    return len(indexes)


def fitness2(setup):
    setup = setup.reshape(-1, 2)
    covered_mask = np.zeros(len(populations), dtype=bool)
    for i, coords in enumerate(setup):
        indices = city_tree.query_ball_point(coords, ppos[i])
        if len(indices) >= 3:
            covered_mask[indices] = True
    return int(populations[covered_mask].sum())
