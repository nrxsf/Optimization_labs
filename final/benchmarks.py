import numpy as np


def G_ackley(x):
    x1, x2 = x
    term1 = -20 * np.exp(-0.2 * np.sqrt(0.5 * (x1**2 + x2**2)))
    term2 = -np.exp(0.5 * (np.cos(2 * np.pi * x1) + np.cos(2 * np.pi * x2)))
    return term1 + term2 + np.e + 20


def G_rosenbrock(x):
    x1, x2 = x
    return (1 - x1)**2 + 100 * (x2 - x1**2)**2


def G_schwefel(x):
    x1, x2 = x
    term1 = x1 * np.sin(np.sqrt(np.abs(x1)))
    term2 = x2 * np.sin(np.sqrt(np.abs(x2)))
    return 837.9658 - (term1 + term2)


def G_needle(x):
    x1, x2 = x
    return -100 * np.exp(-150 * ((x1 - 3)**2 + (x2 - 3)**2))


BENCHMARKS = [
    {
        'name': 'Ackley',
        'func': G_ackley,
        'bounds': np.array([[-5.0, 5.0], [-5.0, 5.0]]),
        'l': 1.0,
        'sigma': 50.0,
        'n_iters': 30,
        'acq_type': 'ei',
    },
    {
        'name': 'Rosenbrock',
        'func': G_rosenbrock,
        'bounds': np.array([[-5.0, 5.0], [-5.0, 5.0]]),
        'l': 1.0,
        'sigma': 50.0,
        'n_iters': 30,
        'acq_type': 'ei',
    },
    {
        'name': 'Schwefel',
        'func': G_schwefel,
        'bounds': np.array([[-600.0, 600.0], [-600.0, 600.0]]),
        'l': 70.0,
        'sigma': 600.0,
        'n_iters': 50,
        'acq_type': 'ei',
    },
    {
        'name': 'Needle-in-a-Haystack',
        'func': G_needle,
        'bounds': np.array([[-4.0, 4.0], [-4.0, 4.0]]),
        'l': 1.0,
        'sigma': 50.0,
        'n_iters': 50,
        'acq_type': 'ei',
    },
]
