# Optimization Methods

University coursework for the **Optimization Methods** course, implemented in Python.

## Repository Contents

### Lab 1: Single-Variable Optimization
Research and performance analysis of one-dimensional search algorithms, including convergence and efficiency measurements:
* Golden Section Search
* Dichotomy Method
* Ternary Search

### Lab 2: Multivariate Optimization
Research and performance comparison of gradient-based and direct search methods for finding the minimum of functions of several variables:
* Gradient Descent (Classic & Steepest Descent / Cauchy)
* Hooke–Jeeves Method
* Modified Simplex Method (Nelder–Mead)

### Lab 3: Evolutionary & Swarm Algorithms
Solving the maximum coverage problem ($N = 10^5$ clustered cities, 20 coverage circles) using `scipy.spatial.cKDTree` for two objectives—maximizing the number of covered cities (`fitness1`) and maximizing covered population (`fitness2`):
* **Density-Guided Greedy Search** (`greedy.py`) — stochastic baseline heuristic weighted by local city/population density
* **Artificial Bee Colony** (`bee_swarm.py`) — swarm optimization with employed/onlooker phases and stagnation limit
* **Genetic Algorithm** (`genetic.py`) — configurable tournament/roulette selection, uniform/arithmetic crossover, and random/Gaussian mutation

### Final project: Bayesian Optimization
From-scratch implementation of Gaussian Process **Bayesian Optimization** (`Bayesian_Optimization`) for black-box multivariate functions:
* **Covariance Kernels:** RBF, Matérn 5/2 (`bayesian_opt.py`)
* **Acquisition Functions:** Expected Improvement (`ei`), Probability of Improvement (`pi`)
* **Test Benchmarks** (`benchmarks.py`): Ackley, Rosenbrock, Schwefel, and Needle-in-a-Haystack functions with 3D surrogate surface and 2D uncertainty visualization (`main.py`)

## Project Structure

```text
├── opt_lab1.py             # Single-variable optimization methods
├── opt_lab2.py             # Multivariate optimization methods
├── opt_lab3/               # Evolutionary & swarm coverage algorithms
│   ├── generate_data.py    # Generates clustered cities_data.csv and ppo.csv
│   ├── fitness.py          # KD-tree objective functions (fitness1, fitness2)
│   ├── greedy.py           # Density-guided greedy algorithms
│   ├── bee_swarm.py        # Artificial Bee Colony implementation
│   ├── genetic.py          # Genetic Algorithm implementation
│   └── main.py             # Benchmark runner & coverage visualization
└── final/                    # Bayesian Optimization course project
    ├── bayesian_opt.py     # Gaussian Process & acquisition functions
    ├── benchmarks.py       # Test functions (Ackley, Rosenbrock, Schwefel, Needle)
    └── main.py             # Experiment runner & 3D/2D surrogate plots
