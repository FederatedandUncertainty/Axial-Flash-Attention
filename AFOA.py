import numpy as np
import time


def AFOA(X, fname, xmin, xmax, Max_iter):
    # African Bison Optimization Algorithm
    start_time = time.time()
    pop_size, dim = X.shape

    # Fitness evaluation
    Fitness = np.array([fname(ind) for ind in X])

    # History of best fitness
    fitness_curve = np.zeros(Max_iter)

    # Split population equally (male / female)
    half = pop_size // 2
    male_idx = np.arange(half)
    female_idx = np.arange(half, pop_size)

    # Best and worst initial solutions
    best_idx = np.argmin(Fitness)
    best = X[best_idx].copy()
    best_fit = Fitness[best_idx]

    worst_idx = np.argmax(Fitness)
    worst = X[worst_idx].copy()

    Threshold_1 = 0.5
    Threshold_2 = 0.4

    for t in range(Max_iter):
        S = 2 * np.sin((3 * (t) / (2 * Max_iter)) * np.pi)  # Eq. (4)
        Q = np.cos(-((Max_iter - t) / Max_iter) * np.pi / 2)  # Eq. (5)

        r = np.random.rand()  # Eq. (decision param)

        for i in range(pop_size):
            R1 = np.random.rand()
            R2 = np.random.rand()
            R3 = np.random.rand()
            R4 = np.random.rand()
            R5 = np.random.rand()
            R6 = np.random.rand()
            R7 = np.random.rand()
            R8 = np.random.rand()
            R9 = np.random.rand()
            R10 = np.random.rand()

            if abs(S) < Threshold_1:
                # Foraging Behavior - Eq. (6) and Eq. (7)
                A = np.cos(((Fitness[i] / (best_fit + 1e-10)) * np.pi)) * R3
                X[i] = (X[i] * S) + A * ((xmax - xmin) * R1) * (R2 ** 3)

            else:
                if Q < Threshold_2:
                    # Bathing Behavior - Eq. (8)
                    exp_term = np.exp((R5 * Q ** 5))
                    X[i] = 2 * (best - X[i]) * R4 + exp_term * np.cos(Q * 2 * np.pi)

                else:
                    if r > 0.6:
                        # Jousting behavior - Eq. (10)
                        J = best - ((np.random.rand(dim) + X[i]) / 2) * \
                            (np.cos(X[i]) + np.sin(X[i])) * (R6 ** 5)
                        X[i] = best - J * R7

                    elif 0.1 < r < 0.6:
                        # Mating behavior (Male + Female) - Eq. (12,14)
                        if i in male_idx:
                            MM = np.cos(Fitness[i] / (Fitness[best_idx] + 1e-10))
                            X[i] = X[i] + np.sin(2 * np.pi * R8) * R3 * MM * (best - X[i])
                        else:
                            MF = np.sin(Fitness[i] / (Fitness[worst_idx] + 1e-10))
                            X[i] = X[i] + np.cos(2 * np.pi * R9) * R9 * MF * (worst - X[i])
                    else:
                        # Eliminating behavior - Eq. (15)
                        X[i] = xmin + R10 * (xmax - xmin)

        # Apply bounds
        X = np.clip(X, xmin, xmax)
        # Update fitness
        Fitness = np.array([fname(ind) for ind in X])
        # Store best
        best_idx = np.argmin(Fitness)
        if Fitness[best_idx] < best_fit:
            best_fit = Fitness[best_idx].copy()
            best = X[best_idx].copy()
        fitness_curve[t] = best_fit
    time_taken = time.time() - start_time
    return best_fit, fitness_curve, best, time_taken
