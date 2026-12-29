import numpy as np
import time



def TDO(X, fitness, lowerbound, upperbound, Max_iterations):
    # Tasmanian Devil Optimization (TDO)
    [SearchAgents, dimension] = X.shape

    fit = np.array([fitness(xi) for xi in X])

    # Initialize the best solution
    best, location = np.min(fit), np.argmin(fit)
    Xbest = X[location, :]
    fbest = best
    convergence = np.zeros(Max_iterations)
    ct = time.time()

    # Main loop
    for t in range(Max_iterations):
        # Update the global best (fbest)
        best, location = np.min(fit), np.argmin(fit)
        if best < fbest:
            fbest = best
            Xbest = X[location, :]

        # PHASE 1: Hunting Feeding
        for i in range(SearchAgents):
            Pr = np.random.rand()
            if Pr > 0.5:
                # STRATEGY 1: FEEDING BY EATING CARRION (EXPLORATION PHASE)
                k = np.random.randint(0, SearchAgents)
                if k == i:
                    k = i + 1
                    if k >= SearchAgents:
                        k = 0
                C_i = X[k, :]
                F_Ci = fit[k]

                I = round(1 + np.random.rand())
                X_new = X[i, :] + np.random.rand(dimension) * (C_i - I * X[i, :])
                X_new = np.maximum(X_new, lowerbound)
                X_new = np.minimum(X_new, upperbound)

                f_new = fitness(X_new)
                if f_new <= fit[i]:
                    X[i, :] = X_new[i]
                    fit[i] = f_new
                # END STRATEGY 1: FEEDING BY EATING CARRION (EXPLORATION PHASE)
            else:
                # STRATEGY 2: FEEDING BY EATING PREY (EXPLOITATION PHASE)
                k = np.random.randint(0, SearchAgents)
                if k == i:
                    k = i + 1
                    if k >= SearchAgents:
                        k = 0
                P_i = X[k, :]
                F_Pi = fit[k]

                I = round(1 + np.random.rand())
                X_new = X[i, :] + np.random.rand(dimension) * (P_i - I * X[i, :])
                X_new = np.maximum(X_new, lowerbound)
                X_new = np.minimum(X_new, upperbound)

                f_new = fitness(X_new)
                if f_new <= fit[i]:
                    X[i, :] = X_new[i]
                    fit[i] = f_new

                R = 0.01 * (1 - t / Max_iterations)
                X_new = X[i, :] + (-R + 2 * R * np.random.rand(dimension)) * X[i, :]
                X_new = np.maximum(X_new, lowerbound)
                X_new = np.minimum(X_new, upperbound)

                f_new = fitness(X_new)
                if f_new <= fit[i]:
                    X[i, :] = X_new[i]
                    fit[i] = f_new
                # END STRATEGY 2: FEEDING BY EATING PREY (EXPLOITATION PHASE)

        convergence[t] = np.min(fit)
    ct = time.time() - ct
    return fbest, convergence, Xbest,ct