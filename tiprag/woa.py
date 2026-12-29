"""Binary feature selection with the Whale Optimization Algorithm and Naive Bayes (Eq. 1 of the paper)."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB


def grouped_folds(y, groups):
    """Five folds in which a symptom phrase is never in both the fitting and the validation part."""
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(y, y, groups))


def cv_accuracy(X, y, folds):
    """Mean cross-validated accuracy of Gaussian Naive Bayes."""
    return float(np.mean([(GaussianNB().fit(X[a], y[a]).predict(X[b]) == y[b]).mean() for a, b in folds]))


def select_features(X, y, folds, agents=50, iterations=30, seed=0):
    """Search for the feature mask with the highest cross-validated accuracy.

    Positions are continuous in [-1, 1]; a feature is kept when its coordinate is positive.
    Returns the boolean mask and the best fitness after each iteration.
    """
    rng = np.random.default_rng(seed)
    dims = X.shape[1]
    position = rng.uniform(-1, 1, (agents, dims))
    best_fitness, best, history = -1, None, []
    for t in range(iterations + 1):
        for i in range(agents):
            mask = position[i] > 0
            fitness = cv_accuracy(X[:, mask], y, folds) if mask.any() else 0
            if fitness > best_fitness:
                best_fitness, best = fitness, position[i].copy()
        history.append(best_fitness)
        if t == iterations:
            break
        a = 2 - 2 * t / iterations  # falls from 2 to 0: exploration first, then exploitation
        for i in range(agents):
            A = 2 * a * rng.random() - a
            C = 2 * rng.random()
            if rng.random() < 0.5:  # encircle the best whale, or explore around a random one
                reference = best if abs(A) < 1 else position[rng.integers(agents)]
                position[i] = reference - A * np.abs(C * reference - position[i])
            else:  # spiral towards the best whale
                l = rng.uniform(-1, 1)
                position[i] = np.abs(best - position[i]) * np.exp(l) * np.cos(2 * np.pi * l) + best
        position = np.clip(position, -1, 1)
    return best > 0, history
