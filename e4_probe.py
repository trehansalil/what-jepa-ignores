"""Linear probes: standardise on train, pick regularisation on validation, refit, score test."""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

CS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
ALPHAS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e5]


def standardise(train, *others):
    mu = train.mean(0)
    sd = train.std(0)
    sd[sd < 1e-6] = 1.0
    return [((a - mu) / sd).astype(np.float32) for a in (train, *others)]


def classify(x, y, is_test, seed=0):
    xtr, xte, ytr, yte = x[~is_test], x[is_test], y[~is_test], y[is_test]
    rng = np.random.default_rng(seed)
    val = np.zeros(len(ytr), bool)
    for c in np.unique(ytr):
        ids = rng.permutation(np.flatnonzero(ytr == c))
        val[ids[:max(1, len(ids) // 5)]] = True
    a, b = standardise(xtr[~val], xtr[val])
    scores = []
    for c in CS:
        clf = LogisticRegression(C=c, max_iter=300, tol=1e-3).fit(a, ytr[~val])
        scores.append(clf.score(b, ytr[val]))
        if len(scores) > 2 and scores[-1] < scores[-2] < scores[-3]:
            break  # validation accuracy fell twice in a row
    c = CS[int(np.argmax(scores))]
    a, b = standardise(xtr, xte)
    clf = LogisticRegression(C=c, max_iter=600, tol=1e-4).fit(a, ytr)
    return {"accuracy": 100 * float((clf.predict(b) == yte).mean()), "reg": c,
            "n_train": len(ytr), "n_test": len(yte), "n_iter": int(clf.n_iter_.max())}


def regress(x, y, seed, n_train):
    """y: (n, 2) position indices 0..31. Split is a seeded permutation of the pool.

    rmse is the root mean squared Euclidean distance, as in E1; mae is per coordinate."""
    perm = np.random.default_rng(100 + seed).permutation(len(y))
    tr, te = perm[:n_train], perm[n_train:]
    nval = n_train // 5
    va, fit = tr[:nval], tr[nval:]
    a, b = standardise(x[fit], x[va])
    mse = [((Ridge(alpha=al, solver="cholesky").fit(a, y[fit]).predict(b) - y[va]) ** 2).mean()
           for al in ALPHAS]
    al = ALPHAS[int(np.argmin(mse))]
    a, b = standardise(x[tr], x[te])
    pred = Ridge(alpha=al, solver="cholesky").fit(a, y[tr]).predict(b)
    err = pred - y[te]
    r2 = 1 - (err ** 2).sum(0) / ((y[te] - y[te].mean(0)) ** 2).sum(0)
    base = y[tr].mean(0) - y[te]
    return {"r2": float(r2.mean()), "r2_x": float(r2[0]), "r2_y": float(r2[1]),
            "rmse": float(np.sqrt((err ** 2).sum(1).mean())), "mae": float(np.abs(err).mean()),
            "mean_guess_rmse": float(np.sqrt((base ** 2).sum(1).mean())), "reg": al,
            "n_train": len(tr), "n_test": len(te)}
