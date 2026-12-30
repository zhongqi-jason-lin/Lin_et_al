"""The test of the genotype over repeated visits (Fig. 3, fig. S3): a linear mixed model with a random intercept per mouse. It is fitted by
REML with Kenward and Roger's covariance and degrees of freedom (the F-test of R's pbkrtest)."""
import numpy as np
from scipy import stats
from scipy.optimize import minimize


def reml_variances(y, X, Z):
    """REML estimates (between groups, residual) of y = X b + Z u + e with independent u and e"""
    n, p = X.shape
    ZZ = Z @ Z.T

    def minus_log_likelihood(variances):
        S = variances[0] * ZZ + variances[1] * np.eye(n)
        half = np.linalg.cholesky(S)
        Si = np.linalg.inv(S)
        XtSiX = X.T @ Si @ X
        r = y - X @ np.linalg.solve(XtSiX, X.T @ Si @ y)
        return 0.5 * (2 * np.log(np.diag(half)).sum() + np.linalg.slogdet(XtSiX)[1] + r @ Si @ r)
    r0 = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    v0 = max(float(r0 @ r0) / max(n - p, 1), 1e-8)
    fits = [minimize(minus_log_likelihood, start, method="L-BFGS-B", bounds=[(0.0, None), (1e-10 * v0, None)])
            for start in ((0.5 * v0, 0.5 * v0), (0.05 * v0, v0), (v0, 0.1 * v0))]
    return min(fits, key=lambda f: f.fun).x


def f_test(y, X, Z, L):
    """(P, F, numerator and denominator degrees of freedom) of L' b = 0 in y = X b + Z u + e"""
    y = np.asarray(y, float)
    y = y / (float(np.std(y)) or 1.0)
    n, count = X.shape[0], L.shape[1]
    between, residual = reml_variances(y, X, Z)
    G = [Z @ Z.T, np.eye(n)]
    Si = np.linalg.inv(between * G[0] + residual * G[1])
    Phi = np.linalg.inv(X.T @ Si @ X)
    b = Phi @ X.T @ Si @ y
    SiX = Si @ X
    P = [SiX.T @ g @ SiX for g in G]
    Q = [[SiX.T @ g @ Si @ h @ SiX for h in G] for g in G]
    projection = Si - SiX @ Phi @ SiX.T
    W = np.linalg.inv([[0.5 * np.trace(projection @ g @ projection @ h) for h in G] for g in G])
    U = sum(W[i, j] * (Q[i][j] - P[i] @ Phi @ P[j]) for i in (0, 1) for j in (0, 1))
    adjusted = Phi + 2 * Phi @ U @ Phi
    Theta = L @ np.linalg.inv(L.T @ Phi @ L) @ L.T
    M = [Theta @ Phi @ P[i] @ Phi for i in (0, 1)]
    A1 = sum(W[i, j] * np.trace(M[i]) * np.trace(M[j]) for i in (0, 1) for j in (0, 1))
    A2 = sum(W[i, j] * np.trace(M[i] @ M[j]) for i in (0, 1) for j in (0, 1))
    B = (A1 + 6 * A2) / (2 * count)
    g = ((count + 1) * A1 - (count + 4) * A2) / ((count + 2) * A2) if A2 > 0 else 0.0
    c = 3 * count + 2 * (1 - g)
    c1, c2, c3 = g / c, (count - g) / c, (count + 2 - g) / c
    E = 1 / (1 - A2 / count)
    V = (2 / count) * (1 + c1 * B) / ((1 - c2 * B) ** 2 * (1 - c3 * B))
    df = 4 + (count + 2) / (count * V / (2 * E ** 2) - 1)
    Lb = L.T @ b
    F = df / (E * (df - 2)) * float(Lb @ np.linalg.solve(L.T @ adjusted @ L, Lb)) / count
    return float(stats.f.sf(F, count, df)), F, count, float(df)


def condition_test(table):
    """f_test of the genotype in y ~ genotype + visit + (1 | mouse). table: columns y, condition, sample (visit), animal"""
    import patsy
    X = patsy.dmatrix("C(condition) + C(sample)", table, return_type="dataframe")
    Z = patsy.dmatrix("0 + C(animal)", table, return_type="dataframe").to_numpy()
    tested = [k for k, name in enumerate(X.columns) if name.startswith("C(condition)")]
    L = np.zeros((X.shape[1], len(tested)))
    L[tested, range(len(tested))] = 1.0
    return f_test(table["y"], X.to_numpy(), Z, L)
