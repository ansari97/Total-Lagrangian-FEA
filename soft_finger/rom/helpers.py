import numpy as np

def proj_error(V, S, M=None):
    """Relative projection error. With M: M-orthogonal projection, errors in the M-norm."""
    if M is None:
        D_proj = V @ (V.T @ S)
        return np.linalg.norm(S - D_proj) / np.linalg.norm(S)
    D_proj = V @ (V.T @ (M @ S))
    E = S - D_proj
    return np.sqrt(np.sum(E * (M @ E)) / np.sum(S * (M @ S)))

def tip_proj_error(V, S, rows, M=None):
    """Relative projection error at the given rows (e.g. the tip), projecting the full field.
    With M: M-orthogonal projection (for an M-orthonormal basis)."""
    q = V.T @ S if M is None else V.T @ (M @ S)   # reduced coordinates from the whole body
    tip_proj = V[rows, :] @ q                     # reconstruct only the requested rows
    tip_true = S[rows, :]
    return np.linalg.norm(tip_true - tip_proj) / np.linalg.norm(tip_true)

def get_chol_sigma_rank_U(S, M):
    L = np.linalg.cholesky(M)
    Y = L.T@S

    U, sigma, Vh = np.linalg.svd(Y, full_matrices=False)

    rank = np.sum(sigma > 1e-12 * sigma[0])

    sigma = sigma[:rank]

    return L, sigma, rank, U


def weighted_POD_basis(S, M, r):
    L, _,  U = get_chol_sigma_rank_U(S, M)

    rank = np.linalg.matrix_rank(S)

    if r>rank:
        raise ValueError(f"{r} is greater than the snaphot rank  {rank}.")

    return np.linalg.inv(L).T @ U[:, :r]

def report(V, X, runs, ends, M):
    print("all runs:", proj_error(V, X, M))
    starts = np.concatenate([[0], ends[:-1]])
    for name, s, e in zip(runs, starts, ends):
        print(f"{name:20s} {proj_error(V, X[:, s:e], M):.3e}")
