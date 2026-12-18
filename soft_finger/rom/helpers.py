import numpy as np
import itertools
import warnings
import cvxpy as cp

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


# def weighted_POD_basis(S, M, r):
#     L, _,  U = get_chol_sigma_rank_U(S, M)

#     rank = np.linalg.matrix_rank(S)

#     if r>rank:
#         raise ValueError(f"{r} is greater than the snaphot rank  {rank}.")

#     return np.linalg.inv(L).T @ U[:, :r]

def report(V, X, runs, ends, M):
    print("all runs:", proj_error(V, X, M))
    starts = np.concatenate([[0], ends[:-1]])
    for name, s, e in zip(runs, starts, ends):
        print(f"{name:20s} {proj_error(V, X[:, s:e], M):.3e}")


def solve_opinf(Q, Qd, Qdd, B_hat, inputs_U, f_body_hat, lambda1, lambda2, damping="lin"):

    r = Q.shape[0]
    
    # scale displacements and velocities
    s_q = np.abs(Q).max()
    s_v = np.abs(Qd).max()

    Qs = Q/s_q
    Qds = Qd/s_v

    # get products
    i, j = np.triu_indices(r)
    Q2 = Qs[i] * Qs[j]

    i3, j3, k3 = np.array(list(itertools.combinations_with_replacement(range(r), 3))).T
    Q3 = Qs[i3] * Qs[j3] * Qs[k3]

    # if damping == "nonlin":
    #     Q

    # stack matrices
    Phi = np.vstack([Qs, Q2, Q3, Qds])
    n_q2 = Q2.shape[0]
    n_q3 = Q3.shape[0]
    p = r + n_q2 + n_q3 + r

    # RHS 
    R = B_hat@inputs_U + f_body_hat.reshape(-1, 1) - Qdd

    # Regularization
    reg = np.concatenate([
        np.full(r,    np.sqrt(lambda1)),   # Qs  -> K1
        np.full(n_q2, np.sqrt(lambda2)),   # Q2  -> K2
        np.full(n_q3, np.sqrt(lambda2)),   # Q3  -> K3
        np.full(r,    np.sqrt(lambda1)),   # Qds -> C1
    ])
    G = np.diag(reg) 

    # augmented least-squares system
    A    = np.vstack([Phi.T, G])                  # (n_s + p) x p
    Bmat = np.vstack([R.T, np.zeros((p, r))])     # (n_s + p) x r

    # least squares
    X, res, rank, sv = np.linalg.lstsq(A, Bmat, rcond=None)
    O_s = X.T

    rel_res = np.linalg.norm(O_s @ Phi - R) / np.linalg.norm(R)

    # if rank<p:
    #     warnings.warn(f"Problem is rank deficient, {rank}<{p}")

    cond = sv[0] / sv[-1]

    if cond >1e12:
        warnings.warn(f"Condition number {cond} is greater than 1e12")

    # get reduced tensors
    K1 = O_s[:, :r] / s_q
    K2 = O_s[:, r:r+n_q2] / s_q**2
    K3 = O_s[:, r+n_q2 : r+n_q2+n_q3] / s_q**3
    C1 = O_s[:, -r:] / s_v

    C2 = None
    C3 = None

    info = {"residuals": res, "relative_res": rel_res, "rank": rank, "sv": sv, "idx2": (i, j), "idx3": (i3, j3, k3)}

    ops = {"K1": K1, "K2": K2, "K3": K3, "C1": C1}

    return ops, info

def rom_force(q, qd, rom):
    """Reduced internal force for one state: q, qd are vectors of length r."""
    i, j = rom["idx2"]
    i3, j3, k3 = rom["idx3"]
    q2 = q[i] * q[j]
    q3 = q[i3] * q[j3] * q[k3]
    f = rom["K1"] @ q + rom["K2"] @ q2 + rom["K3"] @ q3 + rom["C1"] @ qd
    if rom.get("C2") is not None:
        f = f + rom["C2"] @ np.kron(q, qd)
    if rom.get("C3") is not None:
        f = f + rom["C3"] @ np.kron(q2, qd)
    return f


def dfdq(q, rom):
    """Jacobian of the reduced internal force with respect to q (linear damping)."""
    r = q.size
    i, j = rom["idx2"]
    i3, j3, k3 = rom["idx3"]
    m2 = np.arange(i.size)
    m3 = np.arange(i3.size)

    P2 = np.zeros((i.size, r))
    np.add.at(P2, (m2, i), q[j])
    np.add.at(P2, (m2, j), q[i])

    P3 = np.zeros((i3.size, r))
    np.add.at(P3, (m3, i3), q[j3] * q[k3])
    np.add.at(P3, (m3, j3), q[i3] * q[k3])
    np.add.at(P3, (m3, k3), q[i3] * q[j3])

    return rom["K1"] + rom["K2"] @ P2 + rom["K3"] @ P3


def dfdv(q, rom):
    """Jacobian of the reduced internal force with respect to qd."""
    r = q.size
    J = rom["C1"].copy()
    if rom.get("C2") is not None:
        J = J + rom["C2"] @ np.kron(q[:, None], np.eye(r))
    if rom.get("C3") is not None:
        i, j = rom["idx2"]
        J = J + rom["C3"] @ np.kron((q[i] * q[j])[:, None], np.eye(r))
    return J


def residual(v, qn, vn, h, t_new, rom, u_at):
    """Backward-Euler residual for the new velocity v (reduced mass = I)."""
    q = qn + h * v
    rhs = rom["f_body_hat"] + rom["B_hat"] @ u_at(t_new)
    return (v - vn) / h + rom_force(q, v, rom) - rhs


def jacobian(v, qn, h, rom):
    """Derivative of the residual with respect to v."""
    q = qn + h * v
    return np.eye(q.size) / h + h * dfdq(q, rom) + dfdv(q, rom)


def newton_raphson(qn, vn, h, t_new, rom, u_at, max_iters=100, atol=1e-12, rtol=1e-10, tol=1e-10):
    """Solve the backward-Euler residual for the new velocity v."""
    v = vn.copy()
    for _ in range(max_iters):
        g = residual(v, qn, vn, h, t_new, rom, u_at)
        delta = np.linalg.solve(jacobian(v, qn, h, rom), -g)
        v = v + delta
        scale = np.linalg.norm((v - vn) / h) + np.linalg.norm(rom["f_body_hat"] + rom["B_hat"] @ u_at(t_new))
        if (np.linalg.norm(delta) < atol + rtol * np.linalg.norm(v)
                and np.linalg.norm(g) <= tol * scale):
            return v
    raise RuntimeError(f"Newton did not converge at t = {t_new}, residual: {np.linalg.norm(g)}, scale :{scale}")


def backward_euler(qn, vn, h, t_new, rom, u_at):
    """One backward-Euler step: returns q_{n+1}, v_{n+1}."""
    v = newton_raphson(qn, vn, h, t_new, rom, u_at)
    q = qn + h * v
    return q, v

def simulate(q0, v0, h, steps, rom, u_at, save_every=1):
    """Integrate the ROM; returns times, q and v at every save_every-th step."""
    q, v = q0.copy(), v0.copy()
    t_out, q_out, v_out = [], [], []
    for n in range(1, steps + 1):
        q, v = backward_euler(q, v, h, n * h, rom, u_at)
        if n % save_every == 0:
            t_out.append(n * h)
            q_out.append(q)
            v_out.append(v)
    return np.array(t_out), np.array(q_out).T, np.array(v_out).T
        
def poly_jacobians(q, idx2, idx3):
    """d q^(2)/dq and d q^(3)/dq at one state q (unique products)."""
    r = q.size
    i, j = idx2
    i3, j3, k3 = idx3
    m2, m3 = np.arange(i.size), np.arange(i3.size)
    P2 = np.zeros((i.size, r))
    np.add.at(P2, (m2, i), q[j])
    np.add.at(P2, (m2, j), q[i])
    P3 = np.zeros((i3.size, r))
    np.add.at(P3, (m3, i3), q[j3] * q[k3])
    np.add.at(P3, (m3, j3), q[i3] * q[k3])
    np.add.at(P3, (m3, k3), q[i3] * q[j3])
    return P2, P3


def solve_opinf_structured(Q, Qd, Qdd, B_hat, inputs_U, f_body_hat, lambda1, lambda2,
                           n_tangent=0):
    """OpInf with K1, C1 symmetric PSD and (optionally) PSD tangent stiffness
    at n_tangent training states sampled evenly in time."""
    r = Q.shape[0]

    # scale (one scalar each, so symmetry and definiteness are preserved)
    s_q = np.abs(Q).max()
    s_v = np.abs(Qd).max()
    Qs = Q / s_q
    Qds = Qd / s_v

    # unique products
    i, j = np.triu_indices(r)
    Q2 = Qs[i] * Qs[j]
    i3, j3, k3 = np.array(list(itertools.combinations_with_replacement(range(r), 3))).T
    Q3 = Qs[i3] * Qs[j3] * Qs[k3]

    # data matrix and right-hand side
    Phi = np.vstack([Qs, Q2, Q3, Qds])                      # p x n_s
    R = B_hat @ inputs_U + f_body_hat[:, None] - Qdd        # r x n_s

    # compress the data: ||Phi^T X - R^T|| = ||Rq X - Qq^T R^T|| + const
    Qq, Rq = np.linalg.qr(Phi.T)
    Rhs = Qq.T @ R.T
    c = np.abs(Rhs).max()             # normalize the data size (same optimum, better numerics)

    # unknowns (scaled operators)
    K1 = cp.Variable((r, r), symmetric=True)
    K2 = cp.Variable((r, Q2.shape[0]))
    K3 = cp.Variable((r, Q3.shape[0]))
    C1 = cp.Variable((r, r), symmetric=True)
    X = cp.vstack([K1, K2.T, K3.T, C1])

    objective = (cp.sum_squares(Rq @ X - Rhs / c)
                 + lambda1 * (cp.sum_squares(K1) + cp.sum_squares(C1))
                 + lambda2 * (cp.sum_squares(K2) + cp.sum_squares(K3)))
    constraints = [K1 >> 1e-5, C1 >> 1e-5]

    # PSD tangent stiffness at sampled training states (scaled coordinates)
    for n in np.linspace(0, Q.shape[1] - 1, n_tangent).astype(int):
        P2, P3 = poly_jacobians(Qs[:, n], (i, j), (i3, j3, k3))
        T = K1 + K2 @ P2 + K3 @ P3                          # tangent stiffness at q_n
        constraints.append(0.5 * (T + T.T) >> 0)

    problem = cp.Problem(cp.Minimize(objective), constraints)
    problem.solve(solver=cp.CLARABEL)
    if K1.value is None:
        raise RuntimeError(f"solver failed: status {problem.status}")

    # unscale
    ops = {"K1": c * K1.value / s_q,
           "K2": c * K2.value / s_q**2,
           "K3": c * K3.value / s_q**3,
           "C1": c * C1.value / s_v}

    O_s = c * np.hstack([K1.value, K2.value, K3.value, C1.value])
    rel_res = np.linalg.norm(O_s @ Phi - R) / np.linalg.norm(R)

    info = {"status": problem.status, "relative_res": rel_res,
            "idx2": (i, j), "idx3": (i3, j3, k3)}
    return ops, info