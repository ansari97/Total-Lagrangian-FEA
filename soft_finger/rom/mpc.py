import cvxpy as cp

def build_linear_mpc(Ad, Bd, Cy, y_eq, N, Wy, Wu, Wdu, u_min, u_max):
    nx, nu = Bd.shape
    x0_p    = cp.Parameter(nx)                     # measured state (deviation)
    yref_p  = cp.Parameter((Cy.shape[0], N))       # reference window (m)
    uprev_p = cp.Parameter(nu)                     # last applied input

    X  = cp.Variable((nx, N + 1))                  # predicted states
    U  = cp.Variable((nu, N))                      # inputs to optimize
    E  = cp.Variable((Cy.shape[0], N))             # tracking errors (mm)
    dU = cp.Variable((nu, N))                      # input changes

    cost = 0
    cons = [X[:, 0] == x0_p]
    for k in range(N):
        cons += [X[:, k + 1] == Ad @ X[:, k] + Bd @ U[:, k],
                 E[:, k] == 1e3 * (y_eq + Cy @ X[:, k + 1] - yref_p[:, k]),
                 dU[:, k] == U[:, k] - (uprev_p if k == 0 else U[:, k - 1]),
                 U[:, k] >= u_min, U[:, k] <= u_max]
        cost += (cp.quad_form(E[:, k], Wy) + cp.quad_form(U[:, k], Wu)
                 + cp.quad_form(dU[:, k], Wdu))

    prob = cp.Problem(cp.Minimize(cost), cons)
    return prob, x0_p, yref_p, uprev_p, U, X