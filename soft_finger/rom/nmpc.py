import numpy as np
import casadi as ca


def make_force_function(rom):
    """CasADi function f(q, v) for the reduced internal force (same terms as rom_force)."""
    r = rom["K1"].shape[0]
    q = ca.SX.sym("q", r)
    v = ca.SX.sym("v", r)
    i, j = rom["idx2"]
    i3, j3, k3 = rom["idx3"]
    q2 = ca.vertcat(*[q[int(a)] * q[int(b)] for a, b in zip(i, j)])
    q3 = ca.vertcat(*[q[int(a)] * q[int(b)] * q[int(c)] for a, b, c in zip(i3, j3, k3)])
    f = (ca.DM(rom["K1"]) @ q + ca.DM(rom["K2"]) @ q2
         + ca.DM(rom["K3"]) @ q3 + ca.DM(rom["C1"]) @ v)
    return ca.Function("f_int", [q, v], [f])


def build_nmpc(rom, N, dt_c, n_sub, Wy, Wu, Wdu, u_min, u_max):
    """Nonlinear MPC with the ROM as prediction model (multiple shooting,
    implicit-midpoint substeps). Built once; re-solved with new parameters."""
    r = rom["K1"].shape[0]
    f = make_force_function(rom)
    B = ca.DM(rom["B_hat"])
    g = ca.DM(rom["f_body_hat"])
    Vt = ca.DM(rom["V_tip"][[0, 2]])
    et = ca.DM(rom["e_ref_tip"][[0, 2]])
    Wy, Wu, Wdu = ca.DM(Wy), ca.DM(Wu), ca.DM(Wdu)
    h = dt_c / n_sub
    n_pts = N * n_sub + 1

    opti = ca.Opti()
    Q = opti.variable(r, n_pts)           # predicted reduced positions
    V = opti.variable(r, n_pts)           # predicted reduced velocities
    U = opti.variable(2, N)               # inputs, one per control period

    q0_p = opti.parameter(r)              # measured state
    v0_p = opti.parameter(r)
    yref_p = opti.parameter(2, N)         # reference window (m)
    uprev_p = opti.parameter(2)           # last applied input

    opti.subject_to(Q[:, 0] == q0_p)
    opti.subject_to(V[:, 0] == v0_p)

    cost = 0
    for k in range(N):
        for s in range(n_sub):            # implicit-midpoint substeps, input held
            j = k * n_sub + s
            qm = 0.5 * (Q[:, j] + Q[:, j + 1])
            vm = 0.5 * (V[:, j] + V[:, j + 1])
            opti.subject_to(Q[:, j + 1] == Q[:, j] + h * vm)
            opti.subject_to(V[:, j + 1] == V[:, j] + h * (B @ U[:, k] + g - f(qm, vm)))

        y = et + Vt @ Q[:, (k + 1) * n_sub]          # tip at the end of period k
        e = 1e3 * (y - yref_p[:, k])                  # mm
        du = U[:, k] - (uprev_p if k == 0 else U[:, k - 1])
        cost += e.T @ Wy @ e + U[:, k].T @ Wu @ U[:, k] + du.T @ Wdu @ du
        opti.subject_to(opti.bounded(ca.DM(u_min), U[:, k], ca.DM(u_max)))

    opti.minimize(cost)
    opti.solver("ipopt", {"print_time": False},
                {"print_level": 0, "sb": "yes", "max_iter": 100, "tol": 1e-6})

    return {"opti": opti, "Q": Q, "V": V, "U": U, "q0": q0_p, "v0": v0_p,
            "yref": yref_p, "uprev": uprev_p, "N": N, "n_sub": n_sub}


def solve_nmpc(m, q0, v0, yref, uprev, guess=None):
    """Set parameters, warm start, solve. Returns (U, Q, V, ok, iterations)."""
    opti = m["opti"]
    opti.set_value(m["q0"], q0)
    opti.set_value(m["v0"], v0)
    opti.set_value(m["yref"], yref)
    opti.set_value(m["uprev"], uprev)
    if guess is not None:
        opti.set_initial(m["U"], guess["U"])
        opti.set_initial(m["Q"], guess["Q"])
        opti.set_initial(m["V"], guess["V"])
    try:
        sol = opti.solve()
        get, ok = sol.value, True
    except RuntimeError:
        get, ok = opti.debug.value, False
    iters = opti.stats().get("iter_count", -1)
    return get(m["U"]), get(m["Q"]), get(m["V"]), ok, iters


def shift_guess(U, Q, V, n_sub):
    """Previous solution moved forward by one control period (warm start)."""
    U_s = np.hstack([U[:, 1:], U[:, -1:]])
    Q_s = np.hstack([Q[:, n_sub:], np.repeat(Q[:, -1:], n_sub, axis=1)])
    V_s = np.hstack([V[:, n_sub:], np.repeat(V[:, -1:], n_sub, axis=1)])
    return {"U": U_s, "Q": Q_s, "V": V_s}