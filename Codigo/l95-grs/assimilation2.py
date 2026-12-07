import numpy as np


def gaspari_cohn(dist, r_loc):
    """Función de localización de Gaspari-Cohn con soporte compacto en [0, 2*r_loc]."""
    z = np.abs(dist) / r_loc
    w = np.zeros_like(z, dtype=float)

    m1 = z <= 1.0
    z1 = z[m1]
    w[m1] = (
        1.0
        - (5.0 / 3.0) * z1**2
        + (5.0 / 8.0) * z1**3
        + 0.5 * z1**4
        - 0.25 * z1**5
    )

    m2 = (z > 1.0) & (z < 2.0)
    z2 = z[m2]
    w[m2] = (
        4.0
        - 5.0 * z2
        + (5.0 / 3.0) * z2**2
        + (5.0 / 8.0) * z2**3
        - 0.5 * z2**4
        + (1.0 / 12.0) * z2**5
        - 2.0 / (3.0 * z2)
    )
    return w


def build_loc_weights(G, obs_cells, r_loc):
    """Precalcula matriz (G, P) de pesos espaciales periódicos para cada celda."""
    grid = np.arange(G)[:, None]
    obs_c = np.asarray(obs_cells)[None, :]
    diff = np.abs(grid - obs_c)
    dist = np.minimum(diff, G - diff)
    return gaspari_cohn(dist, r_loc)


def letkf_cycle(E_forecast, y, H, R_inv, G, obs_cells, r_loc=4.0, lam=1.04):
    """ETKF con localización espacial por celda (LETKF) e inflación multiplicativa."""
    M, N = E_forecast.shape
    y = np.asarray(y).reshape(-1, 1)
    ones = np.ones((N, 1))
    identity = np.eye(N)

    x_mean = (E_forecast @ ones) / N
    A = E_forecast - x_mean @ ones.T

    HE = np.column_stack([H(E_forecast[:, n]) for n in range(N)])
    y_mean = (HE @ ones) / N
    Y = HE - y_mean @ ones.T
    innov = y - y_mean

    r_inv_diag = np.diag(R_inv)
    loc_weights = build_loc_weights(G, obs_cells, r_loc)  # (G, P)

    E_analysis = np.empty_like(E_forecast)

    for g in range(G):
        idx_g = [v * G + g for v in range(6)]
        w_loc = loc_weights[g]
        active = w_loc > 1e-12

        Y_loc = Y[active]
        r_loc_inv = w_loc[active] * r_inv_diag[active]
        innov_loc = innov[active]

        YR = Y_loc.T * r_loc_inv
        C = (N - 1) * identity + YR @ Y_loc
        weights = np.linalg.solve(C, YR @ innov_loc)

        eigvals, eigvecs = np.linalg.eigh(0.5 * (C + C.T))
        transform = eigvecs @ np.diag(np.sqrt(N - 1) / np.sqrt(eigvals)) @ eigvecs.T

        x_g = x_mean[idx_g] + A[idx_g] @ weights
        A_g = lam * (A[idx_g] @ transform)
        E_analysis[idx_g] = x_g @ ones.T + A_g

    return E_analysis


def local_ienks_cycle(
    E0,
    M_step,
    H_list,
    y_list,
    R_inv_list,
    G,
    obs_cells,
    L,
    S,
    r_loc=4.0,
    eps=1e-4,
    lam=1.04,
    tol=1e-3,
    j_max=5,
    U=None,
):
    """IEnKS-Bundle (SDA + Gauss-Newton) con localización espacial Gaspari-Cohn e inflación."""
    M, N = E0.shape
    assert 1 <= S <= L, f"Se requiere 1 <= S <= L, recibido S={S}, L={L}"

    ones = np.ones((N, 1))
    identity = np.eye(N)
    if U is None:
        U = identity.copy()

    x0_0 = (E0 @ ones) / N
    A0 = E0 - x0_0 @ ones.T

    loc_weights = build_loc_weights(G, obs_cells, r_loc)  # (G, P)
    active_masks = [loc_weights[g] > 1e-12 for g in range(G)]
    idx_cells = [[v * G + g for v in range(6)] for g in range(G)]

    W_local = np.zeros((G, N))
    hess_gn = np.broadcast_to((N - 1) * identity, (G, N, N)).copy()
    x0 = x0_0.copy()

    for j in range(1, j_max + 1):
        for g in range(G):
            idx_g = idx_cells[g]
            x0[idx_g, 0] = x0_0[idx_g, 0] + A0[idx_g] @ W_local[g]

        x0[G:, 0] = np.maximum(0.0, x0[G:, 0])
        E_curr = x0 @ ones.T + eps * A0

        grad_obs = np.zeros((G, N))
        hess_obs = np.zeros((G, N, N))

        for k in range(1, L + 1):
            E_next = np.empty_like(E_curr)
            for n in range(N):
                E_next[:, n] = M_step(E_curr[:, n], k - 1, k)
            E_curr = E_next

            if k >= (L - S + 1) and y_list[k - 1] is not None:
                H_k = H_list[k - 1]
                y_k = y_list[k - 1].reshape(-1, 1)
                r_inv_diag = np.diag(R_inv_list[k - 1])

                HE_k = np.column_stack([H_k(E_curr[:, n]) for n in range(N)])
                y_bar_k = (HE_k @ ones) / N
                Y_k = (HE_k - y_bar_k @ ones.T) / eps
                innov_k = (y_k - y_bar_k).ravel()

                for g in range(G):
                    act = active_masks[g]
                    w_r = loc_weights[g, act] * r_inv_diag[act]
                    Y_loc = Y_k[act]
                    inn_loc = innov_k[act]

                    YR = Y_loc.T * w_r
                    grad_obs[g] -= YR @ inn_loc
                    hess_obs[g] += YR @ Y_loc

        max_dw = 0.0
        for g in range(G):
            grad_g = (N - 1) * W_local[g] + grad_obs[g]
            hess_g = (N - 1) * identity + hess_obs[g]
            hess_g = 0.5 * (hess_g + hess_g.T)
            hess_gn[g] = hess_g

            dw = np.linalg.solve(hess_g, grad_g)
            W_local[g] -= dw
            max_dw = max(max_dw, float(np.linalg.norm(dw)))

        if max_dw <= tol:
            break

    # Actualizar media final x0 y remuestrear anomalías en t=0
    E0_analysis = np.empty_like(E0)
    for g in range(G):
        idx_g = idx_cells[g]
        x0[idx_g, 0] = x0_0[idx_g, 0] + A0[idx_g] @ W_local[g]
        eigvals, eigvecs = np.linalg.eigh(hess_gn[g])
        hess_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        E0_analysis[idx_g] = (
            x0[idx_g] @ ones.T + np.sqrt(N - 1) * (A0[idx_g] @ hess_inv_sqrt @ U)
        )

    # Propagar S pasos hacia adelante y aplicar inflación multiplicativa en t=S
    E_S = E0_analysis.copy()
    for k in range(1, S + 1):
        E_next = np.empty_like(E_S)
        for n in range(N):
            E_next[:, n] = M_step(E_S[:, n], k - 1, k)
        E_S = E_next

    x_bar_S = (E_S @ ones) / N
    E_S = x_bar_S @ ones.T + lam * (E_S - x_bar_S @ ones.T)

    return E_S, x0, j


import numpy as np


def ienks_cycle(
    E0,                 # Matriz del ensamble inicial, forma (M, N)
    M_step,             # Operador del modelo: M_step(x, k_prev, k_curr) -> x_next
    H_list,             # Lista de operadores H_k(x) para k = 1..L
    y_list,             # Lista de vectores y_k para k = 1..L
    R_inv_list,         # Lista de matrices R_k^{-1} para k = 1..L
    L,                  # Retardo de la ventana (lag)
    S,                  # Desplazamiento de la ventana (shift)
    G=40,               # Número de celdas espaciales (para no-negatividad química)
    eps=1e-4,           # Parámetro de escala del bundle (\epsilon)
    lam=1.05,           # Factor de inflación multiplicativa (\lambda)
    tol=1e-3,           # Tolerancia de convergencia
    j_max=10,           # Máximo número de iteraciones Gauss-Newton
    U=None              # Matriz ortogonal (N, N) que preserva la media (U @ 1 = 1)
):
    """Ejecuta un ciclo de asimilación del IEnKS global (Lag-L / Shift-S / SDA / Bundle)."""
    M, N = E0.shape
    assert 1 <= S <= L, f"Se requiere 1 <= S <= L, recibido S={S}, L={L}"

    ones = np.ones((N, 1))
    identity = np.eye(N)

    if U is None:
        U = identity.copy()
    else:
        assert np.allclose(U @ ones, ones), "La matriz U debe preservar la media (U @ 1 = 1)"

    x0_0 = (E0 @ ones) / N
    A0 = E0 - x0_0 @ ones.T

    w = np.zeros((N, 1))
    j = 0

    for j in range(1, j_max + 1):
        x0 = x0_0 + A0 @ w
        x0[G:, 0] = np.maximum(0.0, x0[G:, 0])

        E_curr = x0 @ ones.T + eps * A0

        grad_J = (N - 1) * w
        Hess_J = (N - 1) * identity.copy()

        for k in range(1, L + 1):
            E_next = np.empty_like(E_curr)
            for n in range(N):
                E_next[:, n] = M_step(E_curr[:, n], k - 1, k)
            E_curr = E_next

            # Asimilación SDA: solo observaciones nuevas en [L - S + 1, L]
            if k >= (L - S + 1) and y_list[k - 1] is not None:
                H_k = H_list[k - 1]
                y_k = y_list[k - 1].reshape(-1, 1)
                R_k_inv = R_inv_list[k - 1]

                HE_k = np.column_stack([H_k(E_curr[:, n]) for n in range(N)])
                y_bar_k = (HE_k @ ones) / N
                Y_k = (HE_k - y_bar_k @ ones.T) / eps
                innov_k = y_k - y_bar_k

                grad_J = grad_J - Y_k.T @ (R_k_inv @ innov_k)
                Hess_J = Hess_J + Y_k.T @ (R_k_inv @ Y_k)

        dw = np.linalg.solve(Hess_J, grad_J)
        w = w - dw

        if np.linalg.norm(dw) <= tol:
            break

    # Media final tras convergencia
    x0 = x0_0 + A0 @ w
    x0[G:, 0] = np.maximum(0.0, x0[G:, 0])

    # Remuestreo de anomalías en t=0: A_0^a = \sqrt{N - 1} A_0 \tilde{H}^{-1/2} U
    Hess_sym = 0.5 * (Hess_J + Hess_J.T)
    eigvals, eigvecs = np.linalg.eigh(Hess_sym)
    Hess_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

    E0_analysis = x0 @ ones.T + np.sqrt(N - 1) * (A0 @ Hess_inv_sqrt @ U)

    # Propagación S pasos hacia adelante: E_S = M_{S <- 0}(E_0^a)
    E_S = E0_analysis.copy()
    for k in range(1, S + 1):
        E_next = np.empty_like(E_S)
        for n in range(N):
            E_next[:, n] = M_step(E_S[:, n], k - 1, k)
        E_S = E_next

    # Inflación multiplicativa en t=S
    x_bar_S = (E_S @ ones) / N
    E_S = x_bar_S @ ones.T + lam * (E_S - x_bar_S @ ones.T)

    return E_S, x0, j


