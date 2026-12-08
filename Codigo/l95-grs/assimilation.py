import numpy as np
import l95grs_release as model
from scipy.linalg import sqrtm


def ienks_cycle(
    E0,                 # Matriz del ensamble inicial, forma (M, N)
    M_step,             # Función operador del modelo: M_step(x, k_prev, k_curr) -> x_next
    H_list,             # Lista de funciones de observación H_k(x) para k = 1..L (None si no hay obs)
    y_list,             # Lista de vectores de observación y_k para k = 1..L (None si no hay obs)
    R_inv_list,         # Lista de matrices R_k^{-1} para k = 1..L (None si no hay obs)
    L,                  # Retardo de la ventana (lag)
    S,                  # Desplazamiento de la ventana (shift)
    eps=1e-4,           # Parámetro de escala del bundle (\epsilon)
    lam=1.0,            # Factor de inflación multiplicativa (\lambda)
    tol=1e-3,           # Tolerancia de convergencia (e)
    j_max=10,           # Máximo número de iteraciones (j_max)
    U=None              # Matriz ortogonal aleatoria U de tamaño (N, N) que preserva la media
):
    """
    Ejecuta un ciclo de asimilación del IEnKS (Lag-L / Shift-S / SDA / Bundle / Gauss-Newton).
    
    Convenciones de dimensión:
      - M: dimensión del vector de estado (ej. 240 en l95grs_release)
      - N: tamaño del ensamble (número de miembros)
      - E0: matriz de forma (M, N), donde cada columna es un miembro del ensamble
    """
    M, N = E0.shape
    ones = np.ones((N, 1))

    # Si no se provee matriz ortogonal U que preserve la media (U @ 1 = 1), se usa la identidad
    if U is None:
        U = np.eye(N)

    j = 0
    w = np.zeros((N, 1))

    # Media del ensamble inicial x_0^{(0)} = E_0 1 / N
    x0_0 = (E0 @ ones) / N  # Forma (M, 1)

    # Matriz de anomalías A_0 = E_0 - x_0^{(0)} 1^T
    A0 = E0 - x0_0 @ ones.T  # Forma (M, N)

    # Bucle iterativo Gauss-Newton
    while True:
        
        x0 = x0_0 + A0 @ w  # Forma (M, 1)

        E_curr = x0 @ ones.T + eps * A0  # Forma (M, N)

        # Inicializar gradiente y Hessiano aproximado
        # (término prior): (N - 1) w
        grad_J = (N - 1) * w
        # (término prior): (N - 1) I_N
        Hess_J = (N - 1) * np.eye(N)

        # Propagación del ensamble a lo largo de la ventana k = 1 ... L
        for k in range(1, L + 1):

            E_next = np.empty_like(E_curr)
            for n in range(N):
                E_next[:, n] = M_step(E_curr[:, n], k - 1, k)
            E_curr = E_next

            # Asimilación de observaciones en el intervalo [L - S + 1, L]
            if k >= (L - S + 1) and y_list[k - 1] is not None:
                H_k = H_list[k - 1]
                y_k = y_list[k - 1].reshape(-1, 1)  # Forma (P_k, 1)
                R_k_inv = R_inv_list[k - 1]         # Forma (P_k, P_k)

                # Aplicar operador de observación H_k a cada miembro del ensamble
                HE_k = np.column_stack([H_k(E_curr[:, n]) for n in range(N)])  # Forma (P_k, N)

                y_bar_k = (HE_k @ ones) / N  # Forma (P_k, 1)

                # Y_k = (H_k(E_k) - \bar{y}_k 1^T) / \epsilon
                Y_k = (HE_k - y_bar_k @ ones.T) / eps  # Forma (P_k, N)

                # Acumular contribuciones de las observaciones en grad_J y Hess_J 
                innov_k = y_k - y_bar_k
                grad_J = grad_J - Y_k.T @ (R_k_inv @ innov_k)
                Hess_J = Hess_J + Y_k.T @ (R_k_inv @ Y_k)

        # Resolver 
        dw = np.linalg.solve(Hess_J, grad_J)
        w = w - dw
        j += 1

        # Criterio de parada ||\Delta w|| <= e  o  j >= j_max
        if np.linalg.norm(dw) <= tol or j >= j_max:
            break

    # Actualizar media final tras convergencia
    x0 = x0_0 + A0 @ w

    # Remuestreo del ensamble en t=0: E_0 = x_0 1^T + \sqrt{N - 1} A_0 \tilde{H}^{-1/2} U
    # Se calcula \tilde{H}^{-1/2} usando descomposición espectral (más estable para matrices simétricas)
    eigvals, eigvecs = np.linalg.eigh(Hess_J)
    Hess_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

    E0_analysis = x0 @ ones.T + np.sqrt(N - 1) * (A0 @ Hess_inv_sqrt @ U)

    # Propagar el ensamble analizado S pasos hacia adelante: E_S = M_{S <- 0}(E_0)
    E_S = E0_analysis.copy()
    for k in range(1, S + 1):
        E_next = np.empty_like(E_S)
        for n in range(N):
            E_next[:, n] = M_step(E_S[:, n], k - 1, k)
        E_S = E_next

    # Media del ensamble en t=S: \bar{x}_S = E_S 1 / N
    x_bar_S = (E_S @ ones) / N

    # Inflación multiplicativa: E_S := \bar{x}_S 1^T + \lambda (E_S - \bar{x}_S 1^T)
    E_S = x_bar_S @ ones.T + lam * (E_S - x_bar_S @ ones.T)

    return E_S, x0, j

def ienks_n_cycle(
    E0,
    M_step,
    H_list,
    y_list,
    R_inv_list,
    L,
    S,
    eps=1e-4,
    tol=1e-3,
    j_max=20,
    tau=1e-3,
    epsilon_N=None,
    U=None,
):
    """Ejecuta un ciclo bundle IEnKS-N (SDA) con Levenberg--Marquardt.

    Implementa el prior de tamaño finito de Bocquet y Sakov (2012)
    en el espacio del ensamble y asimila las observaciones nuevas en el
    intervalo [L - S + 1, L] de la ventana temporal de longitud L.
    """
    M, N = E0.shape
    assert 1 <= S <= L, f"Se requiere 1 <= S <= L, recibido S={S}, L={L}"

    ones = np.ones((N, 1))
    identity = np.eye(N)

    if epsilon_N is None:
        # Caso en que tanto la media como la covarianza empíricas son inciertas.
        epsilon_N = 1.0 + 1.0 / N

    if U is None:
        U = identity.copy()
    else:
        assert np.allclose(U @ ones, ones), "La matriz U debe preservar la media (U @ 1 = 1)"

    x0_0 = (E0 @ ones) / N
    A0 = E0 - x0_0 @ ones.T

    def evaluate(w):
        """Evalúa costo, gradiente, Hessiano exacto y Hessiano GN en w."""
        x0 = x0_0 + A0 @ w
        E_curr = x0 @ ones.T + eps * A0

        obs_cost = 0.0
        grad_obs = np.zeros((N, 1))
        hess_obs = np.zeros((N, N))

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

                obs_cost += 0.5 * (innov_k.T @ R_k_inv @ innov_k).item()
                grad_obs -= Y_k.T @ (R_k_inv @ innov_k)
                hess_obs += Y_k.T @ (R_k_inv @ Y_k)

        w_norm_sq = (w.T @ w).item()
        q = epsilon_N + w_norm_sq

        prior_cost = 0.5 * N * np.log(q)
        grad_prior = N * w / q

        # Hessiano exacto del prior (puede volverse indefinido si ||w||^2 > epsilon_N)
        hess_prior_exact = N * (q * identity - 2.0 * (w @ w.T)) / (q**2)
        # Aproximación Gauss-Newton definida positiva del prior
        hess_prior_gn = (N / q) * identity

        cost = prior_cost + obs_cost
        grad = grad_prior + grad_obs

        hess_exact = 0.5 * ((hess_prior_exact + hess_obs) + (hess_prior_exact + hess_obs).T)
        hess_gn = 0.5 * ((hess_prior_gn + hess_obs) + (hess_prior_gn + hess_obs).T)

        return cost, grad, hess_exact, hess_gn, x0

    w = np.zeros((N, 1))
    cost, grad, hess, hess_gn, x0 = evaluate(w)

    diagonal_scale = max(float(np.max(np.abs(np.diag(hess)))), 1.0)
    mu = tau * diagonal_scale
    nu = 2.0
    j = 0

    while j < j_max and np.linalg.norm(grad, ord=np.inf) > tol:
        system = hess + mu * identity
        try:
            delta_w = np.linalg.solve(system, -grad)
        except np.linalg.LinAlgError:
            mu *= nu
            nu *= 2.0
            j += 1
            continue

        w_trial = w + delta_w
        cost_trial, grad_trial, hess_trial, hess_gn_trial, x0_trial = evaluate(w_trial)

        predicted_reduction = 0.5 * (delta_w.T @ (mu * delta_w - grad)).item()
        if predicted_reduction <= 0.0 or not np.isfinite(cost_trial):
            rho = -np.inf
        else:
            rho = (cost - cost_trial) / predicted_reduction

        j += 1

        if rho > 0.0:
            w = w_trial
            cost = cost_trial
            grad = grad_trial
            hess = hess_trial
            hess_gn = hess_gn_trial
            x0 = x0_trial
            mu *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
            nu = 2.0

            # Verificar convergencia por tamaño de paso solo cuando el paso fue aceptado
            if np.linalg.norm(delta_w) <= tol:
                break
        else:
            mu *= nu
            nu *= 2.0

    # Transformación del ensamble usando el Hessiano Gauss-Newton definido positivo
    eigvals, eigvecs = np.linalg.eigh(hess_gn)
    hess_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

    E0_analysis = x0 @ ones.T + np.sqrt(N - 1) * (A0 @ hess_inv_sqrt @ U)

    # Propagar el ensamble analizado S pasos hacia adelante: E_S = M_{S <- 0}(E_0)
    E_S = E0_analysis.copy()
    for k in range(1, S + 1):
        E_next = np.empty_like(E_S)
        for n in range(N):
            E_next[:, n] = M_step(E_S[:, n], k - 1, k)
        E_S = E_next

    return E_S, x0, j


def etkf_cycle(E_forecast, y, H, R_inv):
    """Actualiza un ensamble con el Ensemble Transform Kalman Filter (ETKF).

    Este es el caso particular del IEnKS con ventana de asimilación L = 0.
    Cada columna de ``E_forecast`` corresponde a un miembro del ensamble
    en el instante de la observación. La función devuelve el ensamble
    de análisis en ese mismo instante, sin propagarlo mediante el modelo.

    Parámetros
    ----------
    E_forecast : ndarray, forma (M, N)
        Ensamble de pronóstico, con N miembros por columnas.
    y : array_like, forma (P,)
        Vector de observación.
    H : callable
        Operador de observación.
    R_inv : ndarray, forma (P, P)
        Matriz inversa de covarianza del error observacional.

    Returns
    -------
    ndarray, forma (M, N)
        Ensamble de análisis ETKF.
    """
    M, N = E_forecast.shape
    y = np.asarray(y).reshape(-1, 1)

    x_mean = np.mean(E_forecast, axis=1, keepdims=True)
    A = E_forecast - x_mean

    HE = np.column_stack([H(E_forecast[:, n]) for n in range(N)])
    y_mean = np.mean(HE, axis=1, keepdims=True)
    Y = HE - y_mean

    C = np.eye(N) + (Y.T @ R_inv @ Y) / (N - 1)
    innovation = y - y_mean

    weights = np.linalg.solve(
        C,
        (Y.T @ R_inv @ innovation) / (N - 1)
    )

    x_analysis = x_mean + A @ weights

    eigvals, eigvecs = np.linalg.eigh(C)
    transform = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    A_analysis = A @ transform

    return x_analysis + A_analysis



def make_M_step(t_window_start, Dt):
    def M_step(x_vec, k_prev, k_curr):
        # Fijar el tiempo exacto correspondiente al paso k_prev de la ventana
        model.time = t_window_start + k_prev * Dt
        x_copy = x_vec.copy()
        model.Hybrid(x_copy, Dt)
        return x_copy
    return M_step