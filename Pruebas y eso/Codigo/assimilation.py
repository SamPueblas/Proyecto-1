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