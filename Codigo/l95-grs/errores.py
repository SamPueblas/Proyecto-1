import numpy as np
import l95grs_release as model

np.random.seed(31416)
Dt = model.dt
G = model.G
N = 20

# 1. Generar estado base tras spin-up
x0_true = model.NewState()
model.time = 0.0
for _ in range(500):
    model.Hybrid(x0_true, Dt)
    model.time += Dt
t0 = model.time

# 2. Ensamble inicial
sigma = np.concatenate([
    np.full(G, 1.5), np.full(G, 0.1), np.full(G, 0.4),
    np.full(G, 1.0), np.full(G, 2.0), np.full(G, 0.1)
])
E0 = x0_true[:, None] + sigma[:, None] * np.random.randn(model.M, N)
E0[G:] = np.maximum(0.0, E0[G:])

ones = np.ones((N, 1))
x0_mean = (E0 @ ones) / N
A0 = E0 - x0_mean @ ones.T

def propagar_bundle(eps, adaptive, clip_inside):
    model.adaptive_option = adaptive
    Ek = x0_mean @ ones.T + eps * A0
    E_next = np.empty_like(Ek)
    for n in range(N):
        x = Ek[:, n].copy()
        if clip_inside:
            x[G:] = np.maximum(0.0, x[G:])
        model.time = t0
        for _ in range(6):  # 1 ventana de 6 horas
            model.Hybrid(x, Dt)
            model.time += Dt
        E_next[:, n] = x
    Y_full = (E_next - E_next.mean(axis=1, keepdims=True)) / eps
    return Y_full

eps_list = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 5e-1]

for adaptive, clip in [(True, True), (True, False), (False, False)]:
    print(f"\n=== adaptive_option={adaptive} | clip_en_M_step={clip} ===")
    Ys = [propagar_bundle(e, adaptive, clip) for e in eps_list]
    Y_ref = Ys[3]  # referencia en eps = 1e-2
    for e, Y in zip(eps_list, Ys):
        norm_viento = np.linalg.norm(Y[:G])
        norm_no = np.linalg.norm(Y[2*G:3*G])
        diff_rel = np.linalg.norm(Y - Y_ref) / np.linalg.norm(Y_ref)
        print(f"eps={e:6.0e} | ||Y_viento||={norm_viento:8.3f} | ||Y_NO||={norm_no:8.3f} | diff_rel_vs_1e-2={diff_rel:8.4f}")