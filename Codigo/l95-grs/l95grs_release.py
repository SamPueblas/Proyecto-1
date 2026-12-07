
#!/usr/bin/env python
# -*- coding: iso-8859-15 -*-

############################################################
#
#      (c)   Jean-Matthieu Haussaire, Marc Bocquet
#      Programme l95grs_release.py
#
#      Adaptacion de parametros meteorologicos y emisiones
#      para condiciones de Ciudad de Mexico (CDMX).
#
############################################################

import numpy as np
import random
from math import sqrt, exp


# Timer
time = 0

# Dimensions
G = 40
Nsp = 5
M = G*(1+Nsp)

# Lorenz 95 constants
F = 8.

# Rosenbrock constant
gamma = 1.+1./sqrt(2.)


# ==========================================================
# CHEMICAL CONSTANTS
# Se conservan los valores del modelo original.
# ==========================================================

k2 = 12.3
k4 = 0.0275
k5 = 10.2
k6 = 2*0.12


# ==========================================================
# NO2 PHOTOLYSIS: CDMX
#
# Perfil horario relativo obtenido de mediciones UVA y UVB
# de REDMET, del 13 de abril al 10 de mayo de 2026.
#
# Se conserva provisionalmente el maximo del perfil original
# de k3t: 0.0103804 min^-1.
#
# El tiempo inicial t=0 corresponde a las 00:00.
# ==========================================================

UV_proxy = np.array([
    0.00000000,
    0.00000000,
    0.00000000,
    0.00000000,
    0.00000000,
    0.00079662,
    0.01783000,
    0.11099000,
    0.29293000,
    0.54385000,
    0.79371000,
    0.96553000,
    1.00000000,
    0.90450000,
    0.69516000,
    0.43286000,
    0.22738000,
    0.09597300,
    0.02465800,
    0.00000000,
    0.00000000,
    0.00000000,
    0.00000000,
    0.00000000
])

k3_max = 0.0103804

# Perfil de fotolisis adaptado a CDMX, en min^-1
k3t = k3_max * UV_proxy

# Conversion utilizada en el modelo original
k3t = 60*np.array(k3t)


# ==========================================================
# TEMPERATURE
# Temperatura media del periodo seleccionado en CDMX:
# 20.74 °C = 293.89 K
# ==========================================================

T_CDMX = 293.89


# ==========================================================
# TIME CONVERSION
# 1 unidad temporal de Lorenz-95 = 120 horas = 5 dias
# ==========================================================

conv = 5


# ==========================================================
# DEPOSITION
# Se conservan los valores originales.
# ==========================================================

vdep = 0.02*conv

vdep_ROC = vdep
vdep_NO = vdep
vdep_NO2 = vdep
vdep_O3 = vdep
vdep_SGN = vdep


# ==========================================================
# EMISSIONS: CDMX
#
# NOx:
# 173.5579 ppb/day * 5 = 867.7895 ppb/L95
#
# Se conserva la proporcion original:
# 90% NO y 10% NO2.
#
# ROC:
# 858.976 ppbC/day * 5 = 4294.88 ppbC/L95
# ==========================================================

E_NOx = 867.7895

E_NO = E_NOx*0.9
E_NO2 = E_NOx*0.1

E_ROC = 4294.88


# ==========================================================
# PHOTOLYSIS FUNCTIONS
# ==========================================================

def k3_def(time):

    # time: absolute time in Lorenz95 units (1 = 120h)
    # One model time unit corresponds to 120 hours.
    # The initial time t=0 corresponds to 00:00.

    index = int(time*120)%24

    return k3t[index]


def k1_def(k3):

    T = T_CDMX

    k1 = 10000*exp(-4710./T)*k3

    return k1


####################
# Evolution Model  #
####################

# Integration time-step
# 1 hour
dt = 0.05/6.

# If the Rosenbrock scheme adaptive or not
adaptive_option = True


# Rate for the non-stiff part of the model
# to be integrated by the RK4 scheme
def KineticNonStiff(X):

    x_dot = np.zeros([M])

    wind = X[0:G]
    ROC  = X[G:2*G]
    NO   = X[2*G:3*G]
    NO2  = X[3*G:4*G]
    O3   = X[4*G:5*G]
    SGN  = X[5*G:]


    # Compute the fluxes
    phi_ROC = np.empty(G)
    phi_NO = np.empty(G)
    phi_NO2 = np.empty(G)
    phi_O3 = np.empty(G)
    phi_SGN = np.empty(G)

    for g in range(G):

        if wind[g] >= 0:
            phi_ROC[g] = wind[g]*ROC[g]
            phi_NO[g] = wind[g]*NO[g]
            phi_NO2[g] = wind[g]*NO2[g]
            phi_O3[g] = wind[g]*O3[g]
            phi_SGN[g] = wind[g]*SGN[g]

        else:
            phi_ROC[g] = wind[g]*ROC[(g+1)%G]
            phi_NO[g] = wind[g]*NO[(g+1)%G]
            phi_NO2[g] = wind[g]*NO2[(g+1)%G]
            phi_O3[g] = wind[g]*O3[(g+1)%G]
            phi_SGN[g] = wind[g]*SGN[(g+1)%G]


    for g in range(G):

        # wind
        x_dot[g] = (
            (wind[(g+1)%G]-wind[(g-2+G)%G])
            * wind[(g-1+G)%G]
            - wind[g] + F
        )

        # ROC
        x_dot[G+g] = (
            phi_ROC[(g-1+G)%G] - phi_ROC[g]
            - vdep_ROC*ROC[g] + E_ROC
        )

        # NO
        x_dot[2*G+g] = (
            phi_NO[(g-1+G)%G] - phi_NO[g]
            - vdep_NO*NO[g] + E_NO
        )

        # NO2
        x_dot[3*G+g] = (
            phi_NO2[(g-1+G)%G] - phi_NO2[g]
            - vdep_NO2*NO2[g] + E_NO2
        )

        # O3
        x_dot[4*G+g] = (
            phi_O3[(g-1+G)%G] - phi_O3[g]
            - vdep_O3*O3[g]
        )

        # SGN
        x_dot[5*G+g] = (
            phi_SGN[(g-1+G)%G] - phi_SGN[g]
            - vdep_SGN*SGN[g]
        )

    return x_dot


# Rate for the stiff part of the model
# to be integrated by the Rosenbrock scheme
def KineticStiff(Z):

    # The time unit is min

    x_dot = np.zeros([G*Nsp])

    k3 = k3_def(time)
    k1 = k1_def(k3)

    ROC  = Z[:G]
    RP   = np.empty(G)
    NO   = Z[G:2*G]
    NO2  = Z[2*G:3*G]
    O3   = Z[3*G:4*G]
    SGN  = Z[4*G:]

    for g in range(G):

        # ROC
        x_dot[g] = 0.

        # RP
        b = (k2*NO[g]+k6*NO2[g])/k5
        c = -k1/k5*ROC[g]
        RP[g] = (-b+sqrt(b*b-4*c))/2.

        # NO
        x_dot[G+g] = (
            NO[g]*(-k2*RP[g]-k4*O3[g])
            + k3*NO2[g]
        )

        # NO2
        x_dot[2*G+g] = (
            NO2[g]*(-k3-k6*RP[g])
            + k4*NO[g]*O3[g]
            + k2*RP[g]*NO[g]
        )

        # O3
        x_dot[3*G+g] = (
            k3*NO2[g] - k4*NO[g]*O3[g]
        )

        # SGN
        x_dot[4*G+g] = k6*RP[g]*NO2[g]

    return x_dot


# Jacobian of the stiff part of the model
# for use in the Rosenbrock integration
def Jacobian(Z):

    jac = np.zeros([G*Nsp,G*Nsp])

    k3 = k3_def(time)
    k1 = k1_def(k3)

    ROC  = Z[:G]
    RP   = np.empty(G)
    NO   = Z[G:2*G]
    NO2  = Z[2*G:3*G]
    O3   = Z[3*G:4*G]
    SGN  = Z[4*G:]

    for g in range(G):

        # Diagnostic of RP
        b = (k2*NO[g]+k6*NO2[g])/k5
        c = -k1/k5*ROC[g]
        RP[g] = (-b+sqrt(b*b-4*c))/2.

        # df/dNO
        jac[G+g,G+g] = -k4*O3[g]-k2*RP[g]
        jac[2*G+g,G+g] = k2*RP[g]+k4*O3[g]
        jac[3*G+g,G+g] = -k4*O3[g]

        # df/dNO2
        jac[G+g,2*G+g] = k3
        jac[2*G+g,2*G+g] = -k3-k6*RP[g]
        jac[3*G+g,2*G+g] = k3
        jac[4*G+g,2*G+g] = k6*RP[g]

        # df/dO3
        jac[G+g,3*G+g] = -k4*NO[g]
        jac[2*G+g,3*G+g] = k4*NO[g]
        jac[3*G+g,3*G+g] = -k4*NO[g]

    return jac


# Hybrid integration using first-order splitting
# of the non-stiff part followed by the stiff part
def Hybrid(X, Dt):

    Nin = int(round(Dt/dt))

    for iter in range(Nin):

        # 4th order Runge-Kutta for the non-stiff equations

        z1 = KineticNonStiff(X)*dt
        z2 = KineticNonStiff(X + z1/2.)*dt
        z3 = KineticNonStiff(X + z2/2.)*dt
        z4 = KineticNonStiff(X + z3)*dt

        X += (z1+2.*z2+2.*z3+z4)/6.


        # Rosenbrock for the stiff equations (chemistry)

        # Convert Lorenz95 time units into min
        dt_target = dt*7200.
        dt_part = 0

        Z = Chemistry(X[G:], dt_target, dt_target, dt_part)

        # Clipping (set negative concentrations to 0)
        X[G:] = np.maximum(0,Z)


# Hybrid integration using first-order splitting
# of the non-stiff part followed by the stiff part
def Chemistry(Z, dt_current, dt_target, dt_part):

    # Compute dc/dt
    cel = KineticStiff(Z)

    # Compute the Jacobian
    jac = Jacobian(Z)

    # First step of the second-order Rosenbrock scheme
    z1 = np.empty([Nsp*G])
    _jac = np.empty([Nsp,Nsp])
    _cel = np.empty([Nsp])

    for g in range(G):

        for i in range(Nsp):
            _cel[i] = cel[g+i*G]

            for j in range(Nsp):
                _jac[i,j] = jac[g+i*G,g+j*G]

        _z1 = np.linalg.solve(
            np.eye(Nsp)-gamma*dt_current*_jac,
            _cel
        )

        for i in range(Nsp):
            z1[g+i*G] = _z1[i]


    # Second step of the second-order Rosenbrock scheme
    cel = KineticStiff(Z+dt_current*z1)-2*z1

    z2 = np.empty([Nsp*G])

    for g in range(G):

        for i in range(Nsp):
            _cel[i] = cel[g+i*G]

            for j in range(Nsp):
                _jac[i,j] = jac[g+i*G,g+j*G]

        _z2 = np.linalg.solve(
            np.eye(Nsp)-gamma*dt_current*_jac,
            _cel
        )

        for i in range(Nsp):
            z2[g+i*G] = _z2[i]


    # Sum the two contributions
    _Z = np.empty([Nsp*G])
    _Z = Z + 1.5*dt_current*z1 + 0.5*dt_current*z2


    # Minimum time-step in min
    dt_min = 10

    if adaptive_option == True:

        # Adaptive criterion
        cdt_max = 0.

        denominador = np.maximum(np.abs(_Z), 1e-12)

        cdt = np.max(
            np.abs((z1 + z2) / denominador)
        ) / 2

        if cdt > cdt_max:
            cdt_max = cdt

        cdt_max *= dt_current

        if cdt_max > 1 and dt_current > dt_min:

            dt_new = dt_current*0.9/sqrt(cdt_max)
            dt_new = max(dt_new, dt_min)

            if dt_part+dt_new > dt_target:
                dt_new = dt_target - dt_part

            _Z = Chemistry(
                Z, dt_new, dt_target, dt_part
            )

        else:

            if dt_part+dt_current < dt_target:

                dt_new = dt_current*0.9/sqrt(cdt_max)
                dt_new = max(dt_new, dt_min)

                if dt_part+dt_current+dt_new > dt_target:
                    dt_new = dt_target - (dt_part+dt_current)

                _Z = Chemistry(
                    _Z, dt_new, dt_target, dt_part+dt_current
                )

    return _Z


####################
# Initialisation   #
####################

def NewState():

    x = np.empty([M])

    # Wind
    x[:G] = 3. + np.random.normal(0, 1., G)

    # ROC in ppb
    x[G:2*G] = 1.18

    # NO in ppb
    x[2*G:3*G] = 10.

    # NO2 in ppb
    x[3*G:4*G] = 10.

    # O3 in ppb
    x[4*G:5*G] = 8

    # SGN in ppb
    x[5*G:6*G] = 1.

    return x
