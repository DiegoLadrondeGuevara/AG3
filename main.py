import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Parámetros
m = 2
k = 100
gamma_c = 2 * np.sqrt(m * k)  # amortiguamiento crítico
F = 0.3
omega = 4

# Ecuación diferencial en forma de sistema
def sys(t, Y):
    y, v = Y
    dydt = v
    dvdt = (F*np.cos(omega*t) - gamma_c*v - k*y) / m
    return [dydt, dvdt]

# Condiciones iniciales
y0 = -0.05  # 5 cm por debajo del equilibrio
v0 = 0

# Tiempo
t = np.linspace(0, 10, 1000)

# Resolver ODE
sol = solve_ivp(sys, [0, 10], [y0, v0], t_eval=t)

# Graficar
plt.figure()
plt.plot(t, sol.y[0])
plt.title("Movimiento amortiguamiento crítico (γ ≈ {:.2f})".format(gamma_c))
plt.xlabel("Tiempo (s)")
plt.ylabel("Desplazamiento (m)")
plt.grid(True)
plt.show()
