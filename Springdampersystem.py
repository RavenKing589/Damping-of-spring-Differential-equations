import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import inv

# Variables
M = 500
K = 100
C = 100
F0 = 100
W = 30

end_time = 40
time_step = 0.01
time = np.arange(0, end_time, time_step)

# Initial conditions: [velocity, displacement]
x = np.array([[5.0], [5.0]])

# State-space matrices
A = np.array([[M, 0], [0, 1]])

B = np.array([[C, K], [-1, 0]])

F = np.zeros([2, 1])

# Lists to store results
S = []
V = []
T = []

# Numerical Integration (Euler Method)
for t in time:
    F[0] = F0 * np.sin(W * t)

    # Calculate derivative: x_dot = A^-1 * (F - Bx)
    x_dot = inv(A).dot(F - B.dot(x))

    # Update state: x_new = x_old + dt * x_dot
    x = x + (time_step * x_dot)

    # Append values to lists (using .item() to get the scalar value)
    T.append(t)
    V.append(x[0].item())
    S.append(x[1].item())

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(T, S, "r", label="Displacement")
plt.plot(T, V, "y", label="Velocity")
plt.title("Mass-Spring-Damper System Response")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)
plt.show()
