import matplotlib.pyplot as plt
import numpy as np
from simulation_step3 import collision_history

window = 10
smoothed = np.convolve(
    collision_history,
    np.ones(window) / window,
    mode="valid"
)

plt.plot(collision_history, alpha=0.3, label="Raw collisions")
plt.plot(smoothed, linewidth=2, label="Smoothed trend")

plt.xlabel("Episode")
plt.ylabel("Collisions per Episode")
plt.title("Step 5: Collision Reduction Over Training")
plt.legend()
plt.grid(True)
plt.show()
