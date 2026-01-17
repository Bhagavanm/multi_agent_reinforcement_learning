import numpy as np
import matplotlib.pyplot as plt

print("NumPy version:", np.__version__)
print("Matplotlib loaded successfully")

x = [1, 2, 3]
y = [1, 4, 9]

plt.plot(x, y)
plt.title("Setup Test Successful")
plt.show()
