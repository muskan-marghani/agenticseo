







import json
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ---- Load the data ----
with open("iteration_log.json", "r") as f:
    data = json.load(f)

# ---- Extract data columns ----
iterations = [d["iteration"] for d in data]
similarities = [d["similarity_percent"] for d in data]
densities = [d["Density"] for d in data]

# ---- Create 3D Plot ----
fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111, projection='3d')

# Line + scatter
ax.plot(iterations, similarities, densities, color='royalblue', linewidth=2, label='Progress')
ax.scatter(iterations, similarities, densities, color='orange', s=60)

# ---- Labels and style ----
ax.set_title("3D Plot", fontsize=14, pad=15)
ax.set_xlabel("Iteration Number", fontsize=12, labelpad=10)
ax.set_ylabel("Similarity (%)", fontsize=12, labelpad=10)
ax.set_zlabel("Density", fontsize=12, labelpad=10)

ax.grid(True, linestyle="--", alpha=0.5)
ax.legend()

# Better viewing angle
ax.view_init(elev=25, azim=120)  # adjust angles as you like

plt.tight_layout()
plt.show()
