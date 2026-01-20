import json
import matplotlib.pyplot as plt

# ---- Load Data ----
with open("iteration_log.json", "r") as f:
    data = json.load(f)

# Extract iteration and similarity values
iterations = [entry["iteration"] for entry in data]
similarities = [entry["similarity_percent"] for entry in data]

# ---- Plot ----
plt.figure(figsize=(8, 5))
plt.plot(iterations, similarities, marker='o', linestyle='-', linewidth=2)

# ---- Styling ----
plt.title("Similarity Score per Iteration", fontsize=14)
plt.xlabel("Iteration Number", fontsize=12)
plt.ylabel("Similarity Percent (%)", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.6)
plt.xticks(range(min(iterations), max(iterations)+1))
plt.tight_layout()

# ---- Show ----
plt.show()
