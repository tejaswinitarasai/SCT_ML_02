import argparse
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Command line argument
parser = argparse.ArgumentParser()
parser.add_argument("--k", type=int, default=5, help="Number of clusters")
args = parser.parse_args()
K = args.k

# Load dataset
df = pd.read_csv("Mall_Customers.csv")

print("Dataset shape:", df.shape)
print(df.head())

# Features for clustering
FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[FEATURES].values

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# KMeans model
model = KMeans(n_clusters=K, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(X_scaled)

print("\nK =", K)
print("Inertia:", model.inertia_)
print("Iterations:", model.n_iter_)

# Cluster profile
profile = (
    df.groupby("Cluster")
    .agg(
        Size=("CustomerID", "count"),
        AvgAge=("Age", "mean"),
        AvgIncome=("Annual Income (k$)", "mean"),
        AvgSpending=("Spending Score (1-100)", "mean"),
    )
    .round(1)
)

print("\nCluster Profiles:")
print(profile)

# Elbow method
inertias = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

# Graph layout
fig = plt.figure(figsize=(14, 10))
gs = gridspec.GridSpec(2, 2, figure=fig)

# Graph 1: Customer Segments
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"]
)

centroids = scaler.inverse_transform(model.cluster_centers_)
ax1.scatter(
    centroids[:, 0],
    centroids[:, 1],
    s=200,
    marker="X"
)

ax1.set_title("Customer Segments")
ax1.set_xlabel("Annual Income")
ax1.set_ylabel("Spending Score")

# Graph 2: Elbow Method
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(list(K_range), inertias, marker="o")
ax2.set_title("Elbow Method")
ax2.set_xlabel("K")
ax2.set_ylabel("Inertia")

# Graph 3: Average Income
ax3 = fig.add_subplot(gs[1, 0])
profile["AvgIncome"].plot(kind="bar", ax=ax3)
ax3.set_title("Average Income by Cluster")

# Graph 4: Average Spending
ax4 = fig.add_subplot(gs[1, 1])
profile["AvgSpending"].plot(kind="bar", ax=ax4)
ax4.set_title("Average Spending by Cluster")

plt.tight_layout()
plt.savefig("customer_segments.png")
plt.show()

# Save CSV
df.to_csv("customers_clustered.csv", index=False)

print("\nSaved:")
print("customer_segments.png")
print("customers_clustered.csv")