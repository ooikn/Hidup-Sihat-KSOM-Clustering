import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

##Task 1(a)
df = pd.read_csv("STINK3014_Assignment02_Customer_Lifestyle.csv")
print("Data Familiarization")
print(df.isnull().sum().to_frame("Missing Values"))
corr = df.drop(columns=['ID']).corr()
corr.describe()
##Task 1(b)
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().rename("r").reset_index()
pairs["abs_r"] = pairs["r"].abs()
pairs.sort_values("abs_r", ascending=False).head(6).round(3)

##Task 2(a): Determine Optimal K Using Elbow Method
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

features = ['Age', 'BMI', 'Workout_Freq',
    'Avg_Steps', 'Monthly_Spend', 'Stress_Level',
    'Sleep_Hours', 'Diet_Quality']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
wcss = []
for k in range(2,11):
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    km.fit(X_scaled)
    wcss.append(km.inertia_)
plt.plot(range(2,11), wcss, marker='o')
plt.xlabel("K")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

##Task 2(b): Select Optimal K
from sklearn.metrics import silhouette_score

sil = []
for k in range(2,11):
    model = KMeans(n_clusters=k,random_state=42,n_init=20)
    labels = model.fit_predict(X_scaled)
    sil.append(silhouette_score(X_scaled,labels))
    
print("\nK-Means Elbow Method Results")
k_table = pd.DataFrame({"K":range(2,11),"WCSS":wcss,"WCSS Reduction":[np.nan]+list(np.diff(wcss)*-1),"Silhouette":sil}).round(3)
print(k_table)
print("\nSelected Optimal K")
optimal_k = 6
print("K =",optimal_k)

##Task 2(c): Train K-Means Model
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=20)
df['KMeans_Cluster'] = kmeans.fit_predict(X_scaled)

##Task 2(d): Cluster Centroids
kmeans_centroids = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_),
    columns=features).round(2)
print("\nK-Means Cluster Centroids")
print(kmeans_centroids)

##Task 2(e): Cluster Profiling
kmeans_profile = df.groupby("KMeans_Cluster")[features].mean().round(2)
kmeans_profile.insert(0, "Size", df["KMeans_Cluster"].value_counts().sort_index())
print("\nK-Means Cluster Profiles")
print(kmeans_profile)

##Task 3(a): Train SOM and cluster the neuron weight vectors (K = 2 to 10)
from minisom import MiniSom
som_x, som_y = 10, 10
som = MiniSom(som_x, som_y, X_scaled.shape[1], sigma=2.0, learning_rate=0.1, random_seed=42)
som.pca_weights_init(X_scaled)
som.train(X_scaled, 100 * len(X_scaled), random_order=True)
weight_vectors = som.get_weights().reshape(-1, X_scaled.shape[1])
bmu = np.array([som.winner(x) for x in X_scaled])
bmu_idx = bmu[:, 0] * som_y + bmu[:, 1]
rows = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(weight_vectors)
    rows.append([k, km.inertia_, silhouette_score(X_scaled, km.labels_[bmu_idx])])
ksom_k = pd.DataFrame(rows, columns=["K", "WCSS", "Silhouette"]).round(3)
print("\nKSOM K=2 To 10 Evaluation")
print(ksom_k)
plt.plot(ksom_k["K"], ksom_k["WCSS"], marker='o')
plt.xlabel("K")
plt.ylabel("WCSS")
plt.title("Elbow - KSOM neuron weight vectors (PCA Init)")
plt.show()

##Task 3(b): Learning rate and epoch experiments (one parameter at a time)
results = []
for lr in [0.01, 0.05, 0.1, 0.5, 0.9]:
    s = MiniSom(som_x, som_y, X_scaled.shape[1], sigma=2.0, learning_rate=lr, random_seed=42)
    s.pca_weights_init(X_scaled)
    s.train(X_scaled, 100 * len(X_scaled), random_order=True)
    results.append(["LR", lr, 100, s.quantization_error(X_scaled), s.topographic_error(X_scaled)])
for ep in [10, 50, 100, 500, 1000]:
    s = MiniSom(som_x, som_y, X_scaled.shape[1], sigma=2.0, learning_rate=0.1, random_seed=42)
    s.pca_weights_init(X_scaled)
    s.train(X_scaled, ep * len(X_scaled), random_order=True)
    results.append(["Epochs", 0.1, ep, s.quantization_error(X_scaled), s.topographic_error(X_scaled)])
exp = pd.DataFrame(results, columns=["Varied", "Learning Rate", "Epochs", "QE", "TE"]).round(4)
print("\nKSOM Learning Rate and Epoch Experiments")
print(exp)

##Task 3(c): Best KSOM model (lr 0.1, 500 epochs) and cluster profiles
som = MiniSom(som_x, som_y, X_scaled.shape[1], sigma=2, learning_rate=0.1, random_seed=42)
som.pca_weights_init(X_scaled)
som.train(X_scaled, 500 * len(X_scaled), random_order=True)
print("QE:", round(som.quantization_error(X_scaled), 4), "TE:", round(som.topographic_error(X_scaled), 4))
weight_vectors = som.get_weights().reshape(-1, X_scaled.shape[1])
ksom_kmeans = KMeans(n_clusters=optimal_k, n_init=100, random_state=42).fit(weight_vectors)
neuron_cluster = ksom_kmeans.labels_.reshape(som_x, som_y)
df["KSOM_Cluster"] = [neuron_cluster[som.winner(x)] for x in X_scaled]
cluster_profiles = df.groupby("KSOM_Cluster")[features].mean().round(2)
cluster_profiles.insert(0, "Size", df["KSOM_Cluster"].value_counts().sort_index())
print("Silhouette:", round(silhouette_score(X_scaled, df["KSOM_Cluster"]), 3))
print("\nKSOM Cluster Profiles")
print(cluster_profiles)

##Task 3(c): U-matrix, hit map and neuron cluster map
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
ax[0].pcolor(som.distance_map().T, cmap="bone_r"); ax[0].set_title("U-Matrix")
ax[1].pcolor(som.activation_response(X_scaled).T, cmap="viridis"); ax[1].set_title("Hit map")
ax[2].pcolor(neuron_cluster.T, cmap="tab10", vmin=0, vmax=9); ax[2].set_title("Neuron clusters")
plt.tight_layout(); plt.show()

# Get (x, y) BMU coordinates for each scaled customer record
bmu_coords = np.array([som.winner(d) for d in X_scaled])
w_x = bmu_coords[:, 0]
w_y = bmu_coords[:, 1]

ksom_labels = df["KSOM_Cluster"].to_numpy()
cluster_names = {c: f"Cluster {c}" for c in range(optimal_k)}
palette = plt.get_cmap("tab10")
rng = np.random.default_rng(42)

plt.figure(figsize=(8, 8))
plt.pcolor(som.distance_map().T, cmap="gist_yarg", alpha=0.25)
plt.colorbar(label="U-Matrix Distance")

for c in np.unique(ksom_labels):
    idx = ksom_labels == c
    n_pts = np.sum(idx)
    jitter_x = (rng.random(n_pts) - 0.5) * 0.75
    jitter_y = (rng.random(n_pts) - 0.5) * 0.75

    plt.scatter(
        w_x[idx] + 0.5 + jitter_x,
        w_y[idx] + 0.5 + jitter_y,
        s=45,
        color=palette(c),
        edgecolors="black",
        linewidths=0.4,
        alpha=0.85,
        label=cluster_names.get(c, f"Cluster {c}"),
    )

plt.title("KSOM U-Matrix with Jittered Customer Cluster Distribution")
plt.xlabel("SOM X Axis")
plt.ylabel("SOM Y Axis")
plt.xticks(np.arange(0.5, som._weights.shape[0], 1), range(som._weights.shape[0]))
plt.yticks(np.arange(0.5, som._weights.shape[1], 1), range(som._weights.shape[1]))
plt.legend(bbox_to_anchor=(1.22, 1), loc="upper left", title="KSOM Cluster")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()

##Task 3(c): Cluster labels and programme recommendation rules
cluster_info = pd.DataFrame({"KSOM_Cluster": [0,1,2,3,4,5],
    "Label": ["Premium Fitness Enthusiasts", "Inactive Wellness Members", "High-Stress Active Members", "Poor Nutrition Lifestyle Group", "Weight Management Candidates", "Balanced Healthy Lifestyle Members"],
    "Recommendation": ["Premium Personal Training Programme", "Beginner Fitness and Physical Activity Programme", "Stress Management and Sleep Improvement Programme", "Nutrition and Healthy Eating Programme", "Weight Management and Guided Exercise Programme", "Balanced Lifestyle and Wellness Programme"]})
print("\nKSOM Cluster Labels and Programme Recommendations")
print(cluster_info)

##Task 3(d)(i): Classify A to D
new_customers = pd.DataFrame({'Age':[50,28,44,25], 'BMI':[28,34.1,23,21], 'Workout_Freq':[6,7,5,8], 'Avg_Steps':[6638,2000,8000,10000],
    'Monthly_Spend':[60,87,300,200], 'Stress_Level':[3,3,5,7], 'Sleep_Hours':[7.9,7,8,6], 'Diet_Quality':[5,6,3,4]}, index=['A','B','C','D'])
new_scaled = scaler.transform(new_customers[features])
weights = som.get_weights()
new_customers["BMU"] = [som.winner(x) for x in new_scaled]
new_customers["Predicted_Cluster"] = [neuron_cluster[som.winner(x)] for x in new_scaled]
new_customers["Distance"] = [np.linalg.norm(x - weights[som.winner(x)]) for x in new_scaled]
print("\nCustomer A-D Classification")
print(new_customers.round(2).to_string(line_width=200))

##Task 3(d)(ii): Cluster, label and programme for each customer
result = new_customers.reset_index().rename(columns={"index": "Customer"}).merge(cluster_info, left_on="Predicted_Cluster", right_on="KSOM_Cluster", how="left")
print(result[["Customer", "Predicted_Cluster", "Label", "Recommendation", "Distance"]].round(2))
print("\nCustomer A-D Classification with Cluster Label and Programme Recommendation")
print(pd.DataFrame(new_scaled, index=new_customers.index, columns=features).round(2))

##Task 4(a): Compare K-Means and KSOM clusters
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, davies_bouldin_score
ct = pd.crosstab(df["KMeans_Cluster"], df["KSOM_Cluster"])
print("/nK-Means vs KSOM Cluster Comparison/n")
print(ct)
print((ct.div(ct.sum(axis=1), axis=0) * 100).round(0))
print("ARI:", round(adjusted_rand_score(df["KMeans_Cluster"], df["KSOM_Cluster"]), 3), "NMI:", round(normalized_mutual_info_score(df["KMeans_Cluster"], df["KSOM_Cluster"]), 3))

##Task 4(b): Cluster quality of K-Means vs KSOM
pd.DataFrame({"Silhouette": [silhouette_score(X_scaled, df["KMeans_Cluster"]), silhouette_score(X_scaled, df["KSOM_Cluster"])],
    "Davies-Bouldin": [davies_bouldin_score(X_scaled, df["KMeans_Cluster"]), davies_bouldin_score(X_scaled, df["KSOM_Cluster"])]}, index=["K-Means", "KSOM"]).round(3)

##Task 5: Export the trained KSOM for the web app
w = som.get_weights()
d = np.array([np.linalg.norm(x - w[som.winner(x)]) for x in X_scaled])
np.savez(
    "ksom_model.npz",
    weights=w,
    neuron_cluster=neuron_cluster,
    mean=scaler.mean_,
    scale=scaler.scale_,
    features=np.array(features),
    dist_p75=np.percentile(d, 75),
    dist_p95=np.percentile(d, 95),
    feat_min=X.min().to_numpy(),
    feat_max=X.max().to_numpy(),
)
