# ==============================================
# 🧠 Customer Segmentation using RFM + KMeans
# ==============================================

# 1) Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.manifold import TSNE
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import joblib
import warnings
warnings.filterwarnings("ignore")

# 2) Load Dataset
#    Example: UCI Online Retail dataset (often named "OnlineRetail.xlsx")
#    Replace path as needed (CSV works too if you load and parse dates).
data_path = Path("OnlineRetail.xlsx")
if not data_path.exists():
    raise FileNotFoundError(
        "OnlineRetail.xlsx not found. Place the file in the working directory "
        "or update the path in the code."
    )

# The Online Retail dataset has an 'InvoiceDate' column with datetimes.
df = pd.read_excel(data_path)

print("Raw shape:", df.shape)
display(df.head(3))

# 3) Data Cleaning
# - drop rows without CustomerID
# - drop cancellations (InvoiceNo starting with 'C')
# - keep positive Quantity and UnitPrice
df = df[pd.notnull(df["CustomerID"])]
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

print("After cleaning:", df.shape)

# 4) RFM Feature Engineering
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("TotalPrice", "sum"),
)

display(rfm.head())

# 5) Preprocessing: (optional) log Monetary, scale features
rfm_proc = rfm.copy()
rfm_proc["Monetary"] = np.log1p(rfm_proc["Monetary"])

scaler = StandardScaler()
X = scaler.fit_transform(rfm_proc)

print("Scaled RFM shape:", X.shape)

# 6) Elbow Method (WCSS)
wcss = []
K = range(2, 11)
for k in K:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X)
    wcss.append(km.inertia_)

plt.figure(figsize=(6,4))
plt.plot(list(K), wcss, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("WCSS (Inertia)")
plt.title("Elbow Method")
plt.grid(True)
plt.show()

# 7) Silhouette Scores
for k in range(2, 8):
    labels = KMeans(n_clusters=k, random_state=42).fit_predict(X)
    sil = silhouette_score(X, labels)
    print(f"k={k}: silhouette={sil:.4f}")

# 8) GridSearchCV for KMeans (tuning k, init, max_iter)
#    We'll create a Pipeline(scaler->kmeans) for completeness, but we've already scaled.
#    Here we pass pre-scaled X to avoid data leakage across steps. The scorer will refit within CV.
from sklearn.metrics import make_scorer

def pipeline_silhouette(estimator, X_val, y_val=None):
    # Fit the pipeline on X_val and compute silhouette on the same (unsupervised)
    estimator.fit(X_val)
    labels = estimator.named_steps["kmeans"].labels_
    return silhouette_score(X_val, labels)

silhouette_scorer = make_scorer(pipeline_silhouette, greater_is_better=True)

pipe = Pipeline([
    ("kmeans", KMeans(random_state=42))
])

param_grid = {
    "kmeans__n_clusters": list(range(2, 11)),
    "kmeans__init": ["k-means++", "random"],
    "kmeans__max_iter": [100, 300, 500]
}

# Note: CV folds in unsupervised settings are heuristic; this still works to compare configs.
grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring=silhouette_scorer,
    cv=3,
    n_jobs=-1,
    verbose=0,
)

grid.fit(X)
print("\nBest params from GridSearchCV:", grid.best_params_)
print("Best silhouette score:", grid.best_score_)

best_k = grid.best_params_["kmeans__n_clusters"]

# 9) Final model with best_k
kmeans_final = KMeans(n_clusters=best_k, random_state=42)
cluster_labels = kmeans_final.fit_predict(X)
rfm_proc["Cluster"] = cluster_labels

# Merge cluster labels back with original (unscaled) RFM for interpretation
rfm_out = rfm.copy()
rfm_out["Cluster"] = cluster_labels

print("\nCluster counts:")
print(rfm_out["Cluster"].value_counts().sort_index())

print("\nCluster centroids (mean of raw RFM):")
display(rfm_out.groupby("Cluster")[["Recency","Frequency","Monetary"]].mean().round(2))

# 10) PCA visualization (2D)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)

plt.figure(figsize=(6,5))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=rfm_proc["Cluster"], legend="full")
plt.title("Customer Segments (PCA)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()

# 11) t-SNE visualization (2D)
tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
X_tsne = tsne.fit_transform(X)

plt.figure(figsize=(6,5))
sns.scatterplot(x=X_tsne[:,0], y=X_tsne[:,1], hue=rfm_proc["Cluster"], legend="full")
plt.title("Customer Segments (t-SNE)")
plt.xlabel("Dim 1")
plt.ylabel("Dim 2")
plt.show()

# 12) Export artifacts for app/deployment
# Save scaler and kmeans model for reuse (e.g., Streamlit app)
joblib.dump(scaler, "rfm_scaler.joblib")
joblib.dump(kmeans_final, "rfm_kmeans.joblib")

# Also save clustered table
rfm_out.reset_index().to_csv("rfm_clusters.csv", index=False)

print("\nSaved: rfm_scaler.joblib, rfm_kmeans.joblib, rfm_clusters.csv")
