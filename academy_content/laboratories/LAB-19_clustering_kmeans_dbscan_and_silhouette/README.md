# LAB-19: Clustering — k-Means++, DBSCAN & Silhouette from Scratch

**Topics:** M057, M059, M060 | **Compute Tier:** `cpu_only`

## Objectives
- Implement $D^2$-weighted `k-means++` initialization and Lloyd iterations.
- Implement density-based DBSCAN (`eps`, `min_samples`) labeling outliers as `-1`.
- Implement exact Silhouette score from scratch in pure NumPy.

## Tasks
1. Complete `kmeans_pp(X, k, seed)` in `starter.py`.
2. Complete `dbscan(X, eps, min_samples)` returning cluster labels (`-1` for noise).
3. Complete `silhouette_score_scratch(X, labels)`.

## Verification
```bash
python3 -m unittest test_lab.py -v
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py
```

## Extension Challenges
- Compute Adjusted Rand Index (ARI) between `kmeans_pp` and ground-truth labels on spherical vs. non-convex clusters.
