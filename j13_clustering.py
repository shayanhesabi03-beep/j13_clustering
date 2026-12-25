# -*- coding: utf-8 -*-
"""
تمرین J13 (P1 - P2):
اجرا و مقایسه دو الگوریتم خوشه‌بندی Spectral Clustering و HDBSCAN
با استفاده از HDBSCAN داخلی scikit-learn (بدون نیاز به پکیج جداگانه hdbscan)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_blobs
from sklearn.cluster import SpectralClustering, HDBSCAN


def main():
    # 1. Spectral Clustering روی داده‌های حلقه‌ای (غیرکروی)
    X_circles, _ = make_circles(n_samples=300, factor=0.5, noise=0.05, random_state=42)
    spectral = SpectralClustering(
        n_clusters=2,
        affinity="nearest_neighbors",
        random_state=42,
    )
    labels_spectral = spectral.fit_predict(X_circles)

    # 2. HDBSCAN روی داده‌های با چگالی متغیر + نویز
    X_blobs, _ = make_blobs(
        n_samples=[150, 100, 50],
        centers=[(-4, -4), (0, 2), (5, -2)],
        cluster_std=[0.5, 1.2, 0.4],
        random_state=42,
    )
    rng = np.random.RandomState(42)
    noise = rng.uniform(low=-7, high=7, size=(25, 2))
    X_mixed = np.vstack([X_blobs, noise])

    clusterer = HDBSCAN(min_cluster_size=10)
    labels_hdbscan = clusterer.fit_predict(X_mixed)

    # نمایش خروجی آماری در ترمینال
    n_clusters_hdb = len(set(labels_hdbscan)) - (1 if -1 in labels_hdbscan else 0)
    n_noise_hdb = list(labels_hdbscan).count(-1)
    print(f"Spectral Clustering -> تعداد خوشه‌ها: {len(set(labels_spectral))}")
    print(f"HDBSCAN -> تعداد خوشه‌ها: {n_clusters_hdb} | تعداد نقاط نویز (-1): {n_noise_hdb}")

    # رسم نمودار مقایسه
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(X_circles[:, 0], X_circles[:, 1], c=labels_spectral, cmap="viridis", s=30)
    axes[0].set_title("J13 - Spectral Clustering (Non-Convex Circles)")

    axes[1].scatter(X_mixed[:, 0], X_mixed[:, 1], c=labels_hdbscan, cmap="tab10", s=30)
    axes[1].set_title("J13 - HDBSCAN (Variable Density + Noise = -1)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

output:

PS C:\Program Files\Microsoft VS Code> & 'C:\Users\DSI\AppData\Local\Programs\Python\Python315\python.exe' 'c:\Users\DSI\Desktop\j13_clustering.py'
C:\Users\DSI\AppData\Local\Programs\Python\Python315\Lib\site-packages\sklearn\manifold\_spectral_embedding.py:317: UserWarning: Graph is not fully connected, spectral embedding may not work as expected.
  warnings.warn(
Spectral Clustering -> تعداد خوشه‌ها: 2
HDBSCAN -> تعداد خوشه‌ها: 3 | تعداد نقاط نویز (-1): 14
PS C:\Program Files\Microsoft VS Code> 

