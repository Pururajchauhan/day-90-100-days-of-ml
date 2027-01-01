"""
Day 90: Anomaly Detection Basics
100 Days of Machine Learning - original practice code by Pururaj Chauhan.
Reference fork: https://github.com/Pururajchauhan/100-days-of-machine-learning
(original course material belongs to its original author; this code is my own)
"""

import numpy as np

rng = np.random.default_rng(90)
# Three hidden customer groups: (spending, visits per month)
groups = [rng.normal([2000, 2], [400, 0.7], (25, 2)),
          rng.normal([6000, 6], [700, 1.0], (25, 2)),
          rng.normal([12000, 12], [1200, 1.5], (25, 2))]
X = np.vstack(groups)
X = (X - X.mean(axis=0)) / X.std(axis=0)  # scale before distances

# K-Means from scratch, k = 3
centroids = X[rng.choice(len(X), 3, replace=False)]
for _ in range(50):
    dist = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    labels = dist.argmin(axis=1)
    new = np.array([X[labels == k].mean(axis=0) for k in range(3)])
    if np.allclose(new, centroids): break
    centroids = new

print("Topic: Anomaly Detection Basics")
for k in range(3):
    print(f"Cluster {k}: {int((labels == k).sum())} customers, centroid {centroids[k].round(2)}")
