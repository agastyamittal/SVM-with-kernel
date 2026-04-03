import numpy as np
from sklearn import datasets
import matplotlib.pyplot as plt
from svm import SVM, KernelSVM

X, y = datasets.make_circles(n_samples=200, noise=0.1, factor=0.5, random_state=42)
y = np.where(y == 0, -1, 1)

s = SVM()
s.fit(X, y)

ks = KernelSVM(gamma=0.5)
ks.fit(X, y)

def plot_decision_boundary(ax, clf, X, y, title):
    pad = 0.5
    x_min, x_max = X[:,0].min()-pad, X[:,0].max()+pad
    y_min, y_max = X[:,1].min()-pad, X[:,1].max()+pad
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdBu)
    ax.contour(xx, yy, Z, colors='k', linewidths=1.5, levels=[0])
    ax.scatter(X[:,0], X[:,1], c=y, cmap=plt.cm.RdBu, edgecolors='k', s=30, zorder=5)
    ax.set_title(title)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
plot_decision_boundary(axes[0], s, X, y, "Linear SVM")
plot_decision_boundary(axes[1], ks, X, y, "Kernel SVM (RBF)")
plt.tight_layout()
plt.show()
