import numpy as np

class SVM:
    def __init__(self, learning_rate=0.001,lambda_parameter=0.01, n_iters=1000):
        self.lr = learning_rate
        self.lp = lambda_parameter
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X, y):
        y_r = np.where(y <= 0, -1, 1)
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0
        for _ in range(self.n_iters):
            for index, xi in enumerate(X):
                c = y_r[index] * (np.dot(xi, self.w) - self.b) >= 1
                if(c):
                    self.w -= self.lr * (2*self.lp*self.w)
                else:
                    self.w -= self.lr * (2*self.lp*self.w - y_r[index]*xi)
                    self.b -= self.lr * y_r[index]

    def predict(self, X):
        linear_output = np.dot(X, self.w) - self.b
        return np.sign(linear_output)


class KernelSVM:
    def __init__(self, learning_rate=0.001, lambda_parameter=0.01, n_iters=1000, gamma=0.5):
        self.lr = learning_rate
        self.lp = lambda_parameter
        self.n_iters = n_iters
        self.gamma = gamma
        self.alphas = None
        self.b = None

    def _kernel(self, X1, X2):
        X_norm = np.sum(X1**2, axis=1).reshape(-1, 1)
        Y_norm = np.sum(X2**2, axis=1).reshape(1, -1)
        dist_sq = X_norm + Y_norm - 2 * np.dot(X1, X2.T)
        return np.exp(-self.gamma * dist_sq)

    def fit(self, X, y):
        y_r = np.where(y <= 0, -1, 1)
        n_samples = X.shape[0]
        self.alphas = np.zeros(n_samples)
        self.b = 0
        K = self._kernel(X, X)

        for _ in range(self.n_iters):
            for index in range(n_samples):
                c = y_r[index] * (np.dot(self.alphas * y_r, K[:, index]) - self.b) >= 1
                if(c):
                    self.alphas -= self.lr * 2 * self.lp * self.alphas
                else:
                    self.alphas[index] += self.lr * y_r[index]
                    self.alphas -= self.lr * 2 * self.lp * self.alphas
                    self.b -= self.lr * y_r[index]

        sv = np.abs(self.alphas) > 1e-5
        self.X_sv = X[sv]
        self.y_sv = y_r[sv]
        self.alphas = self.alphas[sv]

    def predict(self, X):
        K = self._kernel(X, self.X_sv)
        return np.sign(np.dot(self.alphas * self.y_sv, K.T) - self.b)
