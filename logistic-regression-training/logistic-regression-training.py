import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def _w_gradient(X: np.ndarray, P: np.ndarray, y: np.ndarray) -> np.ndarray:
    assert X.shape[0] == P.shape[0] == y.shape[0]
    w = (np.dot(np.transpose(X),(P-y)))/np.size(P)
    assert w.shape == (X.shape[1], 1)
    return w

def _b_gradient(P: np.ndarray, y: np.ndarray) -> np.float:
    assert np.size(P) == np.size(y)
    b = np.sum(P-y)/np.size(P)
    return b

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    n = X.shape[1]
    w, b = np.zeros([n,1]), 0
    y = y[:, None]
    for k in range(steps):
        P = _sigmoid(np.dot(X,w)+b)
        w = w - lr * _w_gradient(X,P,y)
        b = b - lr * _b_gradient(P,y)
    print(w)
    return w.ravel(), b