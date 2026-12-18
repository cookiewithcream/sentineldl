"""A tiny neural-network toolkit written directly in NumPy.

There is no PyTorch / TensorFlow here on purpose: every forward pass and every
backward pass is written out by hand, so the maths of the project is visible
and can be defended line by line.

Every layer follows the same contract:

    params  : dict name -> ndarray      (trainable weights)
    grads   : dict name -> ndarray      (same shapes, accumulated by backward)
    forward(x)  -> y                    (caches whatever backward needs)
    backward(dy) -> dx                  (adds into grads, returns input grad)

The optimiser (Adam) only needs ``params`` / ``grads``, so it does not care
which layer it is updating.
"""

import numpy as np


# --------------------------------------------------------------------------
# Activations and their derivatives
# --------------------------------------------------------------------------
def sigmoid(x):
    # Numerically stable logistic function.
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def relu(x):
    return np.maximum(x, 0.0)


def softmax(x, axis=-1):
    shifted = x - x.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=axis, keepdims=True)


class Layer:
    """Base class: holds parameters and their gradients."""

    def __init__(self):
        self.params = {}
        self.grads = {}

    def forward(self, x, **kwargs):
        raise NotImplementedError

    def backward(self, dy):
        raise NotImplementedError


# --------------------------------------------------------------------------
# Lookup table (character or word embeddings)
# --------------------------------------------------------------------------
class Embedding(Layer):
    """Maps integer ids to dense vectors.

    forward : y[b, t] = W[ids[b, t]]
    backward: dW[id] += dy over every position that used that id
    """

    def __init__(self, vocab_size, dim, rng, scale=0.1):
        super().__init__()
        self.dim = dim
        self.params["W"] = rng.normal(0.0, scale, (vocab_size, dim))
        self.grads["W"] = np.zeros_like(self.params["W"])
        self.ids = None

    def forward(self, ids):
        self.ids = ids
        return self.params["W"][ids]

    def backward(self, dy):
        # np.add.at is the scatter-add: several positions share the same id.
        np.add.at(self.grads["W"], self.ids.reshape(-1), dy.reshape(-1, self.dim))
        return None  # ids are not differentiable


# --------------------------------------------------------------------------
# 1-D convolution over time ("same" padding, one filter bank)
# --------------------------------------------------------------------------
class Conv1D(Layer):
    """Temporal convolution.

    For each output position t:
        y[t] = sum_{k=0..K-1} x[t + k - K//2] @ W[k] + b

    Implemented as K small matrix products instead of one im2col matrix, which
    keeps the backward pass readable:

        dW[k] = x_slice^T @ dy          dx_slice += dy @ W[k]^T
    """

    def __init__(self, in_ch, out_ch, kernel, rng, relu=True):
        super().__init__()
        self.in_ch, self.out_ch, self.k = in_ch, out_ch, kernel
        self.pad = kernel // 2
        self.use_relu = relu
        scale = np.sqrt(2.0 / (kernel * in_ch))
        self.params["W"] = rng.normal(0.0, scale, (kernel, in_ch, out_ch))
        self.params["b"] = np.zeros(out_ch)
        self.grads["W"] = np.zeros_like(self.params["W"])
        self.grads["b"] = np.zeros_like(self.params["b"])
        self.cache = None

    def forward(self, x):
        B, T, _ = x.shape
        xp = np.pad(x, ((0, 0), (self.pad, self.pad), (0, 0)))
        out = np.zeros((B, T, self.out_ch), dtype=x.dtype)
        for j in range(self.k):
            out += xp[:, j:j + T, :] @ self.params["W"][j]
        out += self.params["b"]
        if self.use_relu:
            self.mask = out > 0
            out = out * self.mask
        self.cache = (xp, T)
        return out

    def backward(self, dy):
        xp, T = self.cache
        if self.use_relu:
            dy = dy * self.mask
        dxp = np.zeros_like(xp)
        for j in range(self.k):
            xs = xp[:, j:j + T, :]                       # (B, T, in_ch)
            self.grads["W"][j] += xs.reshape(-1, self.in_ch).T @ dy.reshape(-1, self.out_ch)
            dxp[:, j:j + T, :] += dy @ self.params["W"][j].T
        self.grads["b"] += dy.sum(axis=(0, 1))
        return dxp[:, self.pad:self.pad + T, :]


# --------------------------------------------------------------------------
# Bidirectional LSTM
# --------------------------------------------------------------------------
class BiLSTM(Layer):
    """Two independent LSTMs (forward and reversed) whose outputs are joined.

    LSTM cell at time t (H hidden units, gates in this order: i, f, g, o):

        z  = x_t Wx + h_{t-1} Wh + b
        i  = sigmoid(z[:H])      input gate
        f  = sigmoid(z[H:2H])    forget gate
        g  = tanh(z[2H:3H])      candidate
        o  = sigmoid(z[3H:])     output gate
        c  = f * c_{t-1} + i * g
        h  = o * tanh(c)

    Backward is back-propagation through time: at each step the incoming
    gradient dh is combined with the gradient carried from t+1, and dc with the
    gradient carried from t+1 through the cell state.
    """

    def __init__(self, in_dim, hidden, rng):
        super().__init__()
        self.H = hidden
        for d in ("f", "b"):
            self.params[f"Wx_{d}"] = rng.normal(0.0, 1.0 / np.sqrt(in_dim), (in_dim, 4 * hidden))
            self.params[f"Wh_{d}"] = rng.normal(0.0, 1.0 / np.sqrt(hidden), (hidden, 4 * hidden))
            b = np.zeros(4 * hidden)
            b[hidden:2 * hidden] = 1.0          # forget-gate bias starts at 1
            self.params[f"b_{d}"] = b
            for k in ("Wx", "Wh", "b"):
                self.grads[f"{k}_{d}"] = np.zeros_like(self.params[f"{k}_{d}"])
        self.cache = None

    def _forward_dir(self, x, d):
        B, T, _ = x.shape
        H = self.H
        Wx, Wh, b = self.params[f"Wx_{d}"], self.params[f"Wh_{d}"], self.params[f"b_{d}"]
        h = np.zeros((B, H))
        c = np.zeros((B, H))
        hs = np.empty((B, T, H))
        steps = []
        for t in range(T):
            h_prev, c_prev = h, c
            z = x[:, t, :] @ Wx + h_prev @ Wh + b
            i = sigmoid(z[:, :H])
            f = sigmoid(z[:, H:2 * H])
            g = np.tanh(z[:, 2 * H:3 * H])
            o = sigmoid(z[:, 3 * H:])
            c = f * c_prev + i * g
            tc = np.tanh(c)
            h = o * tc
            hs[:, t, :] = h
            steps.append((x[:, t, :], h_prev, c_prev, i, f, g, o, tc))
        return hs, steps

    def _backward_dir(self, dhs, steps, d, B, T):
        H = self.H
        Wx, Wh = self.params[f"Wx_{d}"], self.params[f"Wh_{d}"]
        dx = np.empty((B, T, Wx.shape[0]))
        dh_next = np.zeros((B, H))
        dc_next = np.zeros((B, H))
        for t in range(T - 1, -1, -1):
            x_t, h_prev, c_prev, i, f, g, o, tc = steps[t]
            dh = dhs[:, t, :] + dh_next
            dc = dc_next + dh * o * (1.0 - tc * tc)
            di = dc * g
            dg = dc * i
            df = dc * c_prev
            do = dh * tc
            dz = np.concatenate([
                di * i * (1.0 - i),
                df * f * (1.0 - f),
                dg * (1.0 - g * g),
                do * o * (1.0 - o),
            ], axis=1)
            self.grads[f"Wx_{d}"] += x_t.T @ dz
            self.grads[f"Wh_{d}"] += h_prev.T @ dz
            self.grads[f"b_{d}"] += dz.sum(axis=0)
            dx[:, t, :] = dz @ Wx.T
            dh_next = dz @ Wh.T
            dc_next = dc * f
        return dx

    def forward(self, x):
        B, T, _ = x.shape
        hf, steps_f = self._forward_dir(x, "f")
        xr = x[:, ::-1, :]
        hb, steps_b = self._forward_dir(xr, "b")
        hb = hb[:, ::-1, :]                       # undo the reversal
        self.cache = (steps_f, steps_b, B, T)
        return np.concatenate([hf, hb], axis=-1)

    def backward(self, dout):
        steps_f, steps_b, B, T = self.cache
        H = self.H
        dxf = self._backward_dir(dout[:, :, :H], steps_f, "f", B, T)
        dhb = dout[:, :, H:][:, ::-1, :]
        dxb = self._backward_dir(dhb, steps_b, "b", B, T)
        return dxf + dxb[:, ::-1, :]


# --------------------------------------------------------------------------
# Fully connected layer with optional ReLU and inverted dropout
# --------------------------------------------------------------------------
class Dense(Layer):
    def __init__(self, in_dim, out_dim, rng, relu=False, dropout=0.0):
        super().__init__()
        self.in_dim, self.out_dim = in_dim, out_dim
        self.use_relu = relu
        self.dropout = dropout
        scale = np.sqrt(2.0 / in_dim) if relu else np.sqrt(1.0 / in_dim)
        self.params["W"] = rng.normal(0.0, scale, (in_dim, out_dim))
        self.params["b"] = np.zeros(out_dim)
        self.grads["W"] = np.zeros_like(self.params["W"])
        self.grads["b"] = np.zeros_like(self.params["b"])
        self.cache = None

    def forward(self, x, training=False):
        out = x @ self.params["W"] + self.params["b"]
        mask = None
        if self.use_relu:
            self.relu_mask = out > 0
            out = out * self.relu_mask
        if training and self.dropout > 0:
            keep = 1.0 - self.dropout
            mask = (np.random.random(out.shape) < keep).astype(out.dtype) / keep
            out = out * mask
        self.cache = (x, mask)
        return out

    def backward(self, dy):
        x, mask = self.cache
        if mask is not None:
            dy = dy * mask
        if self.use_relu:
            dy = dy * self.relu_mask
        flat_x = x.reshape(-1, self.in_dim)
        flat_dy = dy.reshape(-1, self.out_dim)
        self.grads["W"] += flat_x.T @ flat_dy
        self.grads["b"] += flat_dy.sum(axis=0)
        return dy @ self.params["W"].T


# --------------------------------------------------------------------------
# Loss: softmax cross-entropy with per-class weights and a padding mask
# --------------------------------------------------------------------------
def softmax_cross_entropy(logits, tags, class_weight, ignore_index=-1):
    """Returns (loss, dlogits).

    logits       (B, T, C)
    tags         (B, T)   integer tag ids, ``ignore_index`` marks padding
    class_weight (C,)     weight per tag (the background tag gets less)
    """
    B, T, C = logits.shape
    valid = tags != ignore_index
    n_valid = max(int(valid.sum()), 1)

    shifted = logits - logits.max(axis=-1, keepdims=True)
    expd = np.exp(shifted)
    probs = expd / expd.sum(axis=-1, keepdims=True)

    safe_tags = np.where(valid, tags, 0)
    logp = np.log(np.maximum(probs[np.arange(B)[:, None], np.arange(T)[None, :], safe_tags], 1e-12))
    w = class_weight[safe_tags] * valid
    loss = -(w * logp).sum() / n_valid

    # dL/dlogits = (softmax - onehot) * weight / n_valid, zero on padding
    onehot = np.zeros_like(probs)
    onehot[np.arange(B)[:, None], np.arange(T)[None, :], safe_tags] = 1.0
    dlogits = (probs - onehot) * (class_weight[safe_tags] * valid)[..., None] / n_valid
    return float(loss), dlogits


# --------------------------------------------------------------------------
# Optimiser
# --------------------------------------------------------------------------
class Adam:
    """Adam: per-parameter first/second moment estimates."""

    def __init__(self, param_grad_pairs, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.pairs = list(param_grad_pairs)
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m = [np.zeros_like(p) for p, _ in self.pairs]
        self.v = [np.zeros_like(p) for p, _ in self.pairs]
        self.t = 0

    def step(self):
        self.t += 1
        b1t = 1.0 - self.b1 ** self.t
        b2t = 1.0 - self.b2 ** self.t
        for idx, (p, g) in enumerate(self.pairs):
            self.m[idx] = self.b1 * self.m[idx] + (1 - self.b1) * g
            self.v[idx] = self.b2 * self.v[idx] + (1 - self.b2) * (g * g)
            mhat = self.m[idx] / b1t
            vhat = self.v[idx] / b2t
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)

    def zero_grad(self):
        for _, g in self.pairs:
            g[...] = 0.0

    def global_norm(self):
        total = 0.0
        for _, g in self.pairs:
            total += float((g * g).sum())
        return float(np.sqrt(total))

    def clip(self, max_norm):
        norm = self.global_norm()
        if norm > max_norm:
            scale = max_norm / (norm + 1e-12)
            for _, g in self.pairs:
                g *= scale
        return norm
