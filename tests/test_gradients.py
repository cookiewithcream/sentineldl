"""Numerical gradient check for every hand-written backward pass.

If a derivative is wrong the network still trains - just badly, and nobody can
tell why. This test perturbs single weights, compares the analytic gradient
with a central difference, and fails loudly if they disagree.

    python -m tests.test_gradients
"""

import numpy as np

from src.config import Config
from src.model import SensitiveSpanTagger
from src.nn import softmax_cross_entropy


def build_tiny(seed=0):
    cfg = Config(max_len=9, emb_char=6, emb_word=5, conv_filters=4, conv_kernel=3,
                 lstm_hidden=3, dense_hidden=5, dropout=0.0, n_features=12)
    model = SensitiveSpanTagger(n_chars=11, n_words=9, n_tags=5, cfg=cfg, seed=seed)
    rng = np.random.default_rng(seed)
    B, T = 2, cfg.max_len
    char_ids = rng.integers(0, 11, (B, T))
    word_ids = rng.integers(0, 9, (B, T))
    feats = rng.random((B, T, cfg.n_features)).astype(np.float32)
    tags = rng.integers(0, 5, (B, T))
    tags[0, -2:] = -1                      # padding
    weight = np.array([0.25, 1.0, 1.0, 1.0, 1.0])
    return model, char_ids, word_ids, feats, tags, weight


def loss_of(model, char_ids, word_ids, feats, tags, weight):
    logits = model.forward(char_ids, word_ids, feats, training=False)
    loss, _ = softmax_cross_entropy(logits, tags, weight)
    return loss


def main():
    model, char_ids, word_ids, feats, tags, weight = build_tiny()

    # analytic gradients
    logits = model.forward(char_ids, word_ids, feats, training=False)
    _, dlogits = softmax_cross_entropy(logits, tags, weight)
    model.backward(dlogits)

    eps = 1e-5
    worst = 0.0
    checked = 0
    for layer_index, layer in enumerate(model.layers):
        for name, param in layer.params.items():
            grad = layer.grads[name]
            flat_param = param.reshape(-1)
            flat_grad = grad.reshape(-1)
            indices = np.random.default_rng(layer_index).integers(
                0, flat_param.size, size=min(6, flat_param.size))
            for idx in indices:
                original = flat_param[idx]
                flat_param[idx] = original + eps
                plus = loss_of(model, char_ids, word_ids, feats, tags, weight)
                flat_param[idx] = original - eps
                minus = loss_of(model, char_ids, word_ids, feats, tags, weight)
                flat_param[idx] = original
                numeric = (plus - minus) / (2 * eps)
                analytic = float(flat_grad[idx])
                denom = max(1e-8, abs(numeric) + abs(analytic))
                rel = abs(numeric - analytic) / denom
                worst = max(worst, rel)
                checked += 1
                if rel > 1e-4:
                    print(f"  MISMATCH {type(layer).__name__}.{name}[{idx}] "
                          f"analytic={analytic:.6e} numeric={numeric:.6e} rel={rel:.2e}")

    print(f"checked {checked} parameter entries")
    print(f"worst relative error: {worst:.2e}")
    if worst < 1e-4:
        print("PASS - analytic gradients match the numerical gradient")
        return 0
    print("FAIL - a backward pass is wrong")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
