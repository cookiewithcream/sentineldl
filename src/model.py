"""The SentinelDL tagger: character + word embeddings -> CNN -> BiLSTM -> BIO.

Architecture (one line per stage, batch B, sequence length T):

    char ids  (B,T)          word ids (B,T)          features (B,T,12)
        |                        |                         |
    Embedding(32)            Embedding(32)                 |
        \\_______________________|_________________________/
                                 |
                        concat  (B,T,76)
                                 |
                 Conv1D(k=5, 96 filters) + ReLU      local character shapes
                                 |
                        BiLSTM(hidden=64)              context both directions
                                 |
                        concat forward+backward (B,T,128)
                                 |
                     Dense(128) + ReLU + dropout(0.3)
                                 |
                        Dense(21) = one score per BIO tag
                                 |
                softmax cross-entropy (training)  /  Viterbi (inference)
"""

import json

import numpy as np

from .nn import Adam, BiLSTM, Conv1D, Dense, Embedding, softmax, softmax_cross_entropy


class SensitiveSpanTagger:
    """The whole network. Layers are composed here and gradients are chained."""

    def __init__(self, n_chars, n_words, n_tags, cfg, seed=42):
        rng = np.random.default_rng(seed)
        self.cfg = cfg
        self.n_tags = n_tags

        # Two embedding tables: one over characters, one over whitespace words.
        self.char_emb = Embedding(n_chars, cfg.emb_char, rng)
        self.word_emb = Embedding(n_words, cfg.emb_word, rng)

        in_dim = cfg.emb_char + cfg.emb_word + cfg.n_features
        self.conv = Conv1D(in_dim, cfg.conv_filters, cfg.conv_kernel, rng, relu=True)
        self.lstm = BiLSTM(cfg.conv_filters, cfg.lstm_hidden, rng)
        self.dense = Dense(2 * cfg.lstm_hidden, cfg.dense_hidden, rng,
                           relu=True, dropout=cfg.dropout)
        self.out = Dense(cfg.dense_hidden, n_tags, rng)

        self.layers = [self.char_emb, self.word_emb, self.conv,
                       self.lstm, self.dense, self.out]

    # ------------------------------------------------------------------
    # plumbing
    # ------------------------------------------------------------------
    def param_grad_pairs(self):
        pairs = []
        for layer in self.layers:
            for name in layer.params:
                pairs.append((layer.params[name], layer.grads[name]))
        return pairs

    def optimiser(self, lr):
        return Adam(self.param_grad_pairs(), lr=lr)

    def n_parameters(self):
        return int(sum(p.size for p, _ in self.param_grad_pairs()))

    # ------------------------------------------------------------------
    # forward / backward
    # ------------------------------------------------------------------
    def forward(self, char_ids, word_ids, feats, training=False):
        ce = self.char_emb.forward(char_ids)      # (B,T,32)
        we = self.word_emb.forward(word_ids)      # (B,T,32)
        x = np.concatenate([ce, we, feats], axis=-1)
        h = self.conv.forward(x)                  # (B,T,96)
        h = self.lstm.forward(h)                  # (B,T,128)
        h = self.dense.forward(h, training=training)
        return self.out.forward(h)                # (B,T,C) logits

    def backward(self, dlogits):
        dh = self.out.backward(dlogits)
        dh = self.dense.backward(dh)
        dh = self.lstm.backward(dh)
        dh = self.conv.backward(dh)
        # embeddings only need their own gradient; the input is not learned
        self.word_emb.backward(dh[:, :, self.cfg.emb_char:self.cfg.emb_char + self.cfg.emb_word])
        self.char_emb.backward(dh[:, :, :self.cfg.emb_char])

    def loss_and_grads(self, batch, class_weight):
        logits = self.forward(batch["char_ids"], batch["word_ids"],
                              batch["feats"], training=True)
        loss, dlogits = softmax_cross_entropy(logits, batch["tags"], class_weight)
        self.backward(dlogits)
        return loss

    def predict_proba(self, char_ids, word_ids, feats):
        logits = self.forward(char_ids, word_ids, feats, training=False)
        return softmax(logits, axis=-1)

    # ------------------------------------------------------------------
    # persistence: weights in .npz, everything else in meta.json
    # ------------------------------------------------------------------
    def state_dict(self):
        state = {}
        for i, layer in enumerate(self.layers):
            for name, arr in layer.params.items():
                state[f"L{i}_{name}"] = arr
        return state

    def load_state_dict(self, state):
        for i, layer in enumerate(self.layers):
            for name in layer.params:
                layer.params[name][...] = state[f"L{i}_{name}"]

    def save(self, weights_path, meta_path, meta):
        np.savez_compressed(weights_path, **self.state_dict())
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)


def load_model(weights_path, meta_path):
    """Rebuild a model from disk. Returns (model, meta)."""
    from .config import Config

    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    cfg = Config.from_dict(meta["config"])
    model = SensitiveSpanTagger(len(meta["char_vocab"]), len(meta["word_vocab"]),
                                len(meta["id2tag"]), cfg, seed=cfg.seed)
    with np.load(weights_path) as npz:
        model.load_state_dict({k: npz[k] for k in npz.files})
    return model, meta
