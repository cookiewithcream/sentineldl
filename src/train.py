"""Train the SentinelDL tagger.

    python train.py                  # full run, reads data/, writes models/
    python train.py --epochs 3       # shorter run
    python train.py --resume         # continue an interrupted run
    python train.py --time-budget 90 # stop cleanly after ~90 s, keep a checkpoint

Each epoch:
    length-bucketed batches -> forward -> weighted cross-entropy -> backward
    -> gradient clip -> Adam step -> decode the validation split -> entity F1

Training is resumable: after every epoch a checkpoint holds the weights, the
Adam moments and the best epoch so far, so a slow machine can train in several
sittings without losing progress. The best epoch (by validation F1) is what
ends up in models/weights.npz, together with the vocabularies and the config
needed to rebuild the network.

Reproducibility: the batch order and the dropout masks for epoch N are derived
from ``seed * 1000 + N``, so a run split into three sittings produces exactly
the same weights as one long run.
"""

import argparse
import csv
import json
import time
from datetime import datetime, timezone

import numpy as np

from .config import (Config, ENTITY_TYPES, META_PATH, MODEL_DIR, REPORT_DIR,
                     TRAIN_PATH, VAL_PATH, WEIGHTS_PATH)
from .dataset import build_vocabs, encode_dataset, load_jsonl, make_batch
from .decode import allowed_transitions, build_tag_vocab
from .inference import decode_batch
from .metrics import format_table, prf
from .model import SensitiveSpanTagger

BANNER = "SentinelDL - Sensitive Data Leakage Detection"
ARCHITECTURE = ("char+word embeddings -> Conv1D(k=5,96) + ReLU -> BiLSTM(64) "
                "-> Dense(128)+ReLU+dropout -> BIO softmax -> constrained Viterbi")
CHECKPOINT_PATH = MODEL_DIR / "checkpoint.npz"


def make_batches(lengths, batch_size, rng):
    """Length-bucketed mini-batches.

    Padding every document to the longest one in its batch wastes work and
    feeds the backward LSTM a tail of zeros. Sorting inside a pool of 50
    batches keeps sequences similar in length while the pool order stays
    random.
    """
    order = rng.permutation(len(lengths))
    pool_size = 50 * batch_size
    batches = []
    for start in range(0, len(order), pool_size):
        pool = order[start:start + pool_size]
        pool = pool[np.argsort([lengths[i] for i in pool], kind="stable")]
        for offset in range(0, len(pool), batch_size):
            batches.append(pool[offset:offset + batch_size])
    rng.shuffle(batches)
    return batches


def evaluate(model, examples, gold_spans, id2tag, allowed):
    preds = decode_batch(model, examples, id2tag, allowed)
    return prf(gold_spans, preds, ENTITY_TYPES), preds


# --------------------------------------------------------------------------
# checkpointing
# --------------------------------------------------------------------------
def save_checkpoint(model, optimiser, state):
    payload = {}
    for key, value in model.state_dict().items():
        payload[f"model_{key}"] = value
    for index, moment in enumerate(optimiser.m):
        payload[f"adam_m_{index}"] = moment
    for index, moment in enumerate(optimiser.v):
        payload[f"adam_v_{index}"] = moment
    for index, value in enumerate(state["best_state"].values()):
        payload[f"best_{index}"] = value
    payload["state"] = np.array(json.dumps({
        "epoch": state["epoch"], "best_f1": state["best_f1"],
        "best_epoch": state["best_epoch"], "history": state["history"],
        "adam_t": optimiser.t,
        "best_keys": list(state["best_state"].keys()),
    }))
    np.savez_compressed(CHECKPOINT_PATH, **payload)


def load_checkpoint(model, optimiser):
    with np.load(CHECKPOINT_PATH) as npz:
        meta = json.loads(str(npz["state"]))
        for key, value in model.state_dict().items():
            value[...] = npz[f"model_{key}"]
        for index in range(len(optimiser.m)):
            optimiser.m[index][...] = npz[f"adam_m_{index}"]
            optimiser.v[index][...] = npz[f"adam_v_{index}"]
        optimiser.t = meta["adam_t"]
        best_state = {key: npz[f"best_{i}"] for i, key in enumerate(meta["best_keys"])}
    return meta, best_state


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train SentinelDL.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--limit-train", type=int, default=0, help="debug: fewer docs")
    parser.add_argument("--limit-val", type=int, default=0, help="debug: fewer docs")
    parser.add_argument("--resume", action="store_true", help="continue from models/checkpoint.npz")
    parser.add_argument("--time-budget", type=float, default=0,
                        help="stop after the current epoch once this many seconds passed")
    args = parser.parse_args(argv)

    cfg = Config()
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr
    if args.seed is not None:
        cfg.seed = args.seed

    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    train_records = load_jsonl(TRAIN_PATH)
    val_records = load_jsonl(VAL_PATH)
    if args.limit_train:
        train_records = train_records[:args.limit_train]
    if args.limit_val:
        val_records = val_records[:args.limit_val]

    char_vocab, word_vocab = build_vocabs(train_records, cfg.word_min_count)
    tag2id, id2tag = build_tag_vocab(ENTITY_TYPES)

    train_examples = encode_dataset(train_records, char_vocab, word_vocab, tag2id, cfg.max_len)
    val_examples = encode_dataset(val_records, char_vocab, word_vocab, tag2id, cfg.max_len)
    gold_val = [ex["spans"] for ex in val_examples]
    lengths = [len(ex["text"]) for ex in train_examples]

    model = SensitiveSpanTagger(len(char_vocab), len(word_vocab), len(id2tag),
                                cfg, seed=cfg.seed)
    allowed = allowed_transitions(id2tag)
    optimiser = model.optimiser(cfg.lr)

    start_epoch, best_f1, best_epoch = 1, -1.0, 0
    best_state, history = None, []

    if args.resume and CHECKPOINT_PATH.exists():
        meta, best_state = load_checkpoint(model, optimiser)
        start_epoch = meta["epoch"] + 1
        best_f1, best_epoch = meta["best_f1"], meta["best_epoch"]
        history = meta["history"]
        print(f"resumed from {CHECKPOINT_PATH.name} at epoch {start_epoch}")

    print(BANNER)
    print(f"architecture : {ARCHITECTURE}")
    print(f"parameters   : {model.n_parameters():,}")
    print(f"vocabulary   : {len(char_vocab)} chars, {len(word_vocab)} words")
    print(f"data         : {len(train_examples)} train docs, {len(val_examples)} val docs")
    print(f"config       : epochs={cfg.epochs} batch={cfg.batch_size} lr={cfg.lr} "
          f"max_len={cfg.max_len} seed={cfg.seed}")
    print()

    class_weight = np.ones(len(id2tag), dtype=np.float64)
    class_weight[tag2id["O"]] = cfg.o_weight

    started = time.time()
    stop_early = False

    for epoch in range(start_epoch, cfg.epochs + 1):
        # deterministic per-epoch randomness, so a chunked run == a single run
        epoch_rng = np.random.default_rng(cfg.seed * 1000 + epoch)
        np.random.seed(cfg.seed * 1000 + epoch)

        # step decay: a large step early, a small one once the model has
        # learned the easy structure (stops the late-epoch instability)
        optimiser.lr = cfg.lr * (cfg.lr_decay ** (epoch // cfg.lr_decay_every))

        epoch_start = time.time()
        total_loss, n_batches = 0.0, 0

        for indices in make_batches(lengths, cfg.batch_size, epoch_rng):
            batch = make_batch([train_examples[i] for i in indices], cfg.max_len,
                               word_dropout=cfg.word_dropout, rng=epoch_rng)
            loss = model.loss_and_grads(batch, class_weight)
            optimiser.clip(cfg.clip)
            optimiser.step()
            optimiser.zero_grad()
            total_loss += loss
            n_batches += 1

        elapsed = time.time() - epoch_start
        result, _ = evaluate(model, val_examples, gold_val, id2tag, allowed)
        micro = result["micro"]
        mean_loss = total_loss / max(n_batches, 1)
        print(f"epoch {epoch:2d}/{cfg.epochs}  lr {optimiser.lr:.1e}  loss {mean_loss:.4f}  "
              f"val P {micro['precision']:.3f}  R {micro['recall']:.3f}  "
              f"F1 {micro['f1']:.3f}  ({elapsed:.1f}s)", flush=True)

        history.append({"epoch": epoch, "loss": round(mean_loss, 5),
                        "val_precision": round(micro["precision"], 5),
                        "val_recall": round(micro["recall"], 5),
                        "val_f1": round(micro["f1"], 5),
                        "seconds": round(elapsed, 2)})

        if micro["f1"] > best_f1:
            best_f1, best_epoch = micro["f1"], epoch
            best_state = {k: v.copy() for k, v in model.state_dict().items()}

        save_checkpoint(model, optimiser, {"epoch": epoch, "best_f1": best_f1,
                                           "best_epoch": best_epoch,
                                           "history": history,
                                           "best_state": best_state})

        if args.time_budget and (time.time() - started) > args.time_budget and epoch < cfg.epochs:
            print(f"time budget reached; checkpoint saved at epoch {epoch}. "
                  f"Resume with: python train.py --resume")
            stop_early = True
            break

    total_time = time.time() - started

    if stop_early:
        return {"stopped_early": True, "epoch": history[-1]["epoch"]}

    if best_state is not None:
        model.load_state_dict(best_state)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": "SentinelDL",
        "subtitle": "Sensitive Data Leakage Detection",
        "architecture": ARCHITECTURE,
        "entity_types": ENTITY_TYPES,
        "id2tag": id2tag,
        "tag2id": tag2id,
        "char_vocab": char_vocab,
        "word_vocab": word_vocab,
        "config": cfg.to_dict(),
        "n_parameters": model.n_parameters(),
        "best_epoch": best_epoch,
        "best_val_f1": round(best_f1, 5),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_seconds": round(total_time, 2),
        "epochs_trained": len(history),
    }
    model.save(WEIGHTS_PATH, META_PATH, meta)

    with open(REPORT_DIR / "training_log.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    final, _ = evaluate(model, val_examples, gold_val, id2tag, allowed)
    print()
    print(format_table(final["per_type"], "validation, per entity (best epoch)"))
    print(f"\nmicro F1 {final['micro']['f1']:.4f} | macro F1 {final['macro_f1']:.4f} "
          f"| best epoch {best_epoch}")
    print(f"saved {WEIGHTS_PATH.name} + {META_PATH.name} in {MODEL_DIR}")
    print(f"training time {total_time:.1f}s for {len(history)} epochs")
    return {"best_f1": best_f1, "seconds": total_time, "history": history}


if __name__ == "__main__":
    main()
