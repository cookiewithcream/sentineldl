# SentinelDL

**Sensitive Data Leakage Detection** — a deep-learning system that reads free text and finds the
sensitive values inside it: e-mails, phone numbers, card numbers, IBANs, national IDs, IP
addresses, API keys, passwords, person names and postal addresses.

The model is written from scratch in NumPy: character and word embeddings, a 1-D convolution, a
bidirectional LSTM, hand-written forward **and** backward passes, an Adam optimiser and a
constrained Viterbi decoder over BIO tags. No PyTorch, no TensorFlow, no scikit-learn — only
`numpy` and `pandas` are installed, so every number in this README can be reproduced on a laptop.

| | |
|---|---|
| Task | character-level sequence labelling (BIO), 10 entity types + background |
| Model | char+word embeddings → Conv1D(96, k=5) → BiLSTM(64) → Dense(128) → BIO softmax → Viterbi |
| Parameters | 171,349 |
| Training | 12 epochs, ~168 s on one CPU core, seed 42 |
| Test F1 (delivered system) | **0.938** micro, 0.960 macro — on templates and names the model never saw |

---

## 1. Quick start

```bash
pip install -r requirements.txt        # numpy + pandas, nothing else

python generate_data.py                # 1. build the corpus  (~1 s)
python train.py                        # 2. train the model   (~3 min on CPU)
python evaluate.py                     # 3. score it on the held-out test split
python detect.py --file samples/sample_document.txt    # 4. use it
python demo.py                         # 5. build reports/demo.html and open it

# or everything at once:
bash run.sh
```

`detect.py` takes either a string or a file:

```bash
python detect.py --text "mail me at sara@example.com or call 01012345678"
python detect.py --file notes.txt --json reports/notes.json --redacted reports/notes.clean.txt
python detect.py --text "..." --no-patterns        # neural model only, no rule layer
```

Output: every span with its type, character offsets and confidence, the redacted text, and an
optional JSON report.

---

## 2. Results (measured, not estimated)

Held-out test split: **800 documents / 1,586 entities**, generated with 20 sentence templates and
24 person names that appear **nowhere** in training. Scoring is exact match: a span counts only if
the type and both character offsets are right.

### Delivered system (model + rule layer)

| Entity | Precision | Recall | F1 | TP | FP | FN | Gold |
|---|---|---|---|---|---|---|---|
| EMAIL | 1.000 | 1.000 | 1.000 | 204 | 0 | 0 | 204 |
| PHONE | 0.947 | 1.000 | 0.973 | 161 | 9 | 0 | 161 |
| CREDIT_CARD | 1.000 | 0.922 | 0.960 | 107 | 0 | 9 | 116 |
| IBAN | 1.000 | 1.000 | 1.000 | 103 | 0 | 0 | 103 |
| NATIONAL_ID | 1.000 | 1.000 | 1.000 | 105 | 0 | 0 | 105 |
| IP | 1.000 | 1.000 | 1.000 | 154 | 0 | 0 | 154 |
| API_KEY | 1.000 | 1.000 | 1.000 | 131 | 0 | 0 | 131 |
| PASSWORD | 0.904 | 0.884 | 0.894 | 122 | 13 | 16 | 138 |
| PERSON | 0.717 | 0.859 | 0.782 | 269 | 106 | 44 | 313 |
| ADDRESS | 0.994 | 0.994 | 0.994 | 160 | 1 | 1 | 161 |

**Micro P 0.922 / R 0.956 / F1 0.938 · macro F1 0.960**

### The neural model alone (no rule layer)

| Entity | Precision | Recall | F1 |
|---|---|---|---|
| EMAIL | 0.944 | 0.995 | 0.969 |
| PHONE | 0.782 | 1.000 | 0.877 |
| CREDIT_CARD | 0.698 | 0.259 | 0.377 |
| IBAN | 1.000 | 1.000 | 1.000 |
| NATIONAL_ID | 0.890 | 1.000 | 0.942 |
| IP | 1.000 | 1.000 | 1.000 |
| API_KEY | 0.658 | 1.000 | 0.794 |
| PASSWORD | 0.539 | 0.652 | 0.590 |
| PERSON | 0.717 | 0.859 | 0.782 |
| ADDRESS | 0.988 | 0.994 | 0.991 |

**Micro P 0.807 / R 0.887 / F1 0.845 · macro F1 0.832**

The gap between the two tables is the honest story of the project: the network reads context and
finds *where* a value is, and the validators fix the *type* when a digit string is ambiguous. The
full report, including the confusion summary, is written to `reports/evaluation.md`.

Training curve (validation F1, held-out templates):

```
epoch   1   2   3   4   5   6   7   8   9  10  11  12
F1   .699 .792 .846 .823 .836 .665 .808 .819 .813 .823 .822 .836
```

Epoch 3 was kept (best validation F1). Epoch 6 shows the classic sign of a step that is too large
late in training — which is why `train.py` decays the learning rate by 0.4 every 4 epochs.

---

## 3. Architecture

```
                      "IBAN EG38 0019 0005 ..."   (one character per time step)
                                   |
        +--------------------------+--------------------------+
        |                          |                          |
  char embedding             word embedding            12 numeric features
  (84 x 32)                  (951 x 32)              (case, digits, cue word,
        |                          |                   proper-noun shape, ...)
        +--------------------------+--------------------------+
                                   |
                          concat (T x 76)
                                   |
                   Conv1D: 96 filters, width 5, ReLU      <- local shapes: "a@b", "4111 1111"
                                   |
                   BiLSTM: 64 units per direction         <- context: "password:" before a token
                                   |
                          concat (T x 128)
                                   |
                   Dense 128 + ReLU + dropout 0.3
                                   |
                   Dense 21 = O, B-/I- for 10 types
                                   |
        training: weighted softmax cross-entropy   inference: constrained Viterbi
                                   |
                    BIO tags  ->  spans  ->  redaction / JSON
```

**Why characters.** Sensitive values have no reliable word boundary — `+20 100 234 5678` is four
"words". Character-level tagging sidesteps tokenisation and keeps the offsets exact, which is what
the evaluation needs.

**Why word embeddings too.** Characters alone cannot tell a name from a company name. The word
embedding adds the context ("password:", "signed by", "IBAN") that the character stream only sees
one letter at a time.

**Why a convolution before the LSTM.** The convolution is cheap and learns local shapes (an `@`,
four digits followed by a space); the LSTM then models the longer context. Stacking them is the
standard CNN-BiLSTM recipe for named-entity recognition, and it trains in seconds here.

**Backward passes are hand-written.** `src/nn.py` implements each layer's gradient analytically;
`tests/test_gradients.py` checks every one of them against a numerical central difference and
prints the worst relative error (currently 1.7e-06). Run it with `python -m tests.test_gradients`.

**Decoding.** A per-character arg-max can emit `I-EMAIL` with no `B-EMAIL` before it. `src/decode.py`
runs Viterbi over a fixed transition matrix that only allows the BIO grammar (O→O|B-X,
B-X→I-X|O|B-Y, I-X→I-X|O|B-Y). The transitions are fixed rather than learned: a small, explainable
choice, at the cost of a little flexibility a full CRF would have.

---

## 4. Which entity comes from which part

| Entity | Found by | Why |
|---|---|---|
| EMAIL, IP | neural model + regex/validator | rigid syntax; the rule guarantees the boundaries |
| CREDIT_CARD | neural model + Luhn + issuer prefix | 15–16 digits, prefix 4/51-55/34/37/..., Luhn checksum |
| IBAN | neural model + mod-97 | ISO 13616 check digits |
| NATIONAL_ID | neural model + 14-digit/date check | Egyptian ID structure |
| PHONE | neural model + digit-count check | formats vary too much for a single regex |
| API_KEY | neural model + known key shapes | `sk_live_`, `AKIA`, `ghp_`, `AIza`, 32-hex |
| PASSWORD | **neural model only** | a password has no syntax; only the cue word gives it away |
| PERSON, ADDRESS | **neural model only** | open-ended; no rule can enumerate names or streets |

The rule layer never *invents* a name, an address or a password — those come from the network.
When a rule span and a model span overlap with different types, `PATTERN_OVERRIDES` in
`src/patterns.py` decides who keeps the space (a Luhn-valid card beats "PHONE"; a mod-97 IBAN beats
"CREDIT_CARD"; a password is never overwritten by an API-key guess).

---

## 5. The data

`generate_data.py` builds the corpus from templates:

* 89 training templates, each mixing 1–4 entities into an ordinary sentence;
* 20 **held-out** templates used only for validation and test;
* 50 + 37 person names for training, 24 + 22 **held-out** names for validation and test;
* 78 benign sentences, 42 of them deliberately hard negatives: `Invoice 2024-5591 was paid on
  12/05/2024`, `Order 4821390 arrived`, `Product PRD-4821-XY is out of stock`, `The password policy
  was updated`;
* every card number is Luhn-valid, every IBAN passes mod-97, every national ID has a real date —
  so the validators can be tested on values that are genuinely valid;
* ~8 % of documents contain no entity at all.

Splits: 4,000 train / 800 validation / 800 test documents, no duplicate documents, everything
regenerated from `--seed 42`.

Because the corpus is generated, the test numbers measure *generalisation to unseen wording and
unseen names*, not generalisation to the open internet. Section 8 says what that means.

---

## 6. Project layout

```
SentinelDL/
├── generate_data.py        build data/train.jsonl, val.jsonl, test.jsonl
├── train.py                train, print loss + validation F1 per epoch, save the model
├── evaluate.py             per-entity P/R/F1 + confusion summary on the test split
├── detect.py               CLI inference (--text / --file), redaction, JSON report
├── demo.py                 self-contained HTML report
├── run.sh                  the whole pipeline end to end
├── Makefile                make data | train | eval | demo | test | clean
├── requirements.txt        numpy, pandas
├── src/
│   ├── config.py           every hyper-parameter and path in one place
│   ├── nn.py               Embedding, Conv1D, BiLSTM, Dense, weighted CE, Adam
│   ├── model.py            the tagger + save/load
│   ├── text.py             vocabularies, tokeniser, 12 per-character features
│   ├── dataset.py          JSONL -> padded batches, BIO tags, word dropout
│   ├── decode.py           tag vocabulary, constrained Viterbi, span extraction
│   ├── patterns.py         regex/checksum layer + merge rules
│   ├── validators.py       Luhn, IBAN mod-97, IPv4, Egyptian national ID
│   ├── metrics.py          exact-match P/R/F1, confusion summary
│   ├── inference.py        Detector: chunking, decoding, merging, redaction
│   ├── train.py, evaluate.py, predict.py, demo.py
│   └── data/
│       ├── lexicon.py      names, streets, cities, templates, distractors
│       └── generate.py     the generator
├── tests/test_gradients.py numerical gradient check
├── data/                   train/val/test JSONL (regenerable)
├── models/                 weights.npz + meta.json (vocabularies, config)
├── reports/                metrics.json, evaluation.md, training_log.csv, demo.html
└── samples/sample_document.txt
```

`models/meta.json` stores the vocabularies and the config inside the model, so `detect.py` works
without the training data being present.

---

## 7. Commands

| Command | What it does |
|---|---|
| `python generate_data.py` | regenerate the corpus (add `--n-train 8000` for a bigger one) |
| `python train.py` | train (add `--epochs 6 --lr 0.001`, or `--resume` to continue) |
| `python train.py --time-budget 90` | stop cleanly after ~90 s and keep a checkpoint |
| `python evaluate.py` | score the saved model, write `reports/evaluation.md` |
| `python detect.py --file f.txt` | detect + redact |
| `python demo.py` | write `reports/demo.html` |
| `python -m tests.test_gradients` | verify every hand-written gradient |
| `bash run.sh` | all of the above in order |

---

## 8. Limitations (read this before the defence)

1. **PERSON is the weakest type (F1 0.78, precision 0.72).** Names are open-ended, and the model
   only sees 87 first/last names in training. It also extends a name into an adjacent capitalised
   label (`Nour El-Sayed National`), because both look like a proper noun to a character model.
   Fixing this properly needs a gazetteer or a pretrained language model.
2. **The corpus is synthetic.** The templates are varied but finite; the model has seen the
   *shapes* of these sentences many times. Real e-mails, chats and scanned forms contain phrasing,
   typos and layout that this corpus does not. Expect the F1 to drop on real text, most for PERSON
   and ADDRESS, least for IBAN/card/IP.
3. **PASSWORD is context-only.** `password: hunter2` is detected because of the cue word. A
   password sitting in a log line with no label next to it is not detectable by this model, and no
   honest model can do it without context.
4. **Training loss reaches ~0.0002 while validation F1 stays ~0.85.** That gap is memorisation of
   the training templates. Word dropout (15 %) and the learning-rate decay limit the damage; more
   templates would be the real fix.
5. **The test set is in English and Latin script.** Arabic text, right-to-left layout and
   mixed-script names are not covered.
6. **Offsets are character offsets into the exact string given.** Normalising text before detection
   (trimming, HTML stripping) shifts them, so normalise first, then detect.

---

## 9. If you have to present it in five minutes

1. **Problem.** Sensitive data leaks through free text — support tickets, logs, e-mails — not only
   through structured databases.
2. **Task definition.** Character-level sequence labelling: every character gets a BIO tag, and
   consecutive `B-X`/`I-X` become a span of type X. Exact-match scoring.
3. **Model.** char+word embeddings → Conv1D → BiLSTM → dense → softmax, all written by hand in
   NumPy, plus constrained Viterbi decoding.
4. **Data.** A generator with templates, format variation, valid checksums and hard negatives;
   the test split uses unseen templates and unseen names.
5. **Results.** Micro F1 0.938 for the delivered system, 0.845 for the network alone; perfect on
   rigid formats, 0.78 on person names.
6. **Honest limitation.** Synthetic data; names need a gazetteer or a pretrained model.

---

<div dir="rtl">

## 10. بالعربي

**SentinelDL** مشروع كشف تسريب البيانات الحساسة باستخدام التعلم العميق. بيقرا نص عادي (تذكرة دعم،
إيميل، لوج) ويطلع منه القيم الحساسة: إيميلات، أرقام تليفونات، أرقام كروت، IBAN، الرقم القومي،
عناوين IP، مفاتيح API، كلمات سر، أسماء أشخاص، وعناوين.

**الفكرة:** النموذج بيشتغل حرف حرف (character-level). كل حرف بياخد تاج من نظام BIO، والتاجات
المتتالية بتتحول لـ span. ده بيخلّي تحديد مكان القيمة دقيق بالحرف، وبيتجنب مشكلة تقسيم الكلام
للكلمات لأن `+20 100 234 5678` مش كلمة واحدة.

**المعمارية:** تمثيل للحروف (32) + تمثيل للكلمات (32) + 12 خاصية لكل حرف → Conv1D بـ96 فلتر →
BiLSTM بـ64 وحدة في كل اتجاه → طبقة كثيفة 128 → 21 تاج → فك تشفير Viterbi مقيّد بقواعد BIO.
كل الـforward والـbackward مكتوبين بالإيد بـ NumPy، من غير PyTorch أو TensorFlow.

**الأرقام الحقيقية** (تيست 800 مستند / 1586 كيان، قوالب وأسماء ما شافهاش الموديل في التدريب):

| النوع | Precision | Recall | F1 |
|---|---|---|---|
| EMAIL | 1.000 | 1.000 | 1.000 |
| PHONE | 0.947 | 1.000 | 0.973 |
| CREDIT_CARD | 1.000 | 0.922 | 0.960 |
| IBAN | 1.000 | 1.000 | 1.000 |
| NATIONAL_ID | 1.000 | 1.000 | 1.000 |
| IP | 1.000 | 1.000 | 1.000 |
| API_KEY | 1.000 | 1.000 | 1.000 |
| PASSWORD | 0.904 | 0.884 | 0.894 |
| PERSON | 0.717 | 0.859 | 0.782 |
| ADDRESS | 0.994 | 0.994 | 0.994 |

Micro F1 **0.938** للنظام النهائي، و**0.845** للشبكة العصبية لوحدها. التدريب 12 epoch في حوالي
3 دقايق على CPU واحد، والوزن النهائي 171,349 باراميتر.

**التشغيل:**

```bash
pip install -r requirements.txt
python generate_data.py     # بناء البيانات
python train.py             # التدريب
python evaluate.py          # التقييم على التيست
python detect.py --file samples/sample_document.txt
python demo.py              # تقرير HTML تفتحيه في المتصفح
```

**الطبقة الهجينة:** الأرقام اللي ليها شكل ثابت (كروت، IBAN، IP، إيميل، مفاتيح API) بيأكدها
الموديل بقواعد تحقق (Luhn للكروت، mod-97 للـIBAN). الأسماء والعناوين وكلمات السر بتيجي من
الشبكة العصبية بس، لأن مفيش قاعدة تقدر تحصرها. الجدول في القسم 4 بيوضح كل نوع جاي من فين.

**حدود لازم تتقال في المناقشة:** البيانات مولّدة من قوالب، فالأرقام بتقيس التعميم على صياغة
وأسماء جديدة مش على الإنترنت الحقيقي. أضعف نوع هو أسماء الأشخاص (F1 0.78) لأن الأسماء مفتوحة
والقوالب محدودة. لو النص عربي مش مدعوم حاليًا.

</div>

---

### Licence / data

All names, streets, numbers and keys in the corpus are generated; no real personal data is used.
The code is yours to submit and modify.
