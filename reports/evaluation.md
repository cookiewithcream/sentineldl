# SentinelDL evaluation

Generated: 2026-12-18T00:43:10+00:00
Test documents: 800 (never seen during training)
Model: 171,349 parameters, best epoch 3

Exact-match scoring: a span counts only if the type and both character offsets match.

## Model only (neural tagger)

| Entity | Precision | Recall | F1 | TP | FP | FN | Gold |
|---|---|---|---|---|---|---|---|
| EMAIL | 0.944 | 0.995 | 0.969 | 203 | 12 | 1 | 204 |
| PHONE | 0.782 | 1.000 | 0.877 | 161 | 45 | 0 | 161 |
| CREDIT_CARD | 0.698 | 0.259 | 0.377 | 30 | 13 | 86 | 116 |
| IBAN | 1.000 | 1.000 | 1.000 | 103 | 0 | 0 | 103 |
| NATIONAL_ID | 0.890 | 1.000 | 0.942 | 105 | 13 | 0 | 105 |
| IP | 1.000 | 1.000 | 1.000 | 154 | 0 | 0 | 154 |
| API_KEY | 0.658 | 1.000 | 0.794 | 131 | 68 | 0 | 131 |
| PASSWORD | 0.539 | 0.652 | 0.590 | 90 | 77 | 48 | 138 |
| PERSON | 0.717 | 0.859 | 0.782 | 269 | 106 | 44 | 313 |
| ADDRESS | 0.988 | 0.994 | 0.991 | 160 | 2 | 1 | 161 |

Micro P 0.8071 / R 0.8865 / F1 0.8450; macro F1 0.8322

## Model + rules (delivered system)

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

Micro P 0.9216 / R 0.9559 / F1 0.9384; macro F1 0.9602

## Confusion summary

| gold | predicted | count |
|---|---|---|
| PERSON | PERSON | 313 |
| EMAIL | EMAIL | 204 |
| ADDRESS | ADDRESS | 161 |
| PHONE | PHONE | 161 |
| IP | IP | 154 |
| API_KEY | API_KEY | 131 |
| PASSWORD | PASSWORD | 126 |
| CREDIT_CARD | CREDIT_CARD | 107 |
| NATIONAL_ID | NATIONAL_ID | 105 |
| IBAN | IBAN | 103 |
| SPURIOUS | PERSON | 62 |
| PASSWORD | MISSED | 12 |
| CREDIT_CARD | PHONE | 9 |
| SPURIOUS | PASSWORD | 9 |
