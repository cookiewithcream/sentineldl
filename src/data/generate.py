"""SentinelDL corpus generator: templates + format variation + valid checksums.

Why a generator instead of a downloaded dataset?
  * no licensing question and no personal data;
  * we know the exact character offsets of every entity, so labels are perfect;
  * the split is reproducible from a seed, and the test split is never trained
    on, which is what makes the reported numbers meaningful;
  * we can control the difficulty knobs (benign look-alikes, mixed sentences).

Each document is a few fragments glued together. A fragment is either a benign
sentence or a template with entity placeholders filled in. About one document
in ten is pure benign text, so the model also learns to output "nothing here".
"""

import argparse
import json
import random
import re

from ..config import ENTITY_TYPES, TRAIN_PATH, VAL_PATH, TEST_PATH
from ..validators import (iban_check_digits, luhn_check_digit,
                          valid_egyptian_national_id, valid_ipv4, iban_valid,
                          luhn_checksum)
from . import lexicon

PLACEHOLDER_RE = re.compile(r"\{([A-Z_0-9]+)\}")

ALNUM = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
HEX = "0123456789abcdef"
SYMBOLS = "!@#$%&*?-_"

BANK_PREFIXES = {"visa": ["4"], "mastercard": ["51", "52", "53", "54", "55"],
                 "amex": ["34", "37"]}


class Generator:
    """Builds labelled documents.

    ``heldout=True`` switches to name and template pools that training never
    sees; that is how the test split measures generalisation rather than
    memorisation.
    """

    def __init__(self, seed=42, heldout=False):
        self.rng = random.Random(seed)
        self.heldout = heldout
        self.first_names = (lexicon.HELDOUT_FIRST_NAMES if heldout
                            else lexicon.FIRST_NAMES)
        self.last_names = (lexicon.HELDOUT_LAST_NAMES if heldout
                           else lexicon.LAST_NAMES)
        self.benign_pool = lexicon.BENIGN_SENTENCES + lexicon.DISTRACTOR_SENTENCES

    # ------------------------------------------------------------------
    # small helpers
    # ------------------------------------------------------------------
    def digits(self, n):
        return "".join(self.rng.choice("0123456789") for _ in range(n))

    def pick(self, seq):
        return self.rng.choice(seq)

    # ------------------------------------------------------------------
    # entity value generators - each returns a plain string
    # ------------------------------------------------------------------
    def person(self):
        first = self.pick(self.first_names)
        last = self.pick(self.last_names)
        style = self.rng.random()
        if style < 0.12:
            return f"{first} {last[0]}. {self.pick(self.last_names)}"
        if style < 0.20:
            return f"{first} {self.pick(self.first_names)} {last}"
        return f"{first} {last}"

    def email(self):
        first = self.pick(self.first_names).lower()
        last = self.pick(self.last_names).lower().replace("-", "")
        style = self.rng.random()
        if style < 0.4:
            local = f"{first}.{last}"
        elif style < 0.7:
            local = f"{first}{self.digits(self.rng.randint(1, 3))}"
        elif style < 0.85:
            local = f"{first[0]}{last}"
        else:
            local = f"{first}_{last}"
        return f"{local}@{self.pick(lexicon.EMAIL_DOMAINS)}"

    def phone(self):
        style = self.rng.random()
        if style < 0.55:                                  # mobile
            prefix = self.pick(["010", "011", "012", "015"])
            local = prefix + self.digits(8)
        else:                                             # landline
            local = self.pick(["02", "03"]) + self.digits(8)
        form = self.rng.randint(0, 4)
        if form == 0:
            return local
        if form == 1:
            return f"{local[:3]} {local[3:7]} {local[7:]}"
        if form == 2:
            return f"+20{local[1:]}" if local.startswith("0") else f"+20{local}"
        if form == 3:
            return f"+20 {local[1:4]} {local[4:8]} {local[8:]}" if local.startswith("0") else local
        return f"0020{local[1:]}" if local.startswith("0") else f"0020{local}"

    def credit_card(self):
        brand = self.pick(list(BANK_PREFIXES))
        prefix = self.pick(BANK_PREFIXES[brand])
        length = 15 if brand == "amex" else 16
        body = prefix + self.digits(length - len(prefix) - 1)
        number = body + luhn_check_digit(body)
        style = self.rng.random()
        if style < 0.45:
            return number
        if style < 0.8:
            return " ".join(number[i:i + 4] for i in range(0, len(number), 4))
        return "-".join(number[i:i + 4] for i in range(0, len(number), 4))

    def iban(self):
        bban = self.digits(4) + self.digits(4) + self.digits(17)
        value = "EG" + iban_check_digits("EG", bban) + bban
        if self.rng.random() < 0.3:
            return " ".join(value[i:i + 4] for i in range(0, len(value), 4))
        return value

    def national_id(self):
        century = self.pick(["2", "3"])
        year = self.digits(2)
        month = f"{self.rng.randint(1, 12):02d}"
        day = f"{self.rng.randint(1, 28):02d}"
        governorate = self.pick(["01", "02", "03", "04", "11", "12", "21", "22", "23"])
        serial = self.digits(4)
        check = self.digits(1)
        return f"{century}{year}{month}{day}{governorate}{serial}{check}"

    def ip(self):
        style = self.rng.random()
        if style < 0.3:
            octets = ["10", str(self.rng.randint(0, 255)), str(self.rng.randint(0, 255)),
                      str(self.rng.randint(1, 254))]
        elif style < 0.55:
            octets = ["192", "168", str(self.rng.randint(0, 255)), str(self.rng.randint(1, 254))]
        elif style < 0.75:
            octets = ["172", str(self.rng.randint(16, 31)), str(self.rng.randint(0, 255)),
                      str(self.rng.randint(1, 254))]
        else:
            octets = [str(self.rng.randint(11, 223)), str(self.rng.randint(0, 255)),
                      str(self.rng.randint(0, 255)), str(self.rng.randint(1, 254))]
        value = ".".join(octets)
        if self.rng.random() < 0.15:
            value += f":{self.rng.randint(1024, 65535)}"
        return value

    def api_key(self):
        style = self.rng.randint(0, 4)
        if style == 0:
            return "sk_live_" + "".join(self.pick(ALNUM) for _ in range(24))
        if style == 1:
            return "AKIA" + "".join(self.pick(UPPER) for _ in range(16))
        if style == 2:
            return "ghp_" + "".join(self.pick(ALNUM) for _ in range(36))
        if style == 3:
            return "AIza" + "".join(self.pick(ALNUM) for _ in range(35))
        return "".join(self.pick(HEX) for _ in range(32))

    def password(self):
        length = self.rng.randint(8, 16)
        chars = [self.pick("abcdefghijkmnpqrstuvwxyz"),
                 self.pick("ABCDEFGHJKLMNPQRSTUVWXYZ"),
                 self.pick("23456789"),
                 self.pick(SYMBOLS)]
        while len(chars) < length:
            chars.append(self.pick(ALNUM + SYMBOLS))
        self.rng.shuffle(chars)
        return "".join(chars)

    def address(self):
        number = self.rng.randint(1, 240)
        street = self.pick(lexicon.STREETS)
        city = self.pick(lexicon.CITIES)
        style = self.rng.randint(0, 4)
        if style == 0:
            return f"{number} {street} St., Apt {self.rng.randint(1, 40)}{self.pick('ABC')}, {city}"
        if style == 1:
            return f"{number} {street} Street, {self.pick(lexicon.DISTRICTS)}, {city}"
        if style == 2:
            return f"Building {number}, {street} Road, {city}"
        if style == 3:
            return f"Flat {self.rng.randint(1, 30)}, {number} {street} Ave., {city}"
        return f"{number} {street}, {city}"

    # placeholder name -> entity type used in the labels
    PLACEHOLDER_TYPES = {"CC": "CREDIT_CARD", "APIKEY": "API_KEY", "NID": "NATIONAL_ID"}

    VALUE_GENERATORS = {
        "PERSON": "person",
        "EMAIL": "email",
        "PHONE": "phone",
        "CC": "credit_card",
        "IBAN": "iban",
        "NID": "national_id",
        "IP": "ip",
        "APIKEY": "api_key",
        "PASSWORD": "password",
        "ADDRESS": "address",
    }

    def value_for(self, placeholder):
        base = placeholder.rstrip("0123456789")
        method = self.VALUE_GENERATORS[base]
        return getattr(self, method)()

    # ------------------------------------------------------------------
    # fragments and documents
    # ------------------------------------------------------------------
    def fill_template(self, template):
        pieces, spans = [], []
        cursor, pos = 0, 0
        for match in PLACEHOLDER_RE.finditer(template):
            literal = template[pos:match.start()]
            pieces.append(literal)
            cursor += len(literal)
            placeholder = match.group(1)
            value = self.value_for(placeholder)
            pieces.append(value)
            base = placeholder.rstrip("0123456789")
            etype = self.PLACEHOLDER_TYPES.get(base, base)
            spans.append((cursor, cursor + len(value), etype))
            cursor += len(value)
            pos = match.end()
        pieces.append(template[pos:])
        return "".join(pieces), spans

    def _noise(self, text):
        """Small perturbations on a fragment that carries no label."""
        roll = self.rng.random()
        if roll < 0.6 or not text:
            return text
        if roll < 0.75:
            return text[0].lower() + text[1:]
        if roll < 0.9:
            return text.replace(", ", ",  ", 1)
        return "  " + text

    def fragment(self):
        if self.rng.random() < 0.42:
            return self._noise(self.pick(self.benign_pool)), []
        if self.heldout and self.rng.random() < 0.7:
            return self.fill_template(self.pick(lexicon.HELDOUT_TEMPLATES))
        return self.fill_template(self.pick(lexicon.TEMPLATES))

    def document(self, max_len):
        target = self.rng.randint(2, 4)
        text, spans = "", []
        if self.rng.random() < 0.08:                      # a few pure-benign docs
            target = self.rng.randint(1, 2)
        for _ in range(target):
            frag, frag_spans = self.fragment()
            joiner = self.pick([" ", "\n", "\n\n"])
            extra = len(frag) + (len(joiner) if text else 0)
            if len(text) + extra > max_len:
                break
            if text:
                text += joiner
            offset = len(text)
            text += frag
            spans.extend((s + offset, e + offset, t) for s, e, t in frag_spans)
        if not text:
            text = self.pick(self.benign_pool)
        return text, spans


def build_split(generator, n_docs, max_len, seen):
    records = []
    attempts = 0
    while len(records) < n_docs and attempts < n_docs * 20:
        attempts += 1
        text, spans = generator.document(max_len)
        if text in seen:                                  # no duplicate documents
            continue
        seen.add(text)
        records.append({"text": text, "spans": [list(s) for s in spans]})
    return records


def main():
    parser = argparse.ArgumentParser(description="Generate the SentinelDL corpus.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, default=4000)
    parser.add_argument("--n-val", type=int, default=800)
    parser.add_argument("--n-test", type=int, default=800)
    parser.add_argument("--max-len", type=int, default=224)
    args = parser.parse_args()

    seen = set()
    splits = {}
    # train uses the training pools; val and test both use held-out templates
    # and names (different seeds, different documents). Val picks the epoch,
    # test is the number we report, so neither one is trained on.
    for name, count, seed_offset, heldout in (("train", args.n_train, 0, False),
                                              ("val", args.n_val, 1, True),
                                              ("test", args.n_test, 2, True)):
        gen = Generator(seed=args.seed + seed_offset, heldout=heldout)
        splits[name] = build_split(gen, count, args.max_len, seen)

    paths = {"train": TRAIN_PATH, "val": VAL_PATH, "test": TEST_PATH}
    for name, records in splits.items():
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        with open(paths[name], "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # summary so the user can see the class balance at a glance
    for name, records in splits.items():
        counts = {t: 0 for t in ENTITY_TYPES}
        total_chars = 0
        for rec in records:
            total_chars += len(rec["text"])
            for _, _, etype in rec["spans"]:
                counts[etype] += 1
        print(f"{name:5s} docs={len(records):5d} chars={total_chars:8d} "
              f"entities={sum(counts.values()):6d}")
        print("      " + "  ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"wrote {TRAIN_PATH.name}, {VAL_PATH.name}, {TEST_PATH.name}")


if __name__ == "__main__":
    main()
