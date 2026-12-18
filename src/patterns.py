"""High-precision pattern layer, and the rules that combine it with the model.

Two jobs:

1. ``find_pattern_spans`` finds values that are *provably* well-formed -
   an e-mail address, an IPv4 address, an IBAN that passes mod-97, a card
   number that passes Luhn, a known API-key shape. These rules are cheap and
   almost never wrong, but they only cover types with a rigid syntax.

2. ``validate_span`` rejects a model prediction that cannot be real
   (a "card number" with 9 digits, an "IBAN" that fails mod-97).

The neural network is still the part that reads context: it is what finds
names, addresses, passwords and anything the patterns do not cover, and it is
what decides where a value starts and ends. ``merge_spans`` puts the two
together: the pattern span wins inside its own type because it is exact, the
model keeps everything else.
"""

import re

from .validators import (digits_only, iban_valid, luhn_checksum, valid_ipv4,
                         valid_egyptian_national_id)

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,4})?\b")
CARD_RE = re.compile(r"\b(?:\d[ \-]?){14,15}\d\b")
API_KEY_RES = [
    re.compile(r"\bsk_live_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b"),
    re.compile(r"\b[a-f0-9]{32}\b"),
]

# Card numbers are only 15 or 16 digits in practice, and they always start with
# an issuer prefix. Requiring both is what stops a 14-digit national ID or a
# 16-digit run inside an IBAN from being reported as a card.
CARD_IIN_PREFIXES = ("4", "51", "52", "53", "54", "55", "34", "37", "6011", "65", "62")

# When a rule span and a model span of another type overlap, this table decides
# who keeps the space: the pattern wins only if every overlapping model type is
# listed for it. Anything else (a name, an address, a password) keeps its span.
PATTERN_OVERRIDES = {
    "CREDIT_CARD": {"PHONE", "NATIONAL_ID", "IP"},
    "IBAN": {"PHONE", "CREDIT_CARD", "NATIONAL_ID", "IP"},
    "EMAIL": {"PHONE", "CREDIT_CARD", "NATIONAL_ID", "IP", "API_KEY", "PASSWORD"},
    "IP": {"PHONE", "CREDIT_CARD", "NATIONAL_ID", "API_KEY"},
    "API_KEY": {"PHONE", "CREDIT_CARD", "NATIONAL_ID"},
}

# Entity types whose syntax is rigid enough for a rule to be trusted.
STRUCTURED = {"EMAIL", "PHONE", "CREDIT_CARD", "IBAN", "NATIONAL_ID", "IP", "API_KEY"}


def find_pattern_spans(text):
    """Every span the rule layer is confident about."""
    found = []

    for match in EMAIL_RE.finditer(text):
        found.append({"start": match.start(), "end": match.end(),
                      "type": "EMAIL", "confidence": 0.99, "rule": "email_regex"})

    for match in IPV4_RE.finditer(text):
        address = match.group(0).split(":")[0]
        if valid_ipv4(address):
            found.append({"start": match.start(), "end": match.end(),
                          "type": "IP", "confidence": 0.97, "rule": "ipv4_octets"})

    for match in IBAN_RE.finditer(text):
        if iban_valid(match.group(0)):
            found.append({"start": match.start(), "end": match.end(),
                          "type": "IBAN", "confidence": 0.99, "rule": "iban_mod97"})

    for match in CARD_RE.finditer(text):
        digits = digits_only(match.group(0))
        if card_valid(digits):
            found.append({"start": match.start(), "end": match.end(),
                          "type": "CREDIT_CARD", "confidence": 0.97, "rule": "card_luhn"})

    for regex in API_KEY_RES:
        for match in regex.finditer(text):
            found.append({"start": match.start(), "end": match.end(),
                          "type": "API_KEY", "confidence": 0.92, "rule": "api_key_shape"})

    return found


def card_valid(digits):
    """15 or 16 digits, a known issuer prefix, and a passing Luhn checksum."""
    if len(digits) not in (15, 16):
        return False
    if not digits.startswith(CARD_IIN_PREFIXES):
        return False
    return luhn_checksum(digits)


def validate_span(text, span):
    """False when a predicted span cannot be a real value of its type."""
    value = text[span["start"]:span["end"]]
    etype = span["type"]
    digits = digits_only(value)

    if etype == "CREDIT_CARD":
        return card_valid(digits)
    if etype == "IBAN":
        return iban_valid(value)
    if etype == "NATIONAL_ID":
        return valid_egyptian_national_id(value)
    if etype == "PHONE":
        return 8 <= len(digits) <= 15
    if etype == "IP":
        return valid_ipv4(value.split(":")[0])
    if etype == "EMAIL":
        return "@" in value and "." in value.split("@")[-1]
    if etype == "API_KEY":
        return (len(value) >= 20 and " " not in value
                and not value.isdigit())
    if etype == "PASSWORD":
        return 3 <= len(value) <= 64 and " " not in value.strip()
    if etype == "PERSON":
        return len(value) <= 60 and any(ch.isalpha() for ch in value) and not any(ch.isdigit() for ch in value)
    if etype == "ADDRESS":
        return len(value.strip()) >= 6
    return True


TRIM_CHARS = " \t\n,.;:()[]<>\"'"


def trim_span(text, span):
    """Strip stray punctuation the model may have included at the boundaries.

    The network tags characters, so it sometimes swallows a trailing comma or a
    bracket. Structured values never start or end with punctuation, so trimming
    them is safe; a password may legitimately contain those characters, so only
    whitespace is trimmed there.
    """
    start, end = span["start"], span["end"]
    if span["type"] == "PASSWORD":
        allowed = " \t\n"
        for index in range(start, end):
            if text[index] in " \t\n":
                end = index
                break
    elif span["type"] in STRUCTURED:
        allowed = TRIM_CHARS
    else:
        return dict(span)
    while start < end and text[start] in allowed:
        start += 1
    while end > start and text[end - 1] in allowed:
        end -= 1
    trimmed = dict(span)
    trimmed["start"], trimmed["end"] = start, end
    return trimmed


def _overlap(a, b):
    return min(a["end"], b["end"]) - max(a["start"], b["start"])


def merge_spans(text, neural_spans, pattern_spans):
    """Combine the two layers into one non-overlapping span list."""
    accepted = []
    for span in neural_spans:
        span = trim_span(text, span)
        if span["end"] > span["start"] and validate_span(text, span):
            accepted.append(dict(span, source="model"))

    for pattern in pattern_spans:
        overlapping = [s for s in accepted if _overlap(s, pattern) > 0]
        if not overlapping:
            accepted.append(dict(pattern, source="pattern"))
            continue

        same_type = [s for s in overlapping if s["type"] == pattern["type"]]
        if same_type:
            # the rule span is exact, so it replaces the model's boundaries
            keep = same_type[0]
            for other in overlapping:
                if other is not keep:
                    accepted.remove(other)
            keep["start"] = pattern["start"]
            keep["end"] = pattern["end"]
            keep["confidence"] = max(keep["confidence"], pattern["confidence"])
            keep["source"] = "pattern+model"
            continue

        # different type: a validated pattern beats a model guess, but a name or
        # an address that happens to contain the value is left alone
        if all(s["type"] in ("PERSON", "ADDRESS") for s in overlapping):
            continue
        if any(s["type"] in STRUCTURED and s["start"] <= pattern["start"]
               and s["end"] >= pattern["end"] for s in overlapping):
            continue
        for other in overlapping:
            accepted.remove(other)
        accepted.append(dict(pattern, source="pattern"))

    accepted.sort(key=lambda s: (s["start"], s["end"]))
    return accepted
