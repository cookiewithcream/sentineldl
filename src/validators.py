"""Format validators shared by the data generator and the pattern layer.

The generator uses them to produce *structurally valid* values (a card number
that passes Luhn, an IBAN that passes mod-97). The pattern layer uses the same
functions to reject model predictions that cannot be real.

Sharing one implementation is deliberate: a test set built with one checksum
rule and a validator using another would produce meaningless scores.
"""


def digits_only(value):
    return "".join(ch for ch in value if ch.isdigit())


def luhn_checksum(number):
    """True if the digit string passes the Luhn (mod-10) check."""
    digits = digits_only(number)
    if not digits:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_check_digit(body):
    """The check digit that completes ``body``."""
    digits = digits_only(body)
    total = 0
    # the check digit will sit at position 0 of the reversed number, so the
    # body is treated as starting at an odd index
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def _iban_to_number(value):
    value = value.replace(" ", "").upper()
    rearranged = value[4:] + value[:4]
    digits = []
    for ch in rearranged:
        if ch.isdigit():
            digits.append(ch)
        elif "A" <= ch <= "Z":
            digits.append(str(ord(ch) - 55))     # A=10 ... Z=35
        else:
            return None
    return "".join(digits)


def iban_valid(value):
    """ISO 13616 check: move the first four characters to the end, mod 97 == 1."""
    number = _iban_to_number(value)
    if number is None or len(number) < 10:
        return False
    return int(number) % 97 == 1


def iban_check_digits(country, bban):
    """Compute the two check digits for a country code and a BBAN."""
    number = _iban_to_number(country + "00" + bban)
    remainder = int(number) % 97
    return f"{98 - remainder:02d}"


def valid_ipv4(value):
    parts = value.split(".")
    if len(parts) != 4:
        return False
    for part in parts:
        if not part.isdigit() or (len(part) > 1 and part[0] == "0"):
            return False
        if not 0 <= int(part) <= 255:
            return False
    return True


def valid_egyptian_national_id(value):
    digits = digits_only(value)
    if len(digits) != 14 or not value.strip().isdigit():
        return False
    century = digits[0]
    if century not in ("2", "3"):
        return False
    month, day = int(digits[3:5]), int(digits[5:7])
    return 1 <= month <= 12 and 1 <= day <= 31
