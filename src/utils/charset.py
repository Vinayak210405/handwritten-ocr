# src/utils/charset.py
# Step 1 — Map Your Alphabet
# Index 0 is reserved for the CTC blank token.
# All printable characters start at index 1.

BLANK_TOKEN = 0

# Covers lowercase, uppercase, digits, and common punctuation
ALPHABET = (
    " !\"#$%&'()*+,-./"
    "0123456789"
    ":;<=>?@"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "[\\]^_`"
    "abcdefghijklmnopqrstuvwxyz"
)

# char -> index  (blank = 0, chars start at 1)
CHAR2IDX = {ch: idx + 1 for idx, ch in enumerate(ALPHABET)}

# index -> char  (index 0 = blank, not in this dict)
IDX2CHAR = {idx + 1: ch for idx, ch in enumerate(ALPHABET)}

NUM_CLASSES = len(ALPHABET) + 1  # +1 for blank


def encode(text: str) -> list[int]:
    """Convert a string to a list of integer indices."""
    result = []
    for ch in text:
        if ch in CHAR2IDX:
            result.append(CHAR2IDX[ch])
        # silently skip characters not in the alphabet
    return result


def decode(indices: list[int]) -> str:
    """
    Convert a raw CTC output (integer list) to a clean string.
    Step 6 — collapse repeated chars, strip blank tokens.
    """
    cleaned = []
    prev = None
    for idx in indices:
        if idx == prev:          # collapse repeated
            continue
        prev = idx
        if idx == BLANK_TOKEN:   # strip blank
            continue
        if idx in IDX2CHAR:
            cleaned.append(IDX2CHAR[idx])
    return "".join(cleaned)


if __name__ == "__main__":
    sample = "Hello, World! 123"
    encoded = encode(sample)
    decoded = decode(encoded)
    print(f"Original : {sample}")
    print(f"Encoded  : {encoded}")
    print(f"Decoded  : {decoded}")
    print(f"Match    : {sample == decoded}")
    print(f"Vocab size (incl. blank): {NUM_CLASSES}")
