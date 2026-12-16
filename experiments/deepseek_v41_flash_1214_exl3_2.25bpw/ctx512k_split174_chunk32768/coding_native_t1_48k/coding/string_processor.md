```python
# string_processor.py
import re
from collections import Counter
from typing import Optional


class StringProcessor:
    def reverse_words(self, s: str) -> str:
        """Reverse the order of whitespace-separated words in s.

        Multiple spaces collapse to a single space; leading and trailing
        whitespace is removed.
        """
        return " ".join(reversed(s.split()))

    def count_vowels(self, s: str) -> int:
        """Count occurrences of a, e, i, o, u (case-insensitive) in s."""
        vowels = set("aeiou")
        return sum(1 for ch in s.lower() if ch in vowels)

    def is_palindrome(self, s: str) -> bool:
        """Return True if s reads the same forward and backward.

        Case, spaces, and punctuation are ignored.
        """
        cleaned = re.sub(r"[^A-Za-z0-9]", "", s).lower()
        return cleaned == cleaned[::-1]

    def caesar_cipher(self, s: str, shift: int) -> str:
        """Apply a Caesar cipher to s with the given shift.

        Only a–z and A–Z are shifted; other characters are left untouched.
        Negative shifts are supported and wrap modulo 26.
        """
        shift %= 26
        out = []
        for ch in s:
            if "a" <= ch <= "z":
                out.append(chr((ord(ch) - ord("a") + shift) % 26 + ord("a")))
            elif "A" <= ch <= "Z":
                out.append(chr((ord(ch) - ord("A") + shift) % 26 + ord("A")))
            else:
                out.append(ch)
        return "".join(out)

    def most_common_word(self, s: str) -> Optional[str]:
        """Return the most frequent word in s (case-insensitive).

        On ties, the word appearing first in the input wins. Returns the
        original-case spelling of the first occurrence. Returns None for
        empty input.
        """
        words = s.split()
        if not words:
            return None

        counts = Counter(w.lower() for w in words)
        max_count = max(counts.values())

        seen = set()
        for w in words:
            key = w.lower()
            if key in seen:
                continue
            seen.add(key)
            if counts[key] == max_count:
                return w
        return None
```

```python
# test_string_processor.py
import pytest

from string_processor import StringProcessor


@pytest.fixture
def sp() -> StringProcessor:
    return StringProcessor()


def test_reverse_words(sp):
    assert sp.reverse_words("  hello   world  ") == "world hello"
    assert sp.reverse_words("one two three") == "three two one"
    assert sp.reverse_words("") == ""
    assert sp.reverse_words("   ") == ""


def test_count_vowels(sp):
    assert sp.count_vowels("Hello World") == 3
    assert sp.count_vowels("AEIOUaeiou") == 10
    assert sp.count_vowels("xyz") == 0
    assert sp.count_vowels("") == 0


def test_is_palindrome(sp):
    assert sp.is_palindrome("A man, a plan, a canal: Panama") is True
    assert sp.is_palindrome("No lemon, no melon") is True
    assert sp.is_palindrome("Hello") is False
    assert sp.is_palindrome("") is True


def test_caesar_cipher(sp):
    assert sp.caesar_cipher("Hello, World!", 3) == "Khoor, Zruog!"
    assert sp.caesar_cipher("Khoor, Zruog!", -3) == "Hello, World!"
    assert sp.caesar_cipher("abcXYZ", 0) == "abcXYZ"
    assert sp.caesar_cipher("123!@#", 5) == "123!@#"
    # Shift wraps modulo 26
    assert sp.caesar_cipher("a", 26) == "a"
    assert sp.caesar_cipher("a", -27) == "z"


def test_most_common_word(sp):
    assert sp.most_common_word("") is None
    assert sp.most_common_word("the cat the dog cat the") == "the"
    # Tie -> first word in original order wins
    assert sp.most_common_word("apple banana cherry") == "apple"
    # Case-insensitive counting; original case of first occurrence returned
    assert sp.most_common_word("Apple apple banana Apple") == "Apple"
```

### Notes on tricky cases
- **`reverse_words`** — uses `str.split()` (no argument) which splits on *any* whitespace run, so leading/trailing whitespace and multi-space runs are handled automatically. Joining with `" "` produces the collapsed output.
- **`is_palindrome`** — the regex strips anything not alphanumeric, so punctuation, spaces, and even hyphens/underscores are removed before comparison. Empty/whitespace-only inputs return `True` (vacuously palindromic) — flip to `False` if you prefer strict behavior.
- **`caesar_cipher`** — Python's `%` with a negative operand returns a non-negative result, so `shift %= 26` handles negative shifts cleanly. Only ASCII letters are transformed; digits, punctuation, and Unicode characters pass through.
- **`most_common_word`** — counting is done on lowercased tokens so `"Apple"` and `"apple"` are aggregated, but the returned value preserves the original case of the *first* occurrence (which also determines tie-breaking).