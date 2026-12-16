# `string_processor.py`

```python
from collections import Counter
from typing import Optional


class StringProcessor:
    """A collection of string processing utilities."""

    def reverse_words(self, s: str) -> str:
        """Reverse word order; collapse whitespace to single spaces."""
        return " ".join(s.split()[::-1])

    def count_vowels(self, s: str) -> int:
        """Count vowels (a, e, i, o, u) case-insensitively."""
        return sum(1 for ch in s.lower() if ch in "aeiou")

    def is_palindrome(self, s: str) -> bool:
        """Check palindrome ignoring case, spaces, and punctuation."""
        cleaned = "".join(ch.lower() for ch in s if ch.isalnum())
        return cleaned == cleaned[::-1]

    def caesar_cipher(self, s: str, shift: int) -> str:
        """Shift a-z/A-Z letters by `shift`; other chars unchanged."""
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
        """Return most frequent word (case-insensitive); ties → first appearing."""
        words = s.split()
        if not words:
            return None
        lower = [w.lower() for w in words]
        counts = Counter(lower)
        max_count = max(counts.values())
        for lw in lower:
            if counts[lw] == max_count:
                return lw
        return None
```

# `test_string_processor.py`

```python
import pytest
from string_processor import StringProcessor


@pytest.fixture
def sp():
    return StringProcessor()


def test_reverse_words(sp):
    assert sp.reverse_words("  hello   world  ") == "world hello"
    assert sp.reverse_words("one two three") == "three two one"
    assert sp.reverse_words("") == ""


def test_count_vowels(sp):
    assert sp.count_vowels("Hello World") == 3
    assert sp.count_vowels("AEIOU") == 5
    assert sp.count_vowels("xyz") == 0


def test_is_palindrome(sp):
    assert sp.is_palindrome("A man, a plan, a canal: Panama") is True
    assert sp.is_palindrome("hello") is False
    assert sp.is_palindrome("") is True


def test_caesar_cipher(sp):
    assert sp.caesar_cipher("abc", 1) == "bcd"
    assert sp.caesar_cipher("xyz", 3) == "abc"
    assert sp.caesar_cipher("Hello, World!", 1) == "Ifmmp, Xpsme!"
    assert sp.caesar_cipher("abc", -1) == "zab"


def test_most_common_word(sp):
    assert sp.most_common_word("the cat the dog the") == "the"
    assert sp.most_common_word("apple banana apple banana") == "apple"  # tie → first
    assert sp.most_common_word("") is None
    assert sp.most_common_word("   ") is None
```

## Notes on design choices

- **`reverse_words`** uses `str.split()` (no argument), which handles any whitespace (spaces, tabs, newlines) and strips leading/trailing whitespace automatically.
- **`is_palindrome`** uses `str.isalnum()` to keep letters and digits while dropping spaces and punctuation — this is the standard interpretation of "ignore punctuation."
- **`caesar_cipher`** normalizes `shift` with `% 26` so negative shifts wrap correctly (e.g., `-1` maps `a → z`).
- **`most_common_word`** iterates over the original word order and returns the first word whose count equals the maximum, which naturally implements the "tie → first appearing" rule. It returns the lowercase form for consistency with the case-insensitive comparison.