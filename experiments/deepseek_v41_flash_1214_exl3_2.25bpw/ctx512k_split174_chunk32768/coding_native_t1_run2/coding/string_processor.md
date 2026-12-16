## `string_processor.py`

```python
from typing import Optional


class StringProcessor:
    """A collection of string-processing utility methods."""

    def reverse_words(self, s: str) -> str:
        """Reverse the order of words in *s*, collapsing runs of whitespace.

        Leading/trailing whitespace is stripped and any internal run of
        spaces becomes a single space. Characters within a word are not
        reversed.
        """
        return " ".join(s.split()[::-1])

    def count_vowels(self, s: str) -> int:
        """Count the vowels (a, e, i, o, u) in *s*, case-insensitively."""
        vowels = set("aeiouAEIOU")
        return sum(1 for ch in s if ch in vowels)

    def is_palindrome(self, s: str) -> bool:
        """Return True if *s* is a palindrome ignoring case, spaces, and punctuation."""
        cleaned = "".join(ch.lower() for ch in s if ch.isalnum())
        return cleaned == cleaned[::-1]

    def caesar_cipher(self, s: str, shift: int) -> str:
        """Apply a Caesar cipher of *shift* positions to *s*.

        Only ASCII letters a–z and A–Z are shifted; all other characters
        pass through unchanged. Negative shifts are supported.
        """
        shift %= 26  # normalize both positive and negative values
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
        """Return the most frequently occurring word in *s* (case-insensitive).

        Words are split on whitespace and compared case-insensitively.
        On a tie the word that appears first wins. Returns None for empty
        input (or input with no words).
        """
        words = s.lower().split()
        if not words:
            return None

        counts: dict[str, int] = {}
        for w in words:
            counts[w] = counts.get(w, 0) + 1

        max_count = max(counts.values())
        for w in words:                # iterate in original order for tie-breaking
            if counts[w] == max_count:
                return w
        return None  # unreachable
```

## `test_string_processor.py`

```python
import pytest

from string_processor import StringProcessor


@pytest.fixture
def sp():
    return StringProcessor()


def test_reverse_words(sp):
    # Basic reversal + whitespace collapsing + trimming
    assert sp.reverse_words("  hello   world  foo  ") == "foo world hello"
    assert sp.reverse_words("one") == "one"
    assert sp.reverse_words("   ") == ""
    assert sp.reverse_words("") == ""


def test_count_vowels(sp):
    assert sp.count_vowels("Hello World") == 3          # e, o, o
    assert sp.count_vowels("AEIOUaeiou") == 10
    assert sp.count_vowels("bcdfg") == 0
    assert sp.count_vowels("") == 0


def test_is_palindrome(sp):
    assert sp.is_palindrome("A man, a plan, a canal: Panama!") is True
    assert sp.is_palindrome("Was it a car or a cat I saw?") is True
    assert sp.is_palindrome("hello") is False
    assert sp.is_palindrome("") is True                 # empty is vacuously a palindrome


def test_caesar_cipher(sp):
    # Positive shift: letters wrap, non-letters unchanged
    assert sp.caesar_cipher("abc XYZ", 3) == "def ABC"
    assert sp.caesar_cipher("z", 1) == "a"
    assert sp.caesar_cipher("Hello, World! 123", 5) == "Mjqqt, Btwqi! 123"
    # Negative shift
    assert sp.caesar_cipher("abc XYZ", -3) == "xyz UVW"
    # Shift > 26 wraps around cleanly
    assert sp.caesar_cipher("abc", 29) == "def"


def test_most_common_word(sp):
    assert sp.most_common_word("the cat the dog the bird") == "the"
    assert sp.most_common_word("Cat CAT dog cat") == "cat"
    # Tie: both appear once, first occurrence wins
    assert sp.most_common_word("Cat dog") == "cat"
    assert sp.most_common_word("") is None
    assert sp.most_common_word("   ") is None
```

### Notes

- **`reverse_words`**: `split()` without arguments already handles trimming, multiple spaces, and newlines/tabs, so the simple `[::-1]` join is correct.
- **`is_palindrome`**: `str.isalnum()` filters out spaces and punctuation while keeping letters and digits; case is folded via `.lower()`.
- **`caesar_cipher`**: `shift %= 26` normalizes both large positive shifts and negative shifts in one step (Python's `%` always returns a non-negative result for positive modulus).
- **`most_common_word`**: a plain `dict` counting loop is used instead of `Counter.most_common` so we can explicitly walk the original token order for tie-breaking. The second pass guarantees that among equal-count words, the one that appeared earliest is returned.