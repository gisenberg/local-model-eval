# StringProcessor and Tests

## `string_processor.py`

```python
import re
from typing import Optional


class StringProcessor:
    """A collection of common string utility methods."""

    def reverse_words(self, s: str) -> str:
        """Reverse word order, collapse multiple spaces, and trim ends.

        Characters within each word are not reversed.
        """
        return " ".join(reversed(s.split()))

    def count_vowels(self, s: str) -> int:
        """Count vowels (a, e, i, o, u) in `s`, case-insensitively."""
        return sum(1 for ch in s.lower() if ch in "aeiou")

    def is_palindrome(self, s: str) -> bool:
        """Return True if `s` is a palindrome ignoring case, spaces, and punctuation."""
        cleaned = "".join(ch for ch in s.lower() if ch.isalnum())
        return cleaned == cleaned[::-1]

    def caesar_cipher(self, s: str, shift: int) -> str:
        """Apply a Caesar cipher to ASCII letters; other characters stay unchanged.

        Supports negative shifts (a negative shift rotates backwards).
        """
        shift %= 26  # normalize so negative values work correctly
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
        """Return the most frequent word (case-insensitive) in `s`.

        Words are whitespace-separated tokens. Ties are broken by the word
        that appears first in the string. Returns None for empty input.
        """
        words = s.split()
        if not words:
            return None

        counts: dict[str, int] = {}
        first_index: dict[str, int] = {}
        for i, w in enumerate(words):
            key = w.lower()
            counts[key] = counts.get(key, 0) + 1
            first_index.setdefault(key, i)

        # Sort key: (count, -first_index) so larger count wins, and for
        # equal counts the smaller first_index (earlier appearance) wins.
        return max(counts.items(), key=lambda kv: (kv[1], -first_index[kv[0]]))[0]
```

## `test_string_processor.py`

```python
import pytest

from string_processor import StringProcessor


@pytest.fixture
def sp() -> StringProcessor:
    return StringProcessor()


def test_reverse_words(sp: StringProcessor) -> None:
    assert sp.reverse_words("  hello   world  ") == "world hello"
    assert sp.reverse_words("one two three") == "three two one"
    assert sp.reverse_words("single") == "single"
    assert sp.reverse_words("") == ""
    assert sp.reverse_words("   ") == ""


def test_count_vowels(sp: StringProcessor) -> None:
    assert sp.count_vowels("Hello World") == 3          # e, o, o
    assert sp.count_vowels("AEIOU aeiou") == 10
    assert sp.count_vowels("xyz") == 0
    assert sp.count_vowels("") == 0


def test_is_palindrome(sp: StringProcessor) -> None:
    assert sp.is_palindrome("A man, a plan, a canal: Panama!") is True
    assert sp.is_palindrome("No lemon, no melon") is True
    assert sp.is_palindrome("hello") is False
    assert sp.is_palindrome("") is True                 # empty is trivially a palindrome
    assert sp.is_palindrome("12321") is True


def test_caesar_cipher(sp: StringProcessor) -> None:
    assert sp.caesar_cipher("abc", 3) == "def"
    assert sp.caesar_cipher("XYZ", 3) == "ABC"
    assert sp.caesar_cipher("abc", -1) == "zab"         # negative shift wraps backward
    assert sp.caesar_cipher("Hello, World!", 5) == "Mjqqt, Btwqi!"
    assert sp.caesar_cipher("abc", 0) == "abc"
    assert sp.caesar_cipher("abc", 26) == "abc"


def test_most_common_word(sp: StringProcessor) -> None:
    assert sp.most_common_word("apple banana apple cherry") == "apple"
    # tie: "cat" appears first, so it should win over "dog"
    assert sp.most_common_word("cat Dog CAT dog") == "cat"
    assert sp.most_common_word("The the THE") == "the"
    assert sp.most_common_word("") is None
    assert sp.most_common_word("   ") is None
```

### Notes on design choices

- **`reverse_words`** uses `str.split()` which already strips leading/trailing whitespace and collapses runs of whitespace — exactly what's required.
- **`is_palindrome`** filters with `ch.isalnum()` so spaces, punctuation, and other non-alphanumeric characters are ignored while digits and letters are kept. Empty string is treated as a palindrome.
- **`caesar_cipher`** normalizes `shift %= 26` first, so negative values behave correctly without special-case logic.
- **`most_common_word`** uses `(count, -first_index)` as the `max` key: bigger count wins, and if counts tie, the smaller `first_index` (i.e. earlier appearance) wins.
- Every method has type hints on parameters and return values, plus a brief docstring.