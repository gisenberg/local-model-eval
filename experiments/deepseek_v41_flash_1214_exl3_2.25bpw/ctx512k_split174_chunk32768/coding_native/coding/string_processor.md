# StringProcessor

```python
from typing import Optional
from collections import Counter


class StringProcessor:
    """A collection of string manipulation utilities."""

    def reverse_words(self, s: str) -> str:
        """Reverse the order of words in `s`, collapsing whitespace to single spaces."""
        return " ".join(s.split()[::-1])

    def count_vowels(self, s: str) -> int:
        """Count vowels (a, e, i, o, u) in `s`, case-insensitively."""
        return sum(1 for c in s.lower() if c in "aeiou")

    def is_palindrome(self, s: str) -> bool:
        """Return True if `s` is a palindrome, ignoring case, spaces, and punctuation."""
        cleaned = "".join(c.lower() for c in s if c.isalnum())
        return cleaned == cleaned[::-1]

    def caesar_cipher(self, s: str, shift: int) -> str:
        """Apply a Caesar cipher to `s` with the given `shift` (supports negatives).

        Only letters a-z and A-Z are shifted; all other characters are unchanged.
        """
        result = []
        for c in s:
            if "a" <= c <= "z":
                result.append(chr((ord(c) - ord("a") + shift) % 26 + ord("a")))
            elif "A" <= c <= "Z":
                result.append(chr((ord(c) - ord("A") + shift) % 26 + ord("A")))
            else:
                result.append(c)
        return "".join(result)

    def most_common_word(self, s: str) -> Optional[str]:
        """Return the most frequent word in `s` (case-insensitive).

        Ties are broken by first appearance. Returns None for empty input.
        """
        words = s.lower().split()
        if not words:
            return None
        counts = Counter(words)
        max_count = max(counts.values())
        for w in words:
            if counts[w] == max_count:
                return w
        return None
```

# Tests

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
    assert sp.most_common_word("") is None
    assert sp.most_common_word("a b a b") == "a"  # tie → first appearance
```

### Notes on edge cases

- **`reverse_words`** uses `str.split()` (no argument), which splits on any whitespace and drops empty tokens — so multiple spaces collapse automatically and leading/trailing spaces are removed.
- **`is_palindrome`** keeps only alphanumeric characters via `str.isalnum()`, which handles punctuation and spaces in one pass.
- **`caesar_cipher`** uses `% 26` on the offset, so negative shifts wrap correctly (e.g., `-1` maps `a → z`).
- **`most_common_word`** iterates over the original word list to find the first word achieving the maximum count, giving deterministic tie-breaking by first appearance.