```python
from typing import Optional
import re


class StringProcessor:
    """A collection of string manipulation utilities."""

    def reverse_words(self, s: str) -> str:
        """Reverse the order of words in a string, collapsing whitespace."""
        return " ".join(s.split()[::-1])

    def count_vowels(self, s: str) -> int:
        """Count vowels (a, e, i, o, u) in a string, case-insensitive."""
        return sum(1 for ch in s.lower() if ch in "aeiou")

    def is_palindrome(self, s: str) -> bool:
        """Check if a string is a palindrome, ignoring case, spaces, and punctuation."""
        cleaned = re.sub(r"[^a-zA-Z0-9]", "", s).lower()
        return cleaned == cleaned[::-1]

    def caesar_cipher(self, s: str, shift: int) -> str:
        """Apply a Caesar cipher shift to alphabetic characters, leaving others unchanged."""
        shift %= 26  # normalize negative/large shifts
        result = []
        for ch in s:
            if "a" <= ch <= "z":
                result.append(chr((ord(ch) - ord("a") + shift) % 26 + ord("a")))
            elif "A" <= ch <= "Z":
                result.append(chr((ord(ch) - ord("A") + shift) % 26 + ord("A")))
            else:
                result.append(ch)
        return "".join(result)

    def most_common_word(self, s: str) -> Optional[str]:
        """Return the most frequently occurring word (case-insensitive).

        On ties, the word that appears first wins. Returns None for empty strings.
        """
        words = s.lower().split()
        if not words:
            return None

        counts: dict[str, int] = {}
        first_index: dict[str, int] = {}
        for i, w in enumerate(words):
            counts[w] = counts.get(w, 0) + 1
            if w not in first_index:
                first_index[w] = i

        # Sort by count desc, then by first appearance asc
        best = min(counts, key=lambda w: (-counts[w], first_index[w]))
        return best
```

Now let me write the pytest tests:

```python
import pytest
from string_processor import StringProcessor


@pytest.fixture
def sp():
    return StringProcessor()


def test_reverse_words(sp):
    assert sp.reverse_words("hello world") == "world hello"
    assert sp.reverse_words("  one   two three  ") == "three two one"
    assert sp.reverse_words("single") == "single"
    assert sp.reverse_words("") == ""
    assert sp.reverse_words("   ") == ""


def test_count_vowels(sp):
    assert sp.count_vowels("hello") == 2
    assert sp.count_vowels("AEIOU") == 5
    assert sp.count_vowels("xyz") == 0
    assert sp.count_vowels("") == 0
    assert sp.count_vowels("Programming is FUN") == 5


def test_is_palindrome(sp):
    assert sp.is_palindrome("racecar") is True
    assert sp.is_palindrome("A man, a plan, a canal: Panama") is True
    assert sp.is_palindrome("Hello") is False
    assert sp.is_palindrome("") is True
    assert sp.is_palindrome("No 'x' in Nixon") is True


def test_caesar_cipher(sp):
    assert sp.caesar_cipher("abc", 1) == "bcd"
    assert sp.caesar_cipher("XYZ", 3) == "ABC"
    assert sp.caesar_cipher("Hello, World!", 5) == "Mjqqt, Btwqi!"
    assert sp.caesar_cipher("abc", -1) == "zab"
    assert sp.caesar_cipher("abc", 26) == "abc"
    assert sp.caesar_cipher("abc", -26) == "abc"
    assert sp.caesar_cipher("mixed-123", 2) == "okzif-123"


def test_most_common_word(sp):
    assert sp.most_common_word("the cat the dog the") == "the"
    # Tie: "apple" appears 2 times, "banana" appears 2 times — "apple" first
    assert sp.most_common_word("apple banana apple banana") == "apple"
    assert sp.most_common_word("Hello hello WORLD world hello") == "hello"
    assert sp.most_common_word("single") == "single"
    assert sp.most_common_word("") is None
    assert sp.most_common_word("   ") is None
```

**Notes on edge cases handled in `most_common_word`:**
- On ties, we use `min` with a tuple key `(-count, first_index)`: higher counts sort earlier, and among equal counts lower first-index sorts earlier — so the earliest-appearing word wins.
- Empty strings and whitespace-only strings return `None` since `split()` yields an empty list.

**Notes on `caesar_cipher`:**
- Using `shift %= 26` handles both negative shifts and shifts larger than 26 cleanly. In Python, `%` with negative dividends yields a non-negative result (e.g., `-1 % 26 == 25`), which correctly maps `"abc"` shifted by `-1` to `"zab"`.

**Notes on `is_palindrome`:**
- The regex `[^a-zA-Z0-9]` removes all non-alphanumeric characters (spaces, punctuation, etc.) before comparing forward vs. reversed.