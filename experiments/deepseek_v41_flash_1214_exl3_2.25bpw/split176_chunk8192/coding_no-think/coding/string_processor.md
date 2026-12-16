```python
from typing import Optional
import re


class StringProcessor:
    """A utility class for common string processing operations."""

    def reverse_words(self, s: str) -> str:
        """Reverse the order of words in a string.

        Multiple spaces between words are collapsed to a single space,
        and leading/trailing spaces are removed.
        """
        words = s.split()
        return " ".join(reversed(words))

    def count_vowels(self, s: str) -> int:
        """Count vowels (a, e, i, o, u) in the string, case-insensitive."""
        return sum(1 for ch in s.lower() if ch in "aeiou")

    def is_palindrome(self, s: str) -> bool:
        """Check if the string is a palindrome, ignoring case, spaces, and punctuation."""
        cleaned = re.sub(r"[^a-zA-Z0-9]", "", s).lower()
        return cleaned == cleaned[::-1]

    def caesar_cipher(self, s: str, shift: int) -> str:
        """Apply a Caesar cipher shift to alphabetic characters.

        Only a-z and A-Z are shifted; other characters are left unchanged.
        Negative shifts are supported.
        """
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

        If there is a tie, return the word that appears first.
        Returns None for empty strings.
        """
        words = s.lower().split()
        if not words:
            return None

        counts: dict[str, int] = {}
        first_seen: dict[str, int] = {}
        for i, w in enumerate(words):
            counts[w] = counts.get(w, 0) + 1
            if w not in first_seen:
                first_seen[w] = i

        # Sort by count descending, then by first appearance ascending
        best = max(counts.items(), key=lambda kv: (kv[1], -first_seen[kv[0]]))
        return best[0]
```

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
    assert sp.reverse_words("   ") == ""


def test_count_vowels(sp):
    assert sp.count_vowels("Hello World") == 3
    assert sp.count_vowels("AEIOUaeiou") == 10
    assert sp.count_vowels("xyz") == 0
    assert sp.count_vowels("") == 0


def test_is_palindrome(sp):
    assert sp.is_palindrome("A man, a plan, a canal: Panama") is True
    assert sp.is_palindrome("race a car") is False
    assert sp.is_palindrome("") is True
    assert sp.is_palindrome("No 'x' in Nixon") is True


def test_caesar_cipher(sp):
    assert sp.caesar_cipher("abc", 1) == "bcd"
    assert sp.caesar_cipher("XYZ", 3) == "ABC"
    assert sp.caesar_cipher("Hello, World!", 5) == "Mjqqt, Btwqi!"
    assert sp.caesar_cipher("abc", -1) == "zab"
    assert sp.caesar_cipher("abc", 26) == "abc"


def test_most_common_word(sp):
    assert sp.most_common_word("the cat the dog the") == "the"
    assert sp.most_common_word("Apple apple Banana banana") == "apple"
    assert sp.most_common_word("") is None
    assert sp.most_common_word("   ") is None
    assert sp.most_common_word("one two three") == "one"
```

Notes on the implementation:

- `reverse_words` uses `str.split()` which handles collapsing whitespace and stripping automatically.
- `is_palindrome` strips everything except alphanumerics before comparing.
- `caesar_cipher` uses modular arithmetic so negative shifts and shifts ≥ 26 work naturally.
- `most_common_word` breaks ties by first appearance using a `max` key that prioritizes higher count and earlier first-seen index.