```python
import re
from collections import Counter
from typing import Optional


class StringProcessor:
    def reverse_words(self, s: str) -> str:
        """Reverse the order of whitespace-separated words; collapse spaces."""
        words = s.split()
        return " ".join(words[::-1])

    def count_vowels(self, s: str) -> int:
        """Count vowels (a, e, i, o, u) case-insensitively."""
        return sum(1 for c in s.lower() if c in "aeiou")

    def is_palindrome(self, s: str) -> bool:
        """Check if s is a palindrome ignoring case, spaces, and punctuation."""
        filtered = [c.lower() for c in s if c.isalnum()]
        return filtered == filtered[::-1]

    def caesar_cipher(self, s: str, shift: int) -> str:
        """Apply a Caesar cipher with the given shift to ASCII letters only."""
        shift = shift % 26
        out = []
        for c in s:
            if "a" <= c <= "z":
                out.append(chr((ord(c) - ord("a") + shift) % 26 + ord("a")))
            elif "A" <= c <= "Z":
                out.append(chr((ord(c) - ord("A") + shift) % 26 + ord("A")))
            else:
                out.append(c)
        return "".join(out)

    def most_common_word(self, s: str) -> Optional[str]:
        """Return the most frequent word (case-insensitive), ties broken by first appearance."""
        words = re.findall(r"[A-Za-z]+", s.lower())
        if not words:
            return None
        counts = Counter(words)

        # Track first-appearance order for deterministic tie-breaking.
        seen: set[str] = set()
        order: list[str] = []
        for w in words:
            if w not in seen:
                seen.add(w)
                order.append(w)

        max_count = max(counts.values())
        for w in order:
            if counts[w] == max_count:
                return w
        return None
```

```python
import pytest
from string_processor import StringProcessor


sp = StringProcessor()


def test_reverse_words():
    assert sp.reverse_words("hello   world  ") == "world hello"
    assert sp.reverse_words("one two three four") == "four three two one"
    assert sp.reverse_words("") == ""
    assert sp.reverse_words("   single   ") == "single"


def test_count_vowels():
    assert sp.count_vowels("Hello World") == 3
    assert sp.count_vowels("AEIOU") == 5
    assert sp.count_vowels("xyz") == 0
    assert sp.count_vowels("") == 0


def test_is_palindrome():
    assert sp.is_palindrome("A man, a plan, a canal: Panama") is True
    assert sp.is_palindrome("No lemon, no melon") is True
    assert sp.is_palindrome("Hello") is False
    assert sp.is_palindrome("") is True


def test_caesar_cipher():
    assert sp.caesar_cipher("abc XYZ", 3) == "def ABC"
    assert sp.caesar_cipher("abc", -1) == "zab"
    assert sp.caesar_cipher("Hello, World!", 0) == "Hello, World!"
    assert sp.caesar_cipher("Ab3!z", 26) == "Ab3!z"  # full cycle
    assert sp.caesar_cipher("Zz", 1) == "Aa"


def test_most_common_word():
    assert sp.most_common_word("the cat and the dog") == "the"
    assert sp.most_common_word("Alpha beta alpha beta") == "alpha"  # tie → first
    assert sp.most_common_word("") is None
    assert sp.most_common_word("   ") is None
    assert sp.most_common_word("one two two three three four") == "two"
```