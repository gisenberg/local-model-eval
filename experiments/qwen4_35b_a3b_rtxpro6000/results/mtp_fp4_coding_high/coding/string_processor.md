## `string_processor.py`

```python
"""A small utility class for common string operations."""

from __future__ import annotations

from typing import Optional


class StringProcessor:
    """Stateless helper methods for transforming and analysing strings.

    All methods are static, so they can be called on the class
    (``StringProcessor.count_vowels(...)``) or on an instance.
    """

    VOWELS: frozenset[str] = frozenset("aeiou")

    @staticmethod
    def reverse_words(s: str) -> str:
        """Reverse the order of whitespace-separated words.

        Runs of whitespace collapse to a single space and any leading or
        trailing whitespace is stripped.

        >>> StringProcessor.reverse_words("  the  quick  brown fox ")
        'fox brown quick the'
        """
        return " ".join(reversed(s.split()))

    @staticmethod
    def count_vowels(s: str) -> int:
        """Count the vowels (a, e, i, o, u) in ``s``, case-insensitively.

        >>> StringProcessor.count_vowels("Hello World")
        3
        """
        return sum(1 for ch in s.lower() if ch in StringProcessor.VOWELS)

    @staticmethod
    def is_palindrome(s: str) -> bool:
        """Return True if ``s`` reads the same forwards and backwards.

        Comparison ignores case and every character that is not a letter
        or digit (spaces, punctuation, symbols, ...).

        >>> StringProcessor.is_palindrome("A man, a plan, a canal: Panama!")
        True
        """
        cleaned = [ch.lower() for ch in s if ch.isalnum()]
        return cleaned == cleaned[::-1]

    @staticmethod
    def caesar_cipher(s: str, shift: int) -> str:
        """Shift every letter in ``s`` by ``shift`` positions in the alphabet.

        Case is preserved, the alphabet wraps around, non-letters are left
        untouched, and negative shifts are supported.

        >>> StringProcessor.caesar_cipher("xyz", 3)
        'abc'
        >>> StringProcessor.caesar_cipher("abc", -1)
        'zab'
        """
        shift %= 26  # handles negatives and shifts larger than one alphabet
        result = []
        for ch in s:
            if "a" <= ch <= "z":
                result.append(chr((ord(ch) - ord("a") + shift) % 26 + ord("a")))
            elif "A" <= ch <= "Z":
                result.append(chr((ord(ch) - ord("A") + shift) % 26 + ord("A")))
            else:
                result.append(ch)
        return "".join(result)

    @staticmethod
    def most_common_word(s: str) -> Optional[str]:
        """Return the most frequent whitespace-separated word, lowercased.

        Words are compared case-insensitively. Ties are broken by order of
        first appearance. Returns ``None`` if ``s`` contains no words.

        >>> StringProcessor.most_common_word("Dog cat DOG cat")
        'dog'
        """
        counts: dict[str, int] = {}
        for word in s.lower().split():
            counts[word] = counts.get(word, 0) + 1

        if not counts:
            return None

        # dict preserves insertion order and max() keeps the first maximum,
        # which gives us the "first appearance wins" tie-break for free.
        return max(counts, key=counts.get)
```

## `test_string_processor.py`

```python
import pytest

from string_processor import StringProcessor


def test_reverse_words_collapses_whitespace_and_reverses_order():
    assert StringProcessor.reverse_words("the quick brown fox") == "fox brown quick the"
    assert StringProcessor.reverse_words("   leading   and   trailing   ") == "trailing and leading"
    assert StringProcessor.reverse_words("tabs\tand\nnewlines") == "newlines and tabs"
    assert StringProcessor.reverse_words("single") == "single"
    assert StringProcessor.reverse_words("") == ""
    assert StringProcessor.reverse_words("     ") == ""


def test_count_vowels_is_case_insensitive_and_ignores_non_vowels():
    assert StringProcessor.count_vowels("aeiouAEIOU") == 10
    assert StringProcessor.count_vowels("Hello World") == 3
    assert StringProcessor.count_vowels("rhythm") == 0
    assert StringProcessor.count_vowels("xyz 123 !@#") == 0
    assert StringProcessor.count_vowels("") == 0


def test_is_palindrome_ignores_case_spaces_and_punctuation():
    assert StringProcessor.is_palindrome("A man, a plan, a canal: Panama!")
    assert StringProcessor.is_palindrome("racecar")
    assert StringProcessor.is_palindrome("12321")
    assert StringProcessor.is_palindrome("")          # empty string is a palindrome
    assert StringProcessor.is_palindrome(".,; ")      # only punctuation -> palindrome
    assert not StringProcessor.is_palindrome("hello")
    assert not StringProcessor.is_palindrome("Open AI")


def test_caesar_cipher_shifts_letters_and_preserves_the_rest():
    assert StringProcessor.caesar_cipher("abc", 1) == "bcd"
    assert StringProcessor.caesar_cipher("xyz", 3) == "abc"          # wraps around
    assert StringProcessor.caesar_cipher("Hello, World!", 13) == "Uryyb, Jbeyq!"
    assert StringProcessor.caesar_cipher("abc", -1) == "zab"         # negative shift
    assert StringProcessor.caesar_cipher("abc", 26) == "abc"         # full rotation
    assert StringProcessor.caesar_cipher("abc", 27) == "bcd"
    assert StringProcessor.caesar_cipher("", 5) == ""


def test_most_common_word_is_case_insensitive_with_first_appearance_tiebreak():
    text = "the quick brown fox jumps over the lazy dog the fox"
    assert StringProcessor.most_common_word(text) == "the"
    assert StringProcessor.most_common_word("apple banana apple") == "apple"
    assert StringProcessor.most_common_word("Dog cat DOG cat") == "dog"   # tie -> first seen
    assert StringProcessor.most_common_word("  spaced   out   words  ") == "words"
    assert StringProcessor.most_common_word("") is None
    assert StringProcessor.most_common_word("   \t\n  ") is None
```

Run with:

```bash
pytest -v test_string_processor.py
```

### Design notes

- **`reverse_words`** relies on `str.split()` with no argument, which splits on arbitrary runs of whitespace and discards empty tokens — that single call handles collapsing, stripping, and splitting at once.
- **`caesar_cipher`** does `shift %= 26` up front, so negative and out-of-range shifts work with plain modular arithmetic (Python's `%` already returns a non-negative result for a positive modulus).
- **`most_common_word`** returns the lowercased form for determinism; if you'd rather get back the original casing of the first occurrence, keep a `first_seen: dict[str, str]` mapping alongside the counts and return `first_seen[best]`.
- **Complexity:** every method is O(n) time; `most_common_word` and `is_palindrome` use O(k) extra space where k is the number of distinct words / alphanumeric characters.