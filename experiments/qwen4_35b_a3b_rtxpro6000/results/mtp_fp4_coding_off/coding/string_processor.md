```python
# string_processor.py
from typing import Optional
import string
import re
from collections import Counter


class StringProcessor:
    """A utility class providing various string processing methods."""

    @staticmethod
    def reverse_words(s: str) -> str:
        """Reverse the order of words in a string.

        Multiple spaces between words are collapsed into a single space.
        Leading and trailing spaces are removed.

        Args:
            s: Input string.

        Returns:
            String with words in reversed order and normalized whitespace.
        """
        words = s.split()
        return " ".join(reversed(words))

    @staticmethod
    def count_vowels(s: str) -> int:
        """Count the number of vowels (a, e, i, o, u) in the string.

        The count is case-insensitive.

        Args:
            s: Input string.

        Returns:
            Number of vowel characters found.
        """
        vowels = set("aeiouAEIOU")
        return sum(1 for ch in s if ch in vowels)

    @staticmethod
    def is_palindrome(s: str) -> bool:
        """Check if the string is a palindrome.

        Ignores case, spaces, and punctuation.

        Args:
            s: Input string.

        Returns:
            True if the string is a palindrome, False otherwise.
        """
        cleaned = "".join(ch.lower() for ch in s if ch.isalnum())
        return cleaned == cleaned[::-1]

    @staticmethod
    def caesar_cipher(s: str, shift: int) -> str:
        """Apply a Caesar cipher with the given shift.

        Only alphabetic characters (a-z, A-Z) are shifted.
        All other characters are left unchanged.
        Negative shifts are supported.

        Args:
            s: Input string.
            shift: Number of positions to shift each letter.

        Returns:
            The encoded string.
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

    @staticmethod
    def most_common_word(s: str) -> Optional[str]:
        """Return the most frequently occurring word in the string.

        Comparison is case-insensitive. If there is a tie, the word that
        appears first in the string is returned. Returns None for empty
        or whitespace-only strings.

        Args:
            s: Input string.

        Returns:
            The most common word, or None if the string is empty.
        """
        words = s.split()
        if not words:
            return None

        # Normalize to lowercase for counting, but track first occurrence order
        lower_words = [w.lower() for w in words]
        freq = Counter(lower_words)
        max_count = max(freq.values())

        # Return the first word (by original order) that has the max frequency
        for word in lower_words:
            if freq[word] == max_count:
                return word

        return None  # unreachable, but satisfies type checker
```

---

```python
# test_string_processor.py
import pytest
from string_processor import StringProcessor


class TestReverseWords:
    """Tests for StringProcessor.reverse_words."""

    def test_basic_reversal(self):
        assert StringProcessor.reverse_words("hello world foo") == "foo world hello"

    def test_extra_spaces_and_leading_trailing(self):
        assert StringProcessor.reverse_words("  one   two  three  ") == "three two one"

    def test_single_word_and_empty(self):
        assert StringProcessor.reverse_words("hello") == "hello"
        assert StringProcessor.reverse_words("") == ""
        assert StringProcessor.reverse_words("   ") == ""


class TestCountVowels:
    """Tests for StringProcessor.count_vowels."""

    def test_mixed_case(self):
        assert StringProcessor.count_vowels("Hello World") == 3  # e, o, o

    def test_no_vowels(self):
        assert StringProcessor.count_vowels("rhythm") == 0

    def test_all_vowels(self):
        assert StringProcessor.count_vowels("aeiouAEIOU") == 10


class TestIsPalindrome:
    """Tests for StringProcessor.is_palindrome."""

    def test_simple_palindrome(self):
        assert StringProcessor.is_palindrome("racecar") is True

    def test_palindrome_with_spaces_and_punctuation(self):
        assert StringProcessor.is_palindrome("A man, a plan, a canal! Panama") is True

    def test_not_a_palindrome(self):
        assert StringProcessor.is_palindrome("hello") is False


class TestCaesarCipher:
    """Tests for StringProcessor.caesar_cipher."""

    def test_basic_shift(self):
        assert StringProcessor.caesar_cipher("abc", 3) == "def"

    def test_wrap_around(self):
        assert StringProcessor.caesar_cipher("xyz", 3) == "abc"

    def test_negative_shift_and_non_alpha(self):
        assert StringProcessor.caesar_cipher("def", -3) == "abc"
        assert StringProcessor.caesar_cipher("Hello, World!", 1) == "Ifmmp, Xpsme!"


class TestMostCommonWord:
    """Tests for StringProcessor.most_common_word."""

    def test_basic_frequency(self):
        assert StringProcessor.most_common_word("apple banana apple cherry") == "apple"

    def test_tie_returns_first_occurrence(self):
        # "cat" appears first and is tied with "dog" (2 each)
        assert StringProcessor.most_common_word("cat dog cat dog") == "cat"

    def test_empty_string_returns_none(self):
        assert StringProcessor.most_common_word("") is None
        assert StringProcessor.most_common_word("   ") is None
```

---

## How to run

```bash
pip install pytest
pytest test_string_processor.py -v
```

## Key design decisions

| Decision | Rationale |
|----------|-----------|
| All methods are `@staticmethod` | The class is stateless; no instance data is needed. |
| `split()` for word reversal | Python's `str.split()` with no args already handles multiple/leading/trailing spaces. |
| `isalnum()` for palindrome check | Filters out all punctuation and whitespace in one clean check. |
| `Counter` + iteration for `most_common_word` | `Counter.most_common()` doesn't guarantee first-occurrence order on ties, so we iterate the original word list to find the first word with the max frequency. |
| `% 26` modular arithmetic in Caesar cipher | Handles both positive and negative shifts, and wrap-around, in a single expression. |