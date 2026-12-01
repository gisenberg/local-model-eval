Here is the `StringProcessor` class with all required methods, type hints, and docstrings, followed by 5 pytest tests covering each method.

### `string_processor.py`

```python
from typing import Optional

class StringProcessor:
    def reverse_words(self, s: str) -> str:
        """Reverse the order of words in a string, normalizing whitespace."""
        return ' '.join(reversed(s.split()))

    def count_vowels(self, s: str) -> int:
        """Count vowels (a, e, i, o, u) in a string, case-insensitive."""
        return sum(1 for char in s.lower() if char in 'aeiou')

    def is_palindrome(self, s: str) -> bool:
        """Check if a string is a palindrome, ignoring case, spaces, and punctuation."""
        cleaned = ''.join(char.lower() for char in s if char.isalnum())
        return cleaned == cleaned[::-1]

    def caesar_cipher(self, s: str, shift: int) -> str:
        """Apply a Caesar cipher with the given shift to alphabetic characters."""
        result = []
        for char in s:
            if 'a' <= char <= 'z':
                result.append(chr((ord(char) - ord('a') + shift) % 26 + ord('a')))
            elif 'A' <= char <= 'Z':
                result.append(chr((ord(char) - ord('A') + shift) % 26 + ord('A')))
            else:
                result.append(char)
        return ''.join(result)

    def most_common_word(self, s: str) -> Optional[str]:
        """Return the most frequent word (case-insensitive), or None if empty."""
        words = s.split()
        if not words:
            return None
        
        counts = {}
        for word in words:
            lower_word = word.lower()
            counts[lower_word] = counts.get(lower_word, 0) + 1
        
        max_count = max(counts.values())
        # Return the first word (in lowercase) that achieved the max count
        for word in words:
            if counts[word.lower()] == max_count:
                return word.lower()
        return None
```

### `test_string_processor.py`

```python
import pytest
from string_processor import StringProcessor

@pytest.fixture
def processor():
    return StringProcessor()

def test_reverse_words(processor):
    assert processor.reverse_words("  hello   world  ") == "world hello"
    assert processor.reverse_words("Python is awesome") == "awesome is Python"
    assert processor.reverse_words("") == ""

def test_count_vowels(processor):
    assert processor.count_vowels("Hello World") == 3
    assert processor.count_vowels("AEIOUaeiou") == 10
    assert processor.count_vowels("bcdfg") == 0

def test_is_palindrome(processor):
    assert processor.is_palindrome("A man, a plan, a canal: Panama") is True
    assert processor.is_palindrome("No 'x' in Nixon") is True
    assert processor.is_palindrome("Hello World") is False

def test_caesar_cipher(processor):
    assert processor.caesar_cipher("abc XYZ", 1) == "bcd YZA"
    assert processor.caesar_cipher("abc XYZ", -1) == "zab WXY"
    assert processor.caesar_cipher("Hello, World!", 3) == "Khoor, Zruog!"

def test_most_common_word(processor):
    assert processor.most_common_word("apple Banana apple orange banana apple") == "apple"
    assert processor.most_common_word("one two two one") == "one"  # tie -> first appears first
    assert processor.most_common_word("   ") is None
```

You can run the tests by saving the class in `string_processor.py` and the tests in `test_string_processor.py`, then executing `pytest test_string_processor.py` from your terminal.