Here is the implementation of the `StringProcessor` class followed by the pytest tests.

### `string_processor.py`

```python
from typing import Optional

class StringProcessor:
    def reverse_words(self, s: str) -> str:
        """Reverse the order of words, normalizing spaces and trimming edges."""
        return ' '.join(reversed(s.split()))

    def count_vowels(self, s: str) -> int:
        """Count vowels (a, e, i, o, u) in a string, case-insensitive."""
        return sum(1 for char in s.lower() if char in 'aeiou')

    def is_palindrome(self, s: str) -> bool:
        """Check if a string is a palindrome, ignoring case, spaces, and punctuation."""
        cleaned = ''.join(char.lower() for char in s if char.isalnum())
        return cleaned == cleaned[::-1]

    def caesar_cipher(self, s: str, shift: int) -> str:
        """Apply a Caesar cipher, shifting only a-z and A-Z (supports negative shifts)."""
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
        """Return the most frequent word (case-insensitive), first appearing on ties."""
        words = s.lower().split()
        if not words:
            return None
        
        counts = {}
        for word in words:
            counts[word] = counts.get(word, 0) + 1
        
        # max() returns the first key encountered with the highest value
        return max(counts, key=counts.get)
```

### `test_string_processor.py`

```python
import pytest
from string_processor import StringProcessor

@pytest.fixture
def processor():
    return StringProcessor()

def test_reverse_words(processor):
    assert processor.reverse_words("hello world") == "world hello"
    assert processor.reverse_words("  multiple   spaces  here ") == "here spaces multiple"
    assert processor.reverse_words("single") == "single"

def test_count_vowels(processor):
    assert processor.count_vowels("Hello World") == 3
    assert processor.count_vowels("AEIOUaeiou") == 10
    assert processor.count_vowels("bcdfg") == 0

def test_is_palindrome(processor):
    assert processor.is_palindrome("A man, a plan, a canal: Panama") is True
    assert processor.is_palindrome("race a car") is False
    assert processor.is_palindrome("No 'x' in Nixon") is True

def test_caesar_cipher(processor):
    assert processor.caesar_cipher("abc XYZ!", 3) == "def ABC!"
    assert processor.caesar_cipher("def ABC!", -3) == "abc XYZ!"
    assert processor.caesar_cipher("Hello, World!", 0) == "Hello, World!"

def test_most_common_word(processor):
    assert processor.most_common_word("apple banana apple orange banana apple") == "apple"
    assert processor.most_common_word("Hello hello WORLD world") == "hello"  # tie -> first seen
    assert processor.most_common_word("") is None
    assert processor.most_common_word("   ") is None
```

You can run the tests by saving the class in `string_processor.py` and the tests in `test_string_processor.py`, then executing `pytest` in your terminal.