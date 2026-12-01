Below is a complete implementation of `TTLCache` using a doubly-linked list plus hash map, with lazy expiration cleanup and O(1) average-time operations.

```python
import time
from typing import Any, Dict, Optional


class TTLCache:
    """
    LRU cache with per-item time-to-live expiration.

    Uses a doubly-linked list to track recency and a hash map for O(1) lookup.
    Expired items are removed lazily on access.
    """

    class _Node:
        """Internal doubly-linked-list node."""

        __slots__ = ("key", "value", "expires_at", "prev", "next")

        def __init__(
            self,
            key: str,
            value: Any,
            expires_at: float,
        ) -> None:
            self.key: str = key
            self.value: Any = value
            self.expires_at: float = expires_at
            self.prev: Optional[TTLCache._Node] = None
            self.next: Optional[TTLCache._Node] = None

    def __init__(self, capacity: int, default_ttl: float) -> None:
        """
        Initialize the cache.

        Args:
            capacity: Maximum number of non-expired items the cache can hold.
            default_ttl: Default lifetime in seconds for cache entries.
        """
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if default_ttl < 0:
            raise ValueError("default_ttl must be non-negative")

        self.capacity: int = capacity
        self.default_ttl: float = default_ttl
        self._items: Dict[str, TTLCache._Node] = {}

        # Dummy head and tail sentinels.
        # Most recently used item is right after head.
        # Least recently used item is right before tail.
        self._head: TTLCache._Node = self._Node("", None, 0.0)
        self._tail: TTLCache._Node = self._Node("", None, 0.0)
        self._head.next = self._tail
        self._tail.prev = self._head

    def get(self, key: str) -> Optional[Any]:
        """
        Return the value for `key` if it exists and is not expired.

        Accessing a key makes it the most-recently-used item.
        Expired items are removed lazily.

        Args:
            key: Key to look up.

        Returns:
            The cached value, or None if missing or expired.
        """
        node = self._items.get(key)
        if node is None:
            return None

        if self._is_expired(node):
            self._remove_node(node)
            del self._items[key]
            return None

        self._move_to_front(node)
        return node.value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """
        Insert or update a cache entry.

        If the key already exists, its value, expiration, and recency are updated.
        If inserting a new key would exceed capacity, the least-recently-used
        non-expired item is evicted. If all items are expired, they are cleared
        first.

        Args:
            key: Key to insert or update.
            value: Value to cache.
            ttl: Optional custom lifetime in seconds. Overrides default_ttl.
        """
        if ttl is None:
            ttl = self.default_ttl
        if ttl < 0:
            raise ValueError("ttl must be non-negative")

        now = time.monotonic()
        expires_at = now + ttl

        node = self._items.get(key)
        if node is not None:
            node.value = value
            node.expires_at = expires_at
            self._move_to_front(node)
            return

        self._purge_all_expired(now)

        if len(self._items) >= self.capacity:
            lru = self._tail.prev
            if lru is not None and lru is not self._head:
                self._remove_node(lru)
                del self._items[lru.key]

        new_node = self._Node(key, value, expires_at)
        self._items[key] = new_node
        self._add_to_front(new_node)

    def delete(self, key: str) -> bool:
        """
        Remove `key` from the cache if present.

        Args:
            key: Key to remove.

        Returns:
            True if the key existed, False otherwise.
        """
        node = self._items.pop(key, None)
        if node is None:
            return False

        self._remove_node(node)
        return True

    def size(self) -> int:
        """
        Return the number of non-expired items in the cache.

        Expired items are removed lazily during this call.

        Returns:
            Count of valid, non-expired cache entries.
        """
        self._purge_all_expired(time.monotonic())
        return len(self._items)

    def _is_expired(self, node: "_Node") -> bool:
        """Return True if `node` has expired at the current monotonic time."""
        return time.monotonic() >= node.expires_at

    def _add_to_front(self, node: "_Node") -> None:
        """Insert `node` immediately after the dummy head."""
        first = self._head.next
        assert first is not None

        node.prev = self._head
        node.next = first

        self._head.next = node
        first.prev = node

    def _remove_node(self, node: "_Node") -> None:
        """Remove `node` from the doubly-linked list."""
        prev_node = node.prev
        next_node = node.next
        assert prev_node is not None
        assert next_node is not None

        prev_node.next = next_node
        next_node.prev = prev_node

        node.prev = None
        node.next = None

    def _move_to_front(self, node: "_Node") -> None:
        """Move an existing `node` to the most-recently-used position."""
        self._remove_node(node)
        self._add_to_front(node)

    def _purge_all_expired(self, now: float) -> None:
        """Remove all expired entries using the provided monotonic timestamp."""
        expired_keys = [
            key for key, node in self._items.items() if now >= node.expires_at
        ]
        for key in expired_keys:
            node = self._items.pop(key, None)
            if node is not None:
                self._remove_node(node)
```

Pytest tests:

```python
from typing import Iterator
from unittest.mock import patch

import pytest

from ttl_cache import TTLCache


@pytest.fixture
def mock_time() -> Iterator[callable]:  # type: ignore[valid-type]
    """Patch time.monotonic with a controllable fake clock."""
    current = [1000.0]

    def fake_monotonic() -> float:
        return current[0]

    def advance(seconds: float) -> None:
        current[0] += seconds

    fake_monotonic.advance = advance  # type: ignore[attr-defined]

    with patch("ttl_cache.time.monotonic", fake_monotonic):
        yield fake_monotonic


def test_basic_get_put(mock_time: callable) -> None:  # type: ignore[valid-type]
    cache = TTLCache(capacity=2, default_ttl=10.0)

    assert cache.get("a") is None

    cache.put("a", 1)
    cache.put("b", 2)

    assert cache.get("a") == 1
    assert cache.get("b") == 2


def test_capacity_eviction_lru_order(mock_time: callable) -> None:  # type: ignore[valid-type]
    cache = TTLCache(capacity=2, default_ttl=100.0)

    cache.put("a", 1)
    cache.put("b", 2)

    # Make "a" most recently used.
    assert cache.get("a") == 1

    # Inserting "c" should evict "b".
    cache.put("c", 3)

    assert cache.get("a") == 1
    assert cache.get("b") is None
    assert cache.get("c") == 3


def test_ttl_expiry(mock_time: callable) -> None:  # type: ignore[valid-type]
    cache = TTLCache(capacity=2, default_ttl=5.0)

    cache.put("a", 1)

    assert cache.get("a") == 1

    mock_time.advance(5.0)  # type: ignore[attr-defined]

    assert cache.get("a") is None
    assert cache.size() == 0


def test_custom_per_key_ttl(mock_time: callable) -> None:  # type: ignore[valid-type]
    cache = TTLCache(capacity=2, default_ttl=100.0)

    cache.put("short", "s", ttl=2.0)
    cache.put("long", "l")

    mock_time.advance(3.0)  # type: ignore[attr-defined]

    assert cache.get("short") is None
    assert cache.get("long") == "l"


def test_delete(mock_time: callable) -> None:  # type: ignore[valid-type]
    cache = TTLCache(capacity=2, default_ttl=100.0)

    cache.put("a", 1)

    assert cache.delete("a") is True
    assert cache.delete("a") is False
    assert cache.get("a") is None


def test_size_with_mixed_expired_and_valid_items(mock_time: callable) -> None:  # type: ignore[valid-type]
    cache = TTLCache(capacity=3, default_ttl=10.0)

    cache.put("expired", 1, ttl=1.0)
    cache.put("valid1", 2, ttl=20.0)
    cache.put("valid2", 3, ttl=20.0)

    mock_time.advance(2.0)  # type: ignore[attr-defined]

    assert cache.size() == 2
    assert cache.get("expired") is None
    assert cache.get("valid1") == 2
    assert cache.get("valid2") == 3
    assert cache.size() == 2
```

Notes:

- Save the implementation as `ttl_cache.py` and the tests as `test_ttl_cache.py`.
- `time.monotonic()` is patched at `ttl_cache.time.monotonic`, which is the correct target because the module imports `time` and calls `time.monotonic()` internally.
- Expired entries are removed lazily on `get`, `put`, and `size`.
- `put` first purges all expired entries before evicting an LRU item.