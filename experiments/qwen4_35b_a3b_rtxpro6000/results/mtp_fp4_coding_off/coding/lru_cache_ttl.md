```python
"""
TTLCache: An LRU cache with time-based expiration.

Uses a doubly-linked list + hash map for O(1) average time operations.
Does NOT use OrderedDict.
"""

import time
from typing import Any, Optional


class _Node:
    """Doubly-linked list node for LRU tracking."""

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
        self.prev: Optional["_Node"] = None
        self.next: Optional["_Node"] = None


class TTLCache:
    """LRU cache with per-key TTL expiration.

    All operations are O(1) average time using a doubly-linked list
    and a hash map internally.
    """

    def __init__(self, capacity: int, default_ttl: float) -> None:
        """Initialize the cache.

        Args:
            capacity: Maximum number of items the cache can hold.
            default_ttl: Default time-to-live in seconds for items.
        """
        self._capacity: int = capacity
        self._default_ttl: float = default_ttl
        self._map: dict[str, _Node] = {}
        # Sentinel nodes to avoid edge-case checks
        self._head: _Node = _Node("", None, 0.0)  # MRU side
        self._tail: _Node = _Node("", None, 0.0)  # LRU side
        self._head.next = self._tail
        self._tail.prev = self._head

    # ─── Internal helpers ───────────────────────────────────────────

    def _is_expired(self, node: _Node) -> bool:
        """Check if a node has expired based on current monotonic time."""
        return time.monotonic() >= node.expires_at

    def _remove_node(self, node: _Node) -> None:
        """Unlink a node from the doubly-linked list."""
        node.prev.next = node.next
        node.next.prev = node.prev
        node.prev = None
        node.next = None

    def _add_to_front(self, node: _Node) -> None:
        """Insert a node right after the head sentinel (MRU position)."""
        node.next = self._head.next
        node.prev = self._head
        self._head.next.prev = node
        self._head.next = node

    def _move_to_front(self, node: _Node) -> None:
        """Move an existing node to the MRU position."""
        self._remove_node(node)
        self._add_to_front(node)

    def _evict_lru(self) -> None:
        """Evict the least-recently-used non-expired item.

        If all items are expired, clears them all first.
        """
        # Walk from tail (LRU end) toward head
        current = self._tail.prev
        while current is not self._head:
            if not self._is_expired(current):
                # Found the LRU non-expired item — evict it
                self._remove_node(current)
                del self._map[current.key]
                return
            current = current.prev

        # All items are expired — clear everything
        self._clear_all()

    def _clear_all(self) -> None:
        """Remove all items from the cache and reset the linked list."""
        self._map.clear()
        self._head.next = self._tail
        self._tail.prev = self._head

    # ─── Public API ─────────────────────────────────────────────────

    def get(self, key: str) -> Optional[Any]:
        """Return the value for key if it exists and is not expired.

        Accessing a key marks it as most-recently-used.
        Returns None if the key is missing or expired.
        """
        node = self._map.get(key)
        if node is None:
            return None

        if self._is_expired(node):
            # Lazy cleanup: remove expired item on access
            self._remove_node(node)
            del self._map[key]
            return None

        # Mark as most-recently-used
        self._move_to_front(node)
        return node.value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Insert or update a key-value pair in the cache.

        If the cache is at capacity, the least-recently-used non-expired
        item is evicted. If all items are expired, they are cleared first.

        Args:
            key: Cache key.
            value: Value to store.
            ttl: Optional custom TTL in seconds; overrides default_ttl.
        """
        effective_ttl = ttl if ttl is not None else self._default_ttl
        expires_at = time.monotonic() + effective_ttl

        if key in self._map:
            # Update existing node
            node = self._map[key]
            node.value = value
            node.expires_at = expires_at
            self._move_to_front(node)
            return

        # Evict if at capacity
        if len(self._map) >= self._capacity:
            self._evict_lru()

        # Insert new node
        node = _Node(key, value, expires_at)
        self._map[key] = node
        self._add_to_front(node)

    def delete(self, key: str) -> bool:
        """Remove a key from the cache.

        Returns True if the key existed (regardless of expiration),
        False otherwise.
        """
        node = self._map.get(key)
        if node is None:
            return False

        self._remove_node(node)
        del self._map[key]
        return True

    def size(self) -> int:
        """Return the count of non-expired items in the cache.

        Performs lazy cleanup: expired items encountered during the
        scan are removed.
        """
        count = 0
        current = self._head.next
        expired_keys: list[str] = []

        while current is not self._tail:
            if self._is_expired(current):
                expired_keys.append(current.key)
            else:
                count += 1
            current = current.next

        # Remove expired items
        for key in expired_keys:
            node = self._map.get(key)
            if node is not None:
                self._remove_node(node)
                del self._map[key]

        return count
```

---

## Pytest Tests

```python
"""Tests for TTLCache using mocked time for deterministic control."""

import pytest
from unittest.mock import patch
from ttl_cache import TTLCache  # adjust import path as needed


@pytest.fixture
def mock_time():
    """Fixture that patches time.monotonic with a controllable clock."""
    with patch("ttl_cache.time.monotonic") as mock_mono:
        mock_mono.return_value = 1000.0
        yield mock_mono


class TestBasicGetPut:
    """Test basic put and get operations."""

    def test_put_and_get(self, mock_time):
        """Basic put followed by get returns the stored value."""
        cache = TTLCache(capacity=3, default_ttl=10.0)

        cache.put("a", 1)
        cache.put("b", "hello")

        assert cache.get("a") == 1
        assert cache.get("b") == "hello"
        assert cache.get("nonexistent") is None

    def test_put_overwrites_existing_key(self, mock_time):
        """Putting the same key again updates the value."""
        cache = TTLCache(capacity=3, default_ttl=10.0)

        cache.put("x", "old")
        cache.put("x", "new")

        assert cache.get("x") == "new"


class TestCapacityEviction:
    """Test LRU eviction when cache reaches capacity."""

    def test_lru_eviction_order(self, mock_time):
        """Least-recently-used item is evicted when at capacity."""
        cache = TTLCache(capacity=3, default_ttl=100.0)

        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)

        # Access "a" to make it MRU; order is now: b(LRU), c, a(MRU)
        assert cache.get("a") == 1

        # Adding "d" should evict "b" (LRU)
        cache.put("d", 4)

        assert cache.get("b") is None  # evicted
        assert cache.get("a") == 1    # still present
        assert cache.get("c") == 3    # still present
        assert cache.get("d") == 4    # newly added


class TestTTLExpiry:
    """Test that items expire after their TTL."""

    def test_item_expires_after_ttl(self, mock_time):
        """Item returns None after its TTL has elapsed."""
        cache = TTLCache(capacity=5, default_ttl=10.0)

        cache.put("key", "value")
        assert cache.get("key") == "value"

        # Advance time past TTL
        mock_time.return_value = 1011.0  # 1000 + 11 seconds

        assert cache.get("key") is None  # expired


class TestCustomPerKeyTTL:
    """Test custom per-key TTL overriding the default."""

    def test_custom_ttl_overrides_default(self, mock_time):
        """A key with a shorter custom TTL expires before the default."""
        cache = TTLCache(capacity=5, default_ttl=100.0)

        cache.put("short", "val1", ttl=5.0)
        cache.put("long", "val2", ttl=50.0)

        # Advance 6 seconds — "short" expires, "long" does not
        mock_time.return_value = 1006.0

        assert cache.get("short") is None   # expired (TTL=5)
        assert cache.get("long") == "val2"  # still valid (TTL=50)

        # Advance past "long"'s TTL
        mock_time.return_value = 1051.0

        assert cache.get("long") is None    # expired (TTL=50)


class TestDelete:
    """Test the delete operation."""

    def test_delete_existing_and_nonexisting(self, mock_time):
        """Delete returns True for existing keys, False otherwise."""
        cache = TTLCache(capacity=5, default_ttl=10.0)

        cache.put("a", 1)
        cache.put("b", 2)

        assert cache.delete("a") is True
        assert cache.get("a") is None
        assert cache.delete("a") is False  # already deleted
        assert cache.delete("nonexistent") is False

        # "b" should still be there
        assert cache.get("b") == 2


class TestSizeWithMixedItems:
    """Test size() with a mix of expired and valid items."""

    def test_size_counts_only_non_expired(self, mock_time):
        """size() returns only the count of non-expired items."""
        cache = TTLCache(capacity=5, default_ttl=10.0)

        cache.put("a", 1, ttl=5.0)   # expires at 1005
        cache.put("b", 2, ttl=15.0)  # expires at 1015
        cache.put("c", 3, ttl=20.0)  # expires at 1020

        assert cache.size() == 3

        # Advance to 1006 — "a" is expired
        mock_time.return_value = 1006.0
        assert cache.size() == 2  # "b" and "c" remain

        # Advance to 1016 — "b" is expired
        mock_time.return_value = 1016.0
        assert cache.size() == 1  # only "c" remains

        # Advance to 1021 — all expired
        mock_time.return_value = 1021.0
        assert cache.size() == 0
```

---

## Key Design Decisions

| Concern | Approach |
|---------|----------|
| **O(1) operations** | Doubly-linked list with sentinel head/tail nodes + dict hash map |
| **No OrderedDict** | Custom `_Node` class with `prev`/`next` pointers |
| **LRU tracking** | MRU end = head sentinel; LRU end = tail sentinel |
| **Expiration** | `time.monotonic()` compared against stored `expires_at` |
| **Lazy cleanup** | Expired items removed on `get()` access and during `size()` scan |
| **Eviction with all-expired** | `_evict_lru()` walks the list; if nothing is valid, clears all |
| **Test determinism** | `unittest.mock.patch` on `time.monotonic` — no `time.sleep` |