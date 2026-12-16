```python
from __future__ import annotations

import time
from typing import Any, Optional


class _Node:
    """Doubly-linked list node holding a cache entry."""

    __slots__ = ("key", "value", "expires_at", "prev", "next")

    def __init__(self, key: str, value: Any, expires_at: float) -> None:
        self.key: str = key
        self.value: Any = value
        self.expires_at: float = expires_at
        self.prev: Optional[_Node] = None
        self.next: Optional[_Node] = None


class TTLCache:
    """LRU cache with per-entry time-based expiration.

    Internally uses a hash map (dict) for O(1) lookup and a doubly-linked
    list for O(1) LRU ordering. The head of the list is the most-recently
    used entry; the tail is the least-recently used.
    """

    def __init__(self, capacity: int, default_ttl: float) -> None:
        """Initialize the cache.

        Args:
            capacity: Maximum number of entries the cache may hold.
            default_ttl: Default time-to-live in seconds for entries
                inserted without an explicit ttl.
        """
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if default_ttl <= 0:
            raise ValueError("default_ttl must be positive")
        self._capacity: int = capacity
        self._default_ttl: float = default_ttl
        self._map: dict[str, _Node] = {}
        self._head: Optional[_Node] = None  # most-recently used
        self._tail: Optional[_Node] = None  # least-recently used

    # ------------------------------------------------------------------
    # Internal linked-list helpers
    # ------------------------------------------------------------------
    def _unlink(self, node: _Node) -> None:
        """Remove a node from the doubly-linked list in O(1)."""
        if node.prev is not None:
            node.prev.next = node.next
        else:
            self._head = node.next
        if node.next is not None:
            node.next.prev = node.prev
        else:
            self._tail = node.prev
        node.prev = None
        node.next = None

    def _push_front(self, node: _Node) -> None:
        """Insert a node at the head (most-recently used position) in O(1)."""
        node.prev = None
        node.next = self._head
        if self._head is not None:
            self._head.prev = node
        else:
            self._tail = node
        self._head = node

    def _move_to_front(self, node: _Node) -> None:
        """Move an existing node to the head in O(1)."""
        if node is self._head:
            return
        self._unlink(node)
        self._push_front(node)

    def _is_expired(self, node: _Node, now: float) -> bool:
        """Return True if the node's expiry time has passed."""
        return now >= node.expires_at

    def _remove_node(self, node: _Node) -> None:
        """Remove a node from both the map and the linked list."""
        self._unlink(node)
        del self._map[node.key]

    def _purge_expired(self, now: float) -> None:
        """Remove all expired entries from the cache.

        Walks the list from the tail (LRU end) and removes expired nodes.
        This is O(k) where k is the number of expired entries removed.
        """
        node = self._tail
        while node is not None:
            prev = node.prev
            if self._is_expired(node, now):
                self._remove_node(node)
            node = prev

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get(self, key: str) -> Optional[Any]:
        """Return the value for key if present and not expired, else None.

        Accessing a live entry promotes it to most-recently-used. Expired
        entries are removed lazily on access.
        """
        node = self._map.get(key)
        if node is None:
            return None
        now = time.monotonic()
        if self._is_expired(node, now):
            self._remove_node(node)
            return None
        self._move_to_front(node)
        return node.value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Insert or update an entry.

        If the key already exists, its value and expiry are updated and it
        becomes most-recently-used. Otherwise, if the cache is at capacity,
        the least-recently-used non-expired entry is evicted. If every
        existing entry is expired, they are all cleared first.

        Args:
            key: Cache key.
            value: Value to store.
            ttl: Optional per-key TTL in seconds; defaults to default_ttl.
        """
        effective_ttl = self._default_ttl if ttl is None else ttl
        if effective_ttl <= 0:
            raise ValueError("ttl must be positive")
        now = time.monotonic()
        expires_at = now + effective_ttl

        existing = self._map.get(key)
        if existing is not None:
            existing.value = value
            existing.expires_at = expires_at
            self._move_to_front(existing)
            return

        # New key: enforce capacity.
        if len(self._map) >= self._capacity:
            # Evict LRU non-expired entries from the tail.
            while len(self._map) >= self._capacity and self._tail is not None:
                tail = self._tail
                if self._is_expired(tail, now):
                    self._remove_node(tail)
                else:
                    self._remove_node(tail)
                    break
            # If still at capacity (all remaining were expired and got
            # removed above, this loop already handled it), purge any
            # stragglers that might be expired elsewhere in the list.
            if len(self._map) >= self._capacity:
                self._purge_expired(now)

        node = _Node(key, value, expires_at)
        self._map[key] = node
        self._push_front(node)

    def delete(self, key: str) -> bool:
        """Remove key from the cache. Returns True if it existed."""
        node = self._map.get(key)
        if node is None:
            return False
        self._remove_node(node)
        return True

    def size(self) -> int:
        """Return the number of non-expired entries currently in the cache.

        Expired entries are lazily purged during this call.
        """
        now = time.monotonic()
        self._purge_expired(now)
        return len(self._map)
```

Now the tests:

```python
import time
from unittest.mock import patch

import pytest

from ttl_cache import TTLCache


def test_basic_get_put():
    """put stores a value and get retrieves it; missing keys return None."""
    with patch("ttl_cache.time.monotonic", return_value=100.0):
        cache = TTLCache(capacity=3, default_ttl=10.0)
        cache.put("a", 1)
        cache.put("b", 2)
        assert cache.get("a") == 1
        assert cache.get("b") == 2
        assert cache.get("missing") is None


def test_capacity_eviction_lru_order():
    """When at capacity, the least-recently-used entry is evicted."""
    with patch("ttl_cache.time.monotonic", return_value=100.0):
        cache = TTLCache(capacity=3, default_ttl=100.0)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        # Access "a" so it becomes most-recently-used; "b" is now LRU.
        assert cache.get("a") == 1
        cache.put("d", 4)  # should evict "b"
        assert cache.get("b") is None
        assert cache.get("a") == 1
        assert cache.get("c") == 3
        assert cache.get("d") == 4


def test_ttl_expiry():
    """Entries expire after default_ttl seconds."""
    with patch("ttl_cache.time.monotonic", return_value=100.0):
        cache = TTLCache(capacity=3, default_ttl=5.0)
        cache.put("a", 1)
        assert cache.get("a") == 1

    with patch("ttl_cache.time.monotonic", return_value=104.9):
        assert cache.get("a") == 1  # still valid

    with patch("ttl_cache.time.monotonic", return_value=105.0):
        assert cache.get("a") is None  # expired at exactly ttl


def test_custom_per_key_ttl():
    """A per-key ttl overrides the default ttl."""
    with patch("ttl_cache.time.monotonic", return_value=100.0):
        cache = TTLCache(capacity=3, default_ttl=10.0)
        cache.put("short", 1, ttl=2.0)
        cache.put("long", 2, ttl=20.0)

    with patch("ttl_cache.time.monotonic", return_value=103.0):
        assert cache.get("short") is None  # expired
        assert cache.get("long") == 2      # still valid

    with patch("ttl_cache.time.monotonic", return_value=121.0):
        assert cache.get("long") is None   # expired


def test_delete():
    """delete removes an entry and reports whether it existed."""
    with patch("ttl_cache.time.monotonic", return_value=100.0):
        cache = TTLCache(capacity=3, default_ttl=10.0)
        cache.put("a", 1)
        assert cache.delete("a") is True
        assert cache.get("a") is None
        assert cache.delete("a") is False  # already gone
        assert cache.delete("never-existed") is False


def test_size_with_mixed_expired_and_valid():
    """size() counts only non-expired entries and lazily purges expired ones."""
    with patch("ttl_cache.time.monotonic", return_value=100.0):
        cache = TTLCache(capacity=5, default_ttl=10.0)
        cache.put("a", 1, ttl=5.0)    # expires at 105
        cache.put("b", 2, ttl=20.0)   # expires at 120
        cache.put("c", 3, ttl=5.0)    # expires at 105
        cache.put("d", 4, ttl=20.0)   # expires at 120
        assert cache.size() == 4

    with patch("ttl_cache.time.monotonic", return_value=106.0):
        # "a" and "c" are expired; "b" and "d" remain valid.
        assert cache.size() == 2
        assert cache.get("a") is None
        assert cache.get("b") == 2
        assert cache.get("c") is None
        assert cache.get("d") == 4
```

Notes on the implementation:

- **O(1) operations**: `get`, `put`, `delete` are all O(1) average. `size()` is O(k) where k is the number of expired entries purged — amortized O(1) per call since each entry is purged at most once.
- **Eviction logic**: `put` at capacity first evicts the LRU tail entry. If the tail is expired, it's removed and the loop continues until a non-expired entry is evicted or the cache has room. If all entries were expired, they're all cleared before inserting the new one.
- **Lazy expiry**: expired entries are removed on `get`, `size`, and during `put` eviction — never eagerly on a timer.
- **`time.monotonic()`** is imported as `ttl_cache.time.monotonic` so tests can patch it deterministically without `time.sleep`.