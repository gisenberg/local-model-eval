I'll implement the cache as a doubly-linked list with sentinel nodes (head = MRU side, tail = LRU side) plus a `dict` for O(1) key→node lookup.

```python
# ttl_cache.py
"""TTL-aware LRU cache backed by a doubly-linked list and hash map."""

import time
from typing import Any, Dict, Optional


class _Node:
    """Doubly-linked list node holding one cache entry."""

    __slots__ = ("key", "value", "expiry", "prev", "next")

    def __init__(self, key: str, value: Any, expiry: float) -> None:
        self.key: str = key
        self.value: Any = value
        self.expiry: float = expiry
        self.prev: Optional["_Node"] = None
        self.next: Optional["_Node"] = None


class TTLCache:
    """LRU cache with per-entry TTL expiration.

    Internally uses a doubly-linked list (MRU at head, LRU at tail) and a
    dict mapping key -> node for O(1) average lookups.
    """

    def __init__(self, capacity: int, default_ttl: float) -> None:
        """Initialize cache with max item capacity and default TTL in seconds.

        :param capacity: Maximum number of entries the cache may hold.
        :param default_ttl: Default seconds-until-expiry used when
            ``put`` is called without an explicit ``ttl``.
        """
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if default_ttl <= 0:
            raise ValueError("default_ttl must be positive")

        self.capacity: int = capacity
        self.default_ttl: float = default_ttl
        self._map: Dict[str, _Node] = {}

        # Sentinel nodes: _head.next is MRU, _tail.prev is LRU.
        self._head: _Node = _Node("", None, 0.0)
        self._tail: _Node = _Node("", None, 0.0)
        self._head.next = self._tail
        self._tail.prev = self._head

        self._count: int = 0

    # ------------------------------------------------------------------
    # Internal linked-list helpers
    # ------------------------------------------------------------------
    def _add_front(self, node: _Node) -> None:
        """Insert ``node`` just after the head sentinel (MRU position)."""
        node.prev = self._head
        node.next = self._head.next
        self._head.next.prev = node
        self._head.next = node
        self._count += 1

    def _remove_node(self, node: _Node) -> None:
        """Unlink ``node`` from the doubly-linked list."""
        node.prev.next = node.next
        node.next.prev = node.prev
        node.prev = None
        node.next = None
        self._count -= 1

    def _move_to_front(self, node: _Node) -> None:
        """Promote an existing node to the MRU position."""
        self._remove_node(node)
        self._add_front(node)

    @staticmethod
    def _is_expired(node: _Node, now: float) -> bool:
        """Return True when the node's expiry time has been reached."""
        return now >= node.expiry

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get(self, key: str) -> Optional[Any]:
        """Return the cached value for ``key`` if present and unexpired.

        Returns ``None`` if the key is absent or its TTL has elapsed (in
        which case the entry is removed lazily). A successful lookup
        promotes the key to the most-recently-used position.
        """
        node = self._map.get(key)
        if node is None:
            return None

        now = time.monotonic()
        if self._is_expired(node, now):
            del self._map[key]
            self._remove_node(node)
            return None

        self._move_to_front(node)
        return node.value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Insert or update a key/value pair, optionally with custom TTL.

        If the cache is at capacity, expired entries at the LRU end are
        removed first. If space is still needed, the LRU non-expired entry
        is evicted. If every entry has expired, they are all cleared before
        the new entry is inserted.
        """
        now = time.monotonic()
        effective_ttl = self.default_ttl if ttl is None else ttl
        expiry = now + effective_ttl

        existing = self._map.get(key)
        if existing is not None:
            if self._is_expired(existing, now):
                # Drop the stale entry, then fall through to insert fresh.
                del self._map[key]
                self._remove_node(existing)
            else:
                existing.value = value
                existing.expiry = expiry
                self._move_to_front(existing)
                return

        # Make room if at capacity.
        if self._count >= self.capacity:
            # First purge expired nodes starting from the LRU end.
            node = self._tail.prev
            while node is not self._head and self._is_expired(node, now):
                prev_node = node.prev
                del self._map[node.key]
                self._remove_node(node)
                node = prev_node

            # If still full, evict the LRU non-expired node.
            if self._count >= self.capacity:
                lru = self._tail.prev
                if lru is not self._head:
                    del self._map[lru.key]
                    self._remove_node(lru)

        new_node = _Node(key, value, expiry)
        self._map[key] = new_node
        self._add_front(new_node)

    def delete(self, key: str) -> bool:
        """Remove ``key`` from the cache. Return True if it was present."""
        node = self._map.get(key)
        if node is None:
            return False
        del self._map[key]
        self._remove_node(node)
        return True

    def size(self) -> int:
        """Return the number of non-expired entries.

        Expired entries encountered during the scan are removed lazily;
        each stale node is purged at most once so the cost is amortized
        O(1) across operations.
        """
        now = time.monotonic()
        node = self._head.next
        while node is not self._tail:
            next_node = node.next  # capture before possible removal
            if self._is_expired(node, now):
                del self._map[node.key]
                self._remove_node(node)
            node = next_node
        return self._count
```

```python
# test_ttl_cache.py
"""Pytest tests for TTLCache with mocked time.monotonic."""

from unittest.mock import patch

import pytest

from ttl_cache import TTLCache


class FakeClock:
    """Callable mimicking time.monotonic with manual advancement."""

    def __init__(self, start: float = 1000.0) -> None:
        self._now: float = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


def test_basic_get_put() -> None:
    """PUT then GET returns the stored value; missing keys return None."""
    clock = FakeClock()
    with patch("time.monotonic", new=clock):
        cache = TTLCache(capacity=3, default_ttl=10)
        cache.put("a", 1)
        cache.put("b", "hello")
        assert cache.get("a") == 1
        assert cache.get("b") == "hello"
        assert cache.get("missing") is None


def test_capacity_eviction_lru() -> None:
    """At capacity, the least-recently-used valid entry is evicted."""
    clock = FakeClock()
    with patch("time.monotonic", new=clock):
        cache = TTLCache(capacity=2, default_ttl=100)
        cache.put("a", 1)
        cache.put("b", 2)
        # Touching "a" makes it MRU; "b" becomes the LRU victim.
        assert cache.get("a") == 1
        cache.put("c", 3)
        assert cache.get("b") is None
        assert cache.get("a") == 1
        assert cache.get("c") == 3


def test_ttl_expiry() -> None:
    """Entries expire once default_ttl elapses."""
   