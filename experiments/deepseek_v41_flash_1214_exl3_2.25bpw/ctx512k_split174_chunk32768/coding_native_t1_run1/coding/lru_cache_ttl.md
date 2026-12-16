Implementation (save as `ttl_cache.py`):

```python
from __future__ import annotations

import time
from typing import Any, Dict, Optional


class _Node:
    """Doubly-linked list node for a cache entry."""

    __slots__ = ("key", "value", "expires_at", "prev", "next")

    def __init__(
        self,
        key: str = "",
        value: Any = None,
        expires_at: float = 0.0,
    ) -> None:
        self.key: str = key
        self.value: Any = value
        self.expires_at: float = expires_at
        self.prev: Optional[_Node] = None
        self.next: Optional[_Node] = None


class TTLCache:
    """LRU cache with per-entry time-based expiration."""

    def __init__(self, capacity: int, default_ttl: float) -> None:
        """Initialize cache with maximum capacity and default TTL in seconds."""
        self._capacity: int = capacity
        self._default_ttl: float = default_ttl
        self._map: Dict[str, _Node] = {}

        # Sentinel nodes for the doubly-linked list.
        # Head side = most-recently-used, tail side = least-recently-used.
        self._head: _Node = _Node()
        self._tail: _Node = _Node()
        self._head.next = self._tail
        self._tail.prev = self._head

    def _add_to_front(self, node: _Node) -> None:
        """Insert a node at the most-recently-used end of the list."""
        first = self._head.next
        node.prev = self._head
        node.next = first
        if first is not None:
            first.prev = node
        self._head.next = node

    def _unlink(self, node: _Node) -> None:
        """Detach a node from the doubly-linked list."""
        prev_node = node.prev
        next_node = node.next
        if prev_node is not None:
            prev_node.next = next_node
        if next_node is not None:
            next_node.prev = prev_node
        node.prev = None
        node.next = None

    def _remove_node(self, node: _Node) -> None:
        """Unlink a node and remove it from the hash map."""
        self._unlink(node)
        self._map.pop(node.key, None)

    def _move_to_front(self, node: _Node) -> None:
        """Move an existing node to the most-recently-used position."""
        self._unlink(node)
        self._add_to_front(node)

    def _evict_if_needed(self, now: float) -> None:
        """Evict LRU non-expired item when full, purging expired LRU nodes first."""
        if len(self._map) < self._capacity:
            return

        node = self._tail.prev
        while node is not None and node is not self._head:
            prev_node = node.prev
            if now >= node.expires_at:
                self._remove_node(node)
                node = prev_node
            else:
                self._remove_node(node)
                break

    def get(self, key: str) -> Optional[Any]:
        """Return value if key exists and is unexpired, else None; mark MRU."""
        node = self._map.get(key)
        if node is None:
            return None

        now = time.monotonic()
        if now >= node.expires_at:
            self._remove_node(node)
            return None

        self._move_to_front(node)
        return node.value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Insert or update a key, optionally overriding default TTL in seconds."""
        if self._capacity <= 0:
            return

        now = time.monotonic()
        effective_ttl = self._default_ttl if ttl is None else ttl
        expires_at = now + effective_ttl

        node = self._map.get(key)
        if node is not None:
            node.value = value
            node.expires_at = expires_at
            self._move_to_front(node)
            return

        if len(self._map) >= self._capacity:
            self._evict_if_needed(now)

        new_node = _Node(key, value, expires_at)
        self._add_to_front(new_node)
        self._map[key] = new_node

    def delete(self, key: str) -> bool:
        """Remove key if present; return True if it existed."""
        node = self._map.get(key)
        if node is None:
            return False

        self._remove_node(node)
        return True

    def size(self) -> int:
        """Return count of non-expired items, lazily removing expired nodes."""
        now = time.monotonic()
        count = 0
        node = self._head.next

        while node is not None and node is not self._tail:
            next_node = node.next
            if now >= node.expires_at:
                self._remove_node(node)
            else:
                count += 1
            node = next_node

        return count
```

Tests (save as `test_ttl_cache.py`):

```python
from unittest.mock import patch

from ttl_cache import TTLCache


def test_basic_get_and_put() -> None:
    with patch("time.monotonic", return_value=100.0) as mock_time:
        cache = TTLCache(capacity=3, default_ttl=10.0)

        cache.put("a", 42)
        assert cache.get("a") == 42
        assert cache.get("missing") is None

        mock_time.return_value = 105.0
        assert cache.get("a") == 42


def test_capacity_eviction_lru_order() -> None:
    with patch("time.monotonic", return_value=0.0):
        cache = TTLCache(capacity=2, default_ttl=100.0)

        cache.put("a", 1)
        cache.put("b", 2)

        # Access "a" so "b" becomes least-recently-used.
        assert cache.get("a") == 1

        cache.put("c", 3)
        assert cache.get("a") == 1
        assert cache.get("b") is None
        assert cache.get("c") == 3

        # Without access, insertion order determines LRU eviction.
        cache2 = TTLCache(capacity=2, default_ttl=100.0)
        cache2.put("x", 1)
        cache2.put("y", 2)
        cache2.put("z", 3)

        assert cache2.get("x") is None
        assert cache2.get("y") == 2