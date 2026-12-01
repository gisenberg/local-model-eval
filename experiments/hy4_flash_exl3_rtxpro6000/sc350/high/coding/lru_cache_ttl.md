A strict O(1) guarantee for exact `size()` with arbitrary float TTLs is not possible without quantized/bucketed TTLs. The implementation below uses lazy cleanup: `get`, `delete`, and normal `put` paths are O(1); `size()` and some eviction cleanup may scan expired nodes.

### `ttl_cache.py`

```python
from __future__ import annotations

import time
from typing import Any, Dict, Optional


class _Node:
    """A node in TTLCache's doubly-linked LRU list."""

    __slots__ = ("key", "value", "expires_at", "prev", "next")

    def __init__(self, key: str, value: Any, expires_at: float) -> None:
        """Initialize a node with key, value, and absolute expiry time."""
        self.key: str = key
        self.value: Any = value
        self.expires_at: float = expires_at
        self.prev: Optional[_Node] = None
        self.next: Optional[_Node] = None


class TTLCache:
    """An LRU cache with time-to-live expiration."""

    def __init__(self, capacity: int, default_ttl: float) -> None:
        """Create a cache with the given capacity and default TTL in seconds."""
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if default_ttl < 0:
            raise ValueError("default_ttl must be non-negative")

        self.capacity: int = capacity
        self.default_ttl: float = default_ttl
        self._items: Dict[str, _Node] = {}

        self._head: _Node = _Node("", None, float("inf"))
        self._tail: _Node = _Node("", None, float("inf"))
        self._head.next = self._tail
        self._tail.prev = self._head

    def get(self, key: str) -> Optional[Any]:
        """Return the live value for key and mark it MRU, or None if absent/expired."""
        now: float = time.monotonic()
        node: Optional[_Node] = self._items.get(key)

        if node is None:
            return None

        if self._is_expired(node, now):
            self._remove(node)
            return None

        self._touch(node)
        return node.value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Insert or update key, using ttl as a per-key override when provided."""
        now: float = time.monotonic()
        ttl_value: float = self.default_ttl if ttl is None else ttl

        if ttl_value < 0:
            raise ValueError("ttl must be non-negative")

        expires_at: float = now + ttl_value
        node: Optional[_Node] = self._items.get(key)

        if node is not None:
            if self._is_expired(node, now):
                self._remove(node)
            else:
                node.value = value
                node.expires_at = expires_at
                self._touch(node)
                return

        if len(self._items) >= self.capacity:
            self._evict_lru_non_expired(now)

        new_node: _Node = _Node(key, value, expires_at)
        self._items[key] = new_node
        self._add_front(new_node)

    def delete(self, key: str) -> bool:
        """Remove key if it is present and live; return True when removed."""
        now: float = time.monotonic()
        node: Optional[_Node] = self._items.get(key)

        if node is None:
            return False

        if self._is_expired(node, now):
            self._remove(node)
            return False

        self._remove(node)
        return True

    def size(self) -> int:
        """Return the number of live items, lazily removing expired ones first."""
        now: float = time.monotonic()
        self._purge_expired(now)
        return len(self._items)

    def _is_expired(self, node: _Node, now: float) -> bool:
        """Return True if node's expiry time has been reached."""
        return node.expires_at <= now

    def _detach(self, node: _Node) -> None:
        """Unlink node from the LRU list without removing it from the map."""
        prev_node: Optional[_Node] = node.prev
        next_node: Optional[_Node] = node.next

        if prev_node is not None:
            prev_node.next = next_node
        if next_node is not None:
            next_node.prev = prev_node

        node.prev = None
        node.next = None

    def _add_front(self, node: _Node) -> None:
        """Add node to the MRU end of the LRU list."""
        first: _Node = self._head.next if self._head.next is not None else self._tail

        node.prev = self._head
        node.next = first
        self._head.next = node
        first.prev = node

    def _touch(self, node: _Node) -> None:
        """Move node to the MRU end of the LRU list."""
        self._detach(node)
        self._add_front(node)

    def _remove(self, node: _Node) -> None:
        """Remove node from both the LRU list and the hash map."""
        self._detach(node)
        self._items.pop(node.key, None)

    def _evict_lru_non_expired(self, now: float) -> bool:
        """Remove expired LRU nodes and one live LRU node; return True if live node evicted."""
        while True:
            node: Optional[_Node] = self._tail.prev

            if node is None or node is self._head:
                return False

            if self._is_expired(node, now):
                self._remove(node)
                continue

            self._remove(node)
            return True

    def _purge_expired(self, now: float) -> None:
        """Remove all expired nodes from the cache."""
        current: Optional[_Node] = self._head.next

        while current is not None and current is not self._tail:
            next_node: Optional[_Node] = current.next

            if self._is_expired(current, now):
                self._remove(current)

            current = next_node
```

### `test_ttl_cache.py`

```python
from unittest.mock import patch

from ttl_cache import TTLCache


def test_basic_get_put() -> None:
    clock: list[float] = [0.0]

    with patch("ttl_cache.time.monotonic", side_effect=lambda: clock[0]):
        cache: TTLCache = TTLCache(capacity=2, default_ttl=60.0)

        assert cache.get("a") is None

        cache.put("a", 1)
        assert cache.get("a") == 1

        cache.put("a", 2)
        assert cache.get("a") == 2


def test_capacity_eviction_lru_order() -> None:
    clock: list[float] = [0.0]

    with patch("ttl_cache.time.monotonic", side_effect=lambda: clock[0]):
        cache: TTLCache = TTLCache(capacity=2, default_ttl=60.0)

        cache.put("a", "A")
        cache.put("b", "B")

        # Make "a" most recently used, so "b" becomes LRU.
        assert cache.get("a") == "A"

        cache.put("c", "C")

        assert cache.get("b") is None
        assert cache.get("a") == "A"
        assert cache.get("c") == "C"


def test_ttl_expiry() -> None:
    clock: list[float] = [0.0]

    with patch("ttl_cache.time.monotonic", side_effect=lambda: clock[0]):
        cache: TTLCache = TTLCache(capacity=2, default_ttl=10.0)

        cache.put("a", "A")
        assert cache.get("a") == "A"

        clock[0] = 10.0

        assert cache.get("a") is None
        assert cache.size() == 0


def test_custom_per_key_ttl() -> None:
    clock: list[float] = [0.0]

    with patch("ttl_cache.time.monotonic", side_effect=lambda: clock[0]):
        cache: TTLCache = TTLCache(capacity=2, default_ttl=100.0)

        cache.put("short", "S", ttl=5.0)
        cache.put("long", "L")

        clock[0] = 4.999
        assert cache.get("short") == "S"

        clock[0] = 5.0
        assert cache.get("short") is None
        assert cache.get("long") == "L"


def test_delete() -> None:
    clock: list[float] = [0.0]

    with patch("ttl_cache.time.monotonic", side_effect=lambda: clock[0]):
        cache: TTLCache = TTLCache(capacity=2, default_ttl=60.0)

        cache.put("a", "A")

        assert cache.delete("a") is True
        assert cache.get("a") is None
        assert cache.delete("a") is False


def test_size_with_mixed_expired_and_valid_items() -> None:
    clock: list[float] = [0.0]

    with patch("ttl_cache.time.monotonic", side_effect=lambda: clock[0]):
        cache: TTLCache = TTLCache(capacity=5, default_ttl=10.0)

        cache.put("a", "A")
        cache.put("b", "B")

        clock[0] = 5.0
        cache.put("c", "C", ttl=2.0)

        assert cache.size() == 3

        clock[0] = 8.0

        assert cache.size() == 2
        assert cache.get("a") == "A"
        assert cache.get("b") == "B"
        assert cache.get("c") is None
```

Run with:

```bash
pytest
```