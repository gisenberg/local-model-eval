```python
from __future__ import annotations

import time
from typing import Any, Optional


class _Node:
    """A single cache entry node for the doubly-linked list."""

    __slots__ = ("key", "value", "expires_at", "prev", "next")

    def __init__(
        self,
        key: str,
        value: Any,
        expires_at: float,
        prev: Optional["_Node"] = None,
        next: Optional["_Node"] = None,
    ) -> None:
        self.key = key
        self.value = value
        self.expires_at = expires_at
        self.prev = prev
        self.next = next


class TTLCache:
    """
    LRU cache with per-entry time-based expiration.

    Internally maintains a hash map (dict) from key -> node and a
    doubly-linked list ordering nodes from least-recently-used (head)
    to most-recently-used (tail). All list operations are O(1).
    """

    def __init__(self, capacity: int, default_ttl: float) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if default_ttl <= 0:
            raise ValueError("default_ttl must be positive")
        self._capacity: int = capacity
        self._default_ttl: float = default_ttl
        self._map: dict[str, _Node] = {}
        # Sentinel head/tail nodes to simplify list manipulation.
        self._head: Optional[_Node] = None  # LRU end
        self._tail: Optional[_Node] = None  # MRU end
        self._count: int = 0

    # ------------------------------------------------------------------
    # Internal list helpers
    # ------------------------------------------------------------------
    def _is_expired(self, node: _Node, now: float) -> bool:
        """Return True if node's expiration time has passed."""
        return node.expires_at <= now

    def _unlink(self, node: _Node) -> None:
        """Remove node from the doubly-linked list in O(1)."""
        prev, nxt = node.prev, node.next
        if prev is not None:
            prev.next = nxt
        else:
            self._head = nxt
        if nxt is not None:
            nxt.prev = prev
        else:
            self._tail = prev
        node.prev = node.next = None
        self._count -= 1

    def _append_to_tail(self, node: _Node) -> None:
        """Insert node at MRU (tail) end in O(1)."""
        if self._tail is None:
            self._head = self._tail = node
        else:
            node.prev = self._tail
            self._tail.next = node
            self._tail = node
        self._count += 1

    def _move_to_tail(self, node: _Node) -> None:
        """Promote an existing node to MRU position in O(1)."""
        if node is self._tail:
            return
        # Detach from current position
        prev, nxt = node.prev, node.next
        if prev is not None:
            prev.next = nxt
        else:
            self._head = nxt
        if nxt is not None:
            nxt.prev = prev
        node.prev = self._tail
        node.next = None
        assert self._tail is not None
        self._tail.next = node
        self._tail = node

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get(self, key: str) -> Optional[Any]:
        """
        Return the value for key if present and not expired, else None.

        A successful access promotes the entry to most-recently-used.
        Expired entries are removed lazily on access.
        """
        node = self._map.get(key)
        if node is None:
            return None
        now = time.monotonic()
        if self._is_expired(node, now):
            del self._map[key]
            self._unlink(node)
            return None
        self._move_to_tail(node)
        return node.value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """
        Insert or update a key with the given value.

        Uses `ttl` seconds if provided, otherwise the cache's default_ttl.
        If the cache is at capacity, expired entries are purged first; if
        still full, the least-recently-used non-expired entry is evicted.
        """
        now = time.monotonic()
        effective_ttl = self._default_ttl if ttl is None else ttl
        if effective_ttl <= 0:
            raise ValueError("ttl must be positive")

        existing = self._map.get(key)
        if existing is not None:
            existing.value = value
            existing.expires_at = now + effective_ttl
            self._move_to_tail(existing)
            return

        # Enforce capacity before inserting a new node.
        if self._count >= self._capacity:
            self._make_room(now)

        node = _Node(key=key, value=value, expires_at=now + effective_ttl)
        self._map[key] = node
        self._append_to_tail(node)

    def delete(self, key: str) -> bool:
        """Remove the entry for key; return True if it existed, else False."""
        node = self._map.pop(key, None)
        if node is None:
            return False
        self._unlink(node)
        return True

    def size(self) -> int:
        """
        Return the number of non-expired items currently in the cache.

        Performs a lazy cleanup: expired entries are purged while walking
        from the LRU end (which is bounded by the number of expired items,
        so total work amortizes to O(number of expired entries)).
        """
        now = time.monotonic()
        # Walk the list and drop expired nodes; collect them first to avoid
        # mutating the list while traversing.
        expired: list[_Node] = []
        cur = self._head
        while cur is not None:
            nxt = cur.next
            if self._is_expired(cur, now):
                expired.append(cur)
            cur = nxt
        for node in expired:
            del self._map[node.key]
            self._unlink(node)
        return self._count

    def _make_room(self, now: float) -> None:
        """Ensure space for a new entry. Purge expired nodes, then evict LRU."""
        # First try purging expired entries from the head.
        while self._head is not None and self._is_expired(self._head, now):
            node = self._head
            del self._map[node.key]
            self._unlink(node)
        if self._count >= self._capacity:
            if self._head is None:
                # All were expired; nothing else to do.
                return
            node = self._head
            del self._map[node.key]
            self._unlink(node)

    def __len__(self) -> int:
        """Allow len(cache) as a shorthand for size()."""
        return self.size()
```

### Tests

```python
import time
from unittest.mock import patch

import pytest

from ttl_cache import TTLCache


@pytest.fixture
def clock():
    """Patch time.monotonic in the ttl_cache module. Returns a mutable holder."""
    state = {"now": 100.0}

    def fake_monotonic():
        return state["now"]

    with patch("ttl_cache.time.monotonic", side_effect=fake_monotonic):
        yield state


def test_basic_get_put(clock):
    cache = TTLCache(capacity=3, default_ttl=10.0)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1
    assert cache.get("b") == 2
    assert cache.get("missing") is None
    # update an existing key
    cache.put("a", 100)
    assert cache.get("a") == 100


def test_capacity_eviction_lru_order(clock):
    cache = TTLCache(capacity=2, default_ttl=100.0)
    cache.put("a", 1)          # [a]
    cache.put("b", 2)          # [a, b]  (b is MRU)
    clock["now"] += 1
    assert cache.get("a") == 1  # [b, a]  -> a is now MRU
    cache.put("c", 3)          # evicts LRU "b"; [a, c]
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    assert cache.size() == 2


def test_ttl_expiry(clock):
    cache = TTLCache(capacity=10, default_ttl=5.0)
    cache.put("a", 1)
    clock["now"] += 4.9
    assert cache.get("a") == 1
    clock["now"] += 0.2  # now 5.1s past put; expired
    assert cache.get("a") is None
    assert cache.size() == 0


def test_custom_per_key_ttl(clock):
    cache = TTLCache(capacity=10, default_ttl=5.0)
    cache.put("short", 1, ttl=1.0)
    cache.put("long", 2, ttl=100.0)
    clock["now"] += 2.0
    assert cache.get("short") is None
    assert cache.get("long") == 2
    # default ttl still applies to keys without override
    cache.put("default", 3)
    clock["now"] += 5.5
    assert cache.get("default") is None
    assert cache.get("long") == 2


def test_delete(clock):
    cache = TTLCache(capacity=5, default_ttl=10.0)
    assert cache.delete("nope") is False
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.delete("a") is True
    assert cache.get("a") is None
    assert cache.delete("a") is False  # already gone
    assert cache.get("b") == 2
    assert cache.size() == 1


def test_size_with_mixed_expired_and_valid(clock):
    cache = TTLCache(capacity=10, default_ttl=5.0)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3, ttl=1.0)
    cache.put("d", 4, ttl=100.0)
    # Advance past the short TTL but not the defaults.
    clock["now"] += 3.0
    assert cache.size() == 3   # c expired; a, b, d valid
    # Advance further so a, b expire too.
    clock["now"] += 3.0
    assert cache.size() == 1   # only d remains
```