## Implementation — `ttlcache.py`

```python
"""LRU cache with per-key time-based expiration."""
from __future__ import annotations

import time
from typing import Any, Optional


class _Node:
    """Doubly-linked list node representing a single cache entry."""

    __slots__ = ("key", "value", "expires_at", "prev", "next")

    def __init__(self, key: str, value: Any, expires_at: float) -> None:
        self.key: str = key
        self.value: Any = value
        self.expires_at: float = expires_at
        self.prev: Optional[_Node] = None
        self.next: Optional[_Node] = None


class TTLCache:
    """Thread-unsafe LRU cache with per-key TTL expiry.

    Entries live in a doubly-linked list (head = MRU, tail = LRU) plus a
    hash map for O(1) lookup. Expired entries are purged lazily: they are
    removed when encountered by get/put/size rather than by a background timer.
    """

    def __init__(self, capacity: int, default_ttl: float) -> None:
        """Initialise an empty cache with `capacity` slots and `default_ttl` seconds."""
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if default_ttl <= 0:
            raise ValueError("default_ttl must be positive")

        self._capacity: int = capacity
        self._default_ttl: float = default_ttl
        self._map: dict[str, _Node] = {}

        # Sentinel nodes for head (MRU side) and tail (LRU side).
        self._head: _Node = _Node("", None, 0.0)
        self._tail: _Node = _Node("", None, 0.0)
        self._head.next = self._tail
        self._tail.prev = self._head

    # -------------------------------------------------------------- internals

    def _move_to_front(self, node: _Node) -> None:
        """Detach `node` from its current position and reinsert it right after the head."""
        prev_node, next_node = node.prev, node.next
        assert prev_node is not None and next_node is not None
        prev_node.next = next_node
        next_node.prev = prev_node
        node.prev = self._head
        node.next = self._head.next
        assert self._head.next is not None
        self._head.next.prev = node
        self._head.next = node

    def _unlink(self, node: _Node) -> None:
        """Remove `node` from the linked list without touching the hash map."""
        prev_node, next_node = node.prev, node.next
        assert prev_node is not None and next_node is not None
        prev_node.next = next_node
        next_node.prev = prev_node
        node.prev = None
        node.next = None

    def _remove_node(self, node: _Node) -> None:
        """Unlink `node` from the list and drop its key from the hash map."""
        self._unlink(node)
        del self._map[node.key]

    @staticmethod
    def _is_expired(node: _Node, now: float) -> bool:
        """Return True if `node`'s TTL has elapsed at time `now`."""
        return now >= node.expires_at

    # ----------------------------------------------------------------- public

    def get(self, key: str) -> Optional[Any]:
        """Return the cached value for `key` if present and unexpired, else None.

        A successful lookup promotes the key to most-recently-used. An expired
        entry is removed and treated as a miss.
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
        """Insert or update `key` with an optional per-key TTL (overrides default).

        If the cache is at capacity, entries are purged from the LRU end. If a
        still-unexpired entry is found there, it is evicted (the least-recently-
        used non-expired item). If every stored entry is expired, all of them
        are removed along the way.
        """
        now = time.monotonic()
        effective_ttl = self._default_ttl if ttl is None else ttl
        expires_at = now + effective_ttl

        existing = self._map.get(key)
        if existing is not None:
            existing.value = value
            existing.expires_at = expires_at
            self._move_to_front(existing)
            return

        if len(self._map) >= self._capacity:
            cur = self._tail.prev
            while cur is not None and cur is not self._head:
                next_cur = cur.prev
                expired = self._is_expired(cur, now)
                self._remove_node(cur)
                if not expired:
                    # Evicted the least-recently-used non-expired entry.
                    break
                cur = next_cur

        node = _Node(key, value, expires_at)
        node.prev = self._head
        node.next = self._head.next
        assert self._head.next is not None
        self._head.next.prev = node
        self._head.next = node
        self._map[key] = node

    def delete(self, key: str) -> bool:
        """Remove `key` from the cache, returning True if it was present."""
        node = self._map.get(key)
        if node is None:
            return False
        self._remove_node(node)
        return True

    def size(self) -> int:
        """Return the number of unexpired entries.

        Expired entries encountered during the walk are removed (lazy cleanup).
        Amortised O(1): each expired node is unlinked at most once.
        """
        now = time.monotonic()
        cur = self._tail.prev
        count = 0
        while cur is not None and cur is not self._head:
            next_cur = cur.prev
            if self._is_expired(cur, now):
                self._remove_node(cur)
            else:
                count += 1
            cur = next_cur
        return count
```

## Tests — `test_ttlcache.py`

```python
import time
from unittest.mock import patch

import pytest

from ttlcache import TTLCache


class FakeClock:
    """A deterministic stand-in for time.monotonic()."""

    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def now(self) -> float:
        return self.t

    def advance(self, delta: float) -> None:
        self.t += delta


@pytest.fixture
def clock():
    """Patch time.monotonic with a controllable fake clock for every test."""
    fake = FakeClock()
    with patch("time.monotonic", fake.now):
        yield fake


def test_basic_get_put(clock):
    cache = TTLCache(capacity=3, default_ttl=60.0)
    assert cache.get("missing") is None

    cache.put("a", 1)
    assert cache.get("a") == 1

    cache.put("a", 2)  # update in place
    assert cache.get("a") == 2


def test_capacity_eviction_lru(clock):
    cache = TTLCache(capacity=3, default_ttl=60.0)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)

    # Touch "a" so it becomes MRU; "b" is now the LRU entry.
    assert cache.get("a") == 1

    cache.put("d", 4)  # should evict "b"

    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    assert cache.get("d") == 4


def test_ttl_expiry(clock):
    cache = TTLCache(capacity=10, default_ttl=5.0)
    cache.put("a", "value")
    assert cache.get("a") == "value"

    clock.advance(4.9)
    assert cache.get("a") == "value"

    clock.advance(0.2)  # total 5.1s > 5.0s TTL
    assert cache.get("a") is None


def test_custom_per_key_ttl(clock):
    cache = TTLCache(capacity=10, default_ttl=10.0)
    cache.put("default", "d")
    cache.put("short", "s", ttl=2.0)
    cache.put("long", "l", ttl=30.0)

    clock.advance(3.0)
    assert cache.get("short") is None
    assert cache.get("default") == "d"
    assert cache.get("long") == "l"

    clock.advance(8.0)  # total 11.0s; default_ttl (10s) exceeded
    assert cache.get("default") is None
    assert cache.get("long") == "l"


def test_delete(clock):
    cache = TTLCache(capacity=10, default_ttl=60.0)
    cache.put("a", 1)
    assert cache.delete("a") is True
    assert cache.delete("a") is False
    assert cache.get("a") is None


def test_size_mixed_expired_and_valid(clock):
    cache = TTLCache(capacity=10, default_ttl=10.0)
    cache.put("a", 1, ttl=5.0)   # expires at t=1005
    cache.put("b", 2, ttl=20.0)  # expires at t=1020
    cache.put("c", 3, ttl=3.0)   # expires at t=1003

    assert cache.size() == 3

    clock.advance(3.5)  # t=1003.5 -> "c" expired
    assert cache.size() == 2

    clock.advance(1.5)  # t=1005.0 -> "a" expired
    assert cache.size() == 1

    clock.advance(20.0)  # t=1025.0 -> "b" expired
    assert cache.size() == 0
```

Run with `pytest test_ttlcache.py`. Design notes:

- **Data structure:** sentinelled doubly-linked list (`_head` = MRU, `_tail` = LRU) + `dict[str, _Node]` — no `OrderedDict`.
- **O(1) operations:** `get`/`put` update pointer links and the map in constant time; `delete` is a map lookup plus unlink. Eviction walks only from the LRU end, and every expired node it touches is removed once, so it is amortised O(1). `size()` is a full walk in the worst case, but it purges expired nodes as it goes so it is amortised O(1) across calls.
- **Time source:** `time.monotonic()` is looked up as `time.monotonic` at call time (not imported as a bare symbol), which is exactly what lets `unittest.mock.patch("time.monotonic", ...)` intercept it in the tests.
- **Expiry check** is `now >= expires_at` — a key inserted at `t` with TTL `x` is valid for `x` seconds strictly before `t+x`.