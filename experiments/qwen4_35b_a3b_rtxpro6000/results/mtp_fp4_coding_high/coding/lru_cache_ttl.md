## `ttl_cache.py`

```python
"""LRU cache with time-based (TTL) expiration.

Internal layout
---------------
* ``_map``         : ``dict[str, _Node]``  -> O(1) key lookup.
* A hand-rolled doubly-linked list with sentinel ``_head`` / ``_tail`` nodes
  -> O(1) "move to front" and O(1) removal from either end.  The most
  recently used entry sits right after ``_head``; the least recently used
  entry sits right before ``_tail``.
* ``_expiry_heap`` : min-heap of ``(expires_at, key)`` pairs, used *only* by
  :meth:`TTLCache.size` so the live-entry count can be computed without
  walking the whole list.

Expired entries are removed lazily: they are dropped when touched
(``get`` / ``put``), when they block an insertion, or when :meth:`size` runs.
Not thread-safe.
"""

from __future__ import annotations

import heapq
import time
from typing import Any, Optional


class _Node:
    """A single cache entry that is also a node in the doubly-linked LRU list."""

    __slots__ = ("key", "value", "expires_at", "prev", "next")

    def __init__(self, key: str, value: Any, expires_at: float) -> None:
        """Bind *key*/*value* to an absolute monotonic deadline *expires_at*."""
        self.key: str = key
        self.value: Any = value
        self.expires_at: float = expires_at
        self.prev: Optional["_Node"] = None
        self.next: Optional["_Node"] = None

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"_Node(key={self.key!r}, value={self.value!r}, expires_at={self.expires_at!r})"


class TTLCache:
    """Least-recently-used cache whose entries expire after a TTL."""

    def __init__(self, capacity: int, default_ttl: float) -> None:
        """Create a cache holding at most *capacity* entries.

        Args:
            capacity: Maximum number of entries retained. Must be >= 1.
            default_ttl: Default lifetime in seconds; must be > 0.
        """
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if default_ttl <= 0:
            raise ValueError("default_ttl must be > 0")

        self.capacity: int = capacity
        self.default_ttl: float = default_ttl

        self._map: dict[str, _Node] = {}
        self._head = _Node("", None, float("inf"))  # sentinel: MRU side
        self._tail = _Node("", None, float("inf"))  # sentinel: LRU side
        self._head.next = self._tail
        self._tail.prev = self._head
        self._expiry_heap: list[tuple[float, str]] = []

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def get(self, key: str) -> Optional[Any]:
        """Return the value for *key*, or ``None`` if absent or expired.

        A live hit promotes *key* to most-recently-used; an expired entry is
        purged and reported as a miss.  O(1) average.
        """
        node = self._map.get(key)
        if node is None:
            return None

        if node.expires_at <= time.monotonic():
            self._remove(node)
            return None

        self._unlink(node)
        self._push_front(node)
        return node.value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Insert or update *key*, refreshing its recency.

        Args:
            key: Cache key.
            value: Value to store.
            ttl: Lifetime in seconds for this entry; overrides ``default_ttl``
                when given.  A non-positive ttl means "already expired".

        If the cache is full, the least-recently-used *live* entry is evicted;
        if every entry has expired, they are all cleared first.  O(1) average
        (plus one heap push, see the module notes).
        """
        if ttl is not None and ttl < 0:
            raise ValueError("ttl must be >= 0")

        now = time.monotonic()
        expires_at = now + (self.default_ttl if ttl is None else ttl)

        existing = self._map.get(key)
        if existing is not None:
            existing.value = value
            existing.expires_at = expires_at
            self._unlink(existing)
            self._push_front(existing)
        else:
            if len(self._map) >= self.capacity:
                self._make_room(now)
            node = _Node(key, value, expires_at)
            self._map[key] = node
            self._push_front(node)

        heapq.heappush(self._expiry_heap, (expires_at, key))

    def delete(self, key: str) -> bool:
        """Remove *key*; return ``True`` if it was present, else ``False``.

        O(1) average.
        """
        node = self._map.pop(key, None)
        if node is None:
            return False
        self._unlink(node)
        return True

    def size(self) -> int:
        """Return the number of entries that have not expired yet.

        Expired entries are purged here (and on access) instead of by a
        background thread.  Amortised O(log n): each entry is pushed onto the
        expiry heap once and popped at most once.
        """
        now = time.monotonic()
        heap = self._expiry_heap
        while heap:
            expires_at, key = heap[0]
            node = self._map.get(key)
            if node is None or node.expires_at != expires_at:
                heapq.heappop(heap)  # stale record from an earlier put/delete
                continue
            if expires_at > now:
                break  # min-heap: nothing with an earlier deadline remains
            heapq.heappop(heap)
            self._remove(node)
        return len(self._map)

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _unlink(self, node: _Node) -> None:
        """Detach *node* from the linked list in O(1)."""
        prev, nxt = node.prev, node.next
        if prev is not None and nxt is not None:
            prev.next = nxt
            nxt.prev = prev
        node.prev = None
        node.next = None

    def _push_front(self, node: _Node) -> None:
        """Insert *node* at the MRU end, just after the head sentinel."""
        first = self._head.next
        node.prev = self._head
        node.next = first
        if first is not None:
            first.prev = node
        self._head.next = node

    def _remove(self, node: _Node) -> None:
        """Drop *node* from both the linked list and the hash map."""
        self._unlink(node)
        if self._map.get(node.key) is node:  # guard against stale references
            del self._map[node.key]

    def _make_room(self, now: float) -> None:
        """Free one slot before inserting a brand-new key.

        Purges expired entries walking in from the LRU end; if that empties
        the cache (everything expired) no live entry is evicted, otherwise the
        least-recently-used live entry is dropped.
        """
        node = self._tail.prev
        while node is not None and node is not self._head:
            if node.expires_at > now:
                break  # reached a live entry
            previous = node.prev
            self._remove(node)
            node = previous

        if len(self._map) >= self.capacity:
            lru = self._tail.prev
            if lru is not None and lru is not self._head:
                self._remove(lru)
```

## `test_ttl_cache.py`

```python
"""Tests for TTLCache.

All time is controlled by patching ``time.monotonic`` with a hand-rolled
fake clock, so the suite is deterministic and never calls ``time.sleep``.
"""

from __future__ import annotations

from typing import Iterator
from unittest.mock import patch

import pytest

from ttl_cache import TTLCache

T0 = 1_000.0  # arbitrary monotonic starting point


class FakeClock:
    """Deterministic, manually advanced stand-in for ``time.monotonic``."""

    def __init__(self, start: float = T0) -> None:
        self.now: float = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        """Jump the clock forward by *seconds*."""
        self.now += seconds


@pytest.fixture
def clock() -> Iterator[FakeClock]:
    """Patch ``time.monotonic`` for the duration of a test."""
    fake = FakeClock()
    with patch("time.monotonic", new=fake):
        yield fake


def test_put_and_get_basic(clock: FakeClock) -> None:
    """put() stores values, get() reads them back, misses return None."""
    cache = TTLCache(capacity=3, default_ttl=10.0)

    assert cache.get("missing") is None

    cache.put("a", 1)
    cache.put("b", {"nested": True})

    assert cache.get("a") == 1
    assert cache.get("b") == {"nested": True}

    cache.put("a", 2)  # update in place, no eviction
    assert cache.get("a") == 2
    assert cache.size() == 2


def test_capacity_evicts_least_recently_used(clock: FakeClock) -> None:
    """Overflow evicts the LRU entry; a get() refreshes recency."""
    cache = TTLCache(capacity=2, default_ttl=100.0)

    cache.put("a", 1)
    cache.put("b", 2)  # order MRU -> LRU: b, a

    assert cache.get("a") == 1  # touching "a" makes it MRU: a, b

    cache.put("c", 3)  # over capacity -> evict LRU ("b")

    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    assert cache.size() == 2


def test_entries_expire_after_ttl(clock: FakeClock) -> None:
    """An entry is readable before its TTL elapses and gone after."""
    cache = TTLCache(capacity=3, default_ttl=10.0)
    cache.put("a", 1)

    clock.advance(9.0)
    assert cache.get("a") == 1

    clock.advance(2.0)  # t = T0 + 11 > TTL of 10s
    assert cache.get("a") is None
    assert cache.size() == 0

    cache.put("a", 2)  # the key is reusable after expiry
    assert cache.get("a") == 2


def test_custom_ttl_overrides_default(clock: FakeClock) -> None:
    """A per-key ttl wins over default_ttl."""
    cache = TTLCache(capacity=3, default_ttl=10.0)
    cache.put("short", 1, ttl=2.0)
    cache.put("long", 2)

    clock.advance(3.0)
    assert cache.get("short") is None
    assert cache.get("long") == 2

    clock.advance(8.0)  # t = T0 + 11
    assert cache.get("long") is None


def test_delete(clock: FakeClock) -> None:
    """delete() reports presence, removes the entry, and frees the slot."""
    cache = TTLCache(capacity=3, default_ttl=10.0)
    cache.put("a", 1)
    cache.put("b", 2)

    assert cache.delete("a") is True
    assert cache.get("a") is None
    assert cache.delete("a") is False  # already gone
    assert cache.delete("nope") is False

    assert cache.get("b") == 2
    assert cache.size() == 1

    cache.put("c", 3)
    cache.put("d", 4)  # slot freed by delete, so nothing is evicted
    assert cache.get("b") == 2
    assert cache.get("c") == 3
    assert cache.get("d") == 4
    assert cache.size() == 3


def test_size_reports_only_unexpired_entries(clock: FakeClock) -> None:
    """size() counts live entries only and lazily purges dead ones."""
    cache = TTLCache(capacity=2, default_ttl=10.0)
    cache.put("a", 1)  # expires at T0 + 10
    cache.put("b", 2, ttl=3.0)  # expires at T0 + 3
    assert cache.size() == 2

    clock.advance(5.0)  # T0 + 5: "b" expired, "a" still live
    assert cache.size() == 1
    assert cache.get("b") is None  # expired entries are purged on access

    clock.advance(6.0)  # T0 + 11: "a" has expired too
    assert cache.size() == 0

    # A cache whose entries are all expired is cleared before a new insert.
    stale = TTLCache(capacity=2, default_ttl=5.0)
    stale.put("x", 1)
    stale.put("y", 2)
    clock.advance(10.0)  # T0 + 21: both "x" and "y" are long dead
    stale.put("z", 3)

    assert stale.size() == 1
    assert stale.get("x") is None
    assert stale.get("y") is None
    assert stale.get("z") == 3
```

Run with `pytest -q`.

## Design notes

**Complexity.** `get`, `put`, and `delete` are O(1) average: one dict lookup plus a constant number of pointer swaps. `size()` is amortised O(log n) rather than O(1) — an exact "count of non-expired entries" cannot be O(1) without an expiry index, because entries expire silently. The min-heap of `(expires_at, key)` provides that index: each entry is pushed once per `put` and popped at most once, and stale records (from updates/deletes) are discarded on sight.

If you'd rather have strict O(1) on every operation, delete the three `heapq` touches and make `size()` return `len(self._map)` — that's O(1) but counts not-yet-purged expired entries.

**Eviction policy.** `_make_room` walks in from the LRU end and drops expired nodes until it hits a live one. That satisfies both clauses of the spec: if everything is expired the whole cache is cleared (no live entry is sacrificed), otherwise the LRU *live* entry is evicted. Expired entries sitting deeper in the list are left for lazy cleanup rather than paying an O(n) scan.

**Time source.** `time.monotonic()` is called through the module attribute, so `patch("time.monotonic", ...)` intercepts it without any injection seam in the class. Expiry uses `expires_at <= now`, so an entry dies exactly at its deadline.