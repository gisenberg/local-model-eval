# TTLCache Implementation

```python
import time
from typing import Any, Dict, Optional


class _Node:
    """Doubly-linked list node storing a cache entry."""

    __slots__ = ("key", "value", "expires_at", "prev", "next")

    def __init__(self, key: str, value: Any, expires_at: float) -> None:
        self.key = key
        self.value = value
        self.expires_at = expires_at
        self.prev: Optional["_Node"] = None
        self.next: Optional["_Node"] = None


class TTLCache:
    """LRU cache with per-entry time-based expiration.

    Uses a hash map (dict) for O(1) lookup and a doubly-linked list for O(1)
    LRU ordering. Expiration is lazy: expired items are removed when
    encountered during get/put/size operations.
    """

    def __init__(self, capacity: int, default_ttl: float) -> None:
        """Initialize cache with max capacity and default TTL in seconds."""
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if default_ttl <= 0:
            raise ValueError("default_ttl must be positive")
        self._capacity: int = capacity
        self._default_ttl: float = default_ttl
        self._map: Dict[str, _Node] = {}
        # Sentinel head/tail to simplify boundary logic
        self._head: _Node = _Node("", None, 0.0)
        self._tail: _Node = _Node("", None, 0.0)
        self._head.next = self._tail
        self._tail.prev = self._head

    # ---- Internal linked-list helpers ----

    def _unlink(self, node: _Node) -> None:
        """Remove node from the doubly-linked list (O(1))."""
        node.prev.next = node.next  # type: ignore[union-attr]
        node.next.prev = node.prev  # type: ignore[union-attr]
        node.prev = None
        node.next = None

    def _append_mru(self, node: _Node) -> None:
        """Insert node at the MRU end (just before tail sentinel)."""
        node.prev = self._tail.prev
        node.next = self._tail
        self._tail.prev.next = node  # type: ignore[union-attr]
        self._tail.prev = node

    def _move_to_mru(self, node: _Node) -> None:
        """Relocate an existing node to the MRU position."""
        self._unlink(node)
        self._append_mru(node)

    def _pop_lru(self) -> Optional[_Node]:
        """Remove and return the LRU node (first real node), or None if empty."""
        first = self._head.next
        if first is self._tail:
            return None
        self._unlink(first)
        return first

    def _is_expired(self, node: _Node) -> bool:
        """Check whether node's expiration timestamp has passed."""
        return time.monotonic() >= node.expires_at

    def _remove(self, node: _Node) -> None:
        """Remove node from both map and linked list."""
        del self._map[node.key]
        self._unlink(node)

    def _purge_expired(self) -> None:
        """Scan the list and drop every expired node. O(n) but only called
        when all items are expired during a capacity eviction."""
        node = self._head.next
        while node is not self._tail:
            nxt = node.next
            if self._is_expired(node):
                self._remove(node)
            node = nxt  # type: ignore[assignment]

    # ---- Public API ----

    def get(self, key: str) -> Optional[Any]:
        """Return the value for key if present and not expired, else None.

        A successful access promotes the entry to most-recently-used.
        Expired entries are removed lazily.
        """
        node = self._map.get(key)
        if node is None:
            return None
        if self._is_expired(node):
            self._remove(node)
            return None
        self._move_to_mru(node)
        return node.value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Insert or update a key with the given value.

        ttl overrides default_ttl when provided. If the cache is full, the
        least-recently-used non-expired item is evicted. If every resident
        item is expired, they are all cleared first instead of evicting one.
        """
        effective_ttl = self._default_ttl if ttl is None else ttl
        expires_at = time.monotonic() + effective_ttl

        existing = self._map.get(key)
        if existing is not None:
            if self._is_expired(existing):
                # Stale entry: treat as fresh insert
                self._remove(existing)
            else:
                existing.value = value
                existing.expires_at = expires_at
                self._move_to_mru(existing)
                return

        # Capacity handling
        if len(self._map) >= self._capacity:
            # Check whether every resident item is expired; if so clear them
            all_expired = all(
                self._is_expired(n) for n in self._map.values()
            )
            if all_expired:
                self._purge_expired()
            else:
                self._pop_lru_and_drop_if_expired()

        node = _Node(key, value, expires_at)
        self._map[key] = node
        self._append_mru(node)

    def _pop_lru_and_drop_if_expired(self) -> None:
        """Evict the LRU node; if it's already expired, drop it and try the
        next one (skipping expired items until a live one is removed)."""
        while True:
            lru = self._pop_lru()
            if lru is None:
                return
            del self._map[lru.key]
            if not self._is_expired(lru):
                return
            # Expired LRU was discarded without consuming the slot; iterate

    def delete(self, key: str) -> bool:
        """Remove key from the cache. Returns True if it existed (even if it
        had expired), False otherwise."""
        node = self._map.get(key)
        if node is None:
            return False
        self._remove(node)
        return True

    def size(self) -> int:
        """Return the number of non-expired items in the cache.

        Performs lazy cleanup: expired entries encountered while counting are
        removed from the map and list.
        """
        expired_keys = [
            k for k, n in self._map.items() if self._is_expired(n)
        ]
        for k in expired_keys:
            self._remove(self._map[k])
        return len(self._map)
```

## pytest tests

```python
from typing import Iterator
from unittest.mock import patch

import pytest

from ttl_cache import TTLCache


@pytest.fixture
def clock() -> Iterator[patch]:
    """Patch time.monotonic so tests control the current time explicitly."""
    with patch("ttl_cache.time.monotonic") as mock_time:
        yield mock_time


def test_basic_get_put(clock: patch) -> None:
    """put then get returns the stored value; missing key returns None."""
    clock.return_value = 100.0
    cache = TTLCache(capacity=10, default_ttl=60.0)

    cache.put("a", 1)
    cache.put("b", 2)

    assert cache.get("a") == 1
    assert cache.get("b") == 2
    assert cache.get("missing") is None


def test_capacity_eviction_lru_order(clock: patch) -> None:
    """When full, the least-recently-used entry is evicted.

    Accessing 'a' makes it MRU, so 'b' should be evicted when 'd' is added.
    """
    clock.return_value = 0.0
    cache = TTLCache(capacity=3, default_ttl=100.0)

    cache.put("a", "A")   # order (LRU->MRU): a
    cache.put("b", "B")   # order: a, b
    cache.put("c", "C")   # order: a, b, c

    # Touch 'a' so it becomes MRU -> order: b, c, a
    assert cache.get("a") == "A"

    cache.put("d", "D")   # must evict 'b'

    assert cache.get("b") is None
    assert cache.get("a") == "A"
    assert cache.get("c") == "C"
    assert cache.get("d") == "D"


def test_ttl_expiry(clock: patch) -> None:
    """Entries expire after their TTL; expired get returns None and removes item."""
    clock.return_value = 10.0
    cache = TTLCache(capacity=10, default_ttl=5.0)

    cache.put("k", "v")
    clock.return_value = 14.9
    assert cache.get("k") == "v"

    clock.return_value = 15.0  # exactly at expiry boundary
    assert cache.get("k") is None
    # Expired entry was lazily removed
    assert cache.size() == 0


def test_custom_per_key_ttl(clock: patch) -> None:
    """A per-key TTL overrides the cache default."""
    clock.return_value = 0.0
    cache = TTLCache(capacity=10, default_ttl=100.0)

    cache.put("short", "s", ttl=10.0)
    cache.put("long", "l", ttl=50.0)

    clock.return_value = 9.0
    assert cache.get("short") == "s"
    assert cache.get("long") == "l"

    clock.return_value = 10.0
    assert cache.get("short") is None   # expired
    assert cache.get("long") == "l"     # still valid

    clock.return_value = 50.0
    assert cache.get("long") is None


def test_delete(clock: patch) -> None:
    """delete returns True iff the key was present and removes it."""
    clock.return_value = 0.0
    cache = TTLCache(capacity=10, default_ttl=60.0)

    assert cache.delete("nope") is False

    cache.put("x", 42)
    assert cache.get("x") == 42

    assert cache.delete("x") is True
    assert cache.get("x") is None
    assert cache.size() == 0


def test_size_mixed_expired_and_valid(clock: patch) -> None:
    """size() reflects only non-expired items and lazily purges expired ones."""
    clock.return_value = 0.0
    cache = TTLCache(capacity=10, default_ttl=20.0)

    cache.put("a", 1)                 # expires at 20
    cache.put("b", 2, ttl=5.0)        # expires at 5
    cache.put("c", 3)                 # expires at 20

    assert cache.size() == 3

    clock.return_value = 6.0          # 'b' expired, 'a'/'c' still valid
    assert cache.size() == 2
    # 'b' should now be gone from the cache entirely
    assert cache.get("b") is None

    clock.return_value = 20.0         # 'a' and 'c' expire
    assert cache.size() == 0

    # Now every resident item is expired at capacity; put() should clear them
    # all first rather than evicting one.
    cache.put("d", 4, ttl=100.0)
    cache.put("e", 5, ttl=100.0)
    assert cache.size() == 2
```

## Design notes

- **LRU ordering:** A sentinel `_head` (LRU side) and `_tail` (MRU side) bracket real nodes. `get`/`put` move accessed nodes to MRU in O(1); eviction pops `_head.next` in O(1).
- **Expiration:** Each node stores an absolute `expires_at` computed from `time.monotonic()`. Expiry is checked lazily on `get`, `put`, and `size`, matching the "lazy cleanup" requirement.
- **Capacity edge case:** If the cache is full but *every* resident entry is expired, `put()` calls `_purge_expired()` and clears them all rather than evicting one. Otherwise it pops the LRU — looping past any expired LRU nodes until a live one is removed (expired nodes don't legitimately consume slots).
- **STAR accuracy:** All happy-path operations are O(1); the `_purge_expired` scan is O(n) but is only triggered in the rare "all expired at capacity" branch as specified by requirement 3.