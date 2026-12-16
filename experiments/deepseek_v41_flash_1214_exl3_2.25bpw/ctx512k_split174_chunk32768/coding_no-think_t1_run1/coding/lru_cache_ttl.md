```python
import time
from typing import Any, Optional, Dict


class _Node:
    """Doubly-linked list node storing a cache entry."""

    __slots__ = ("key", "value", "expires_at", "prev", "next")

    def __init__(self, key: str, value: Any, expires_at: float) -> None:
        self.key: str = key
        self.value: Any = value
        self.expires_at: float = expires_at
        self.prev: Optional["_Node"] = None
        self.next: Optional["_Node"] = None


class TTLCache:
    """LRU cache with per-entry time-based expiration.

    Internally maintains a hash map (key -> node) plus a doubly-linked list
    ordered from least-recently-used (head) to most-recently-used (tail).
    All operations are O(1) average.
    """

    def __init__(self, capacity: int, default_ttl: float) -> None:
        """Initialize the cache with a max item count and default TTL in seconds."""
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if default_ttl <= 0:
            raise ValueError("default_ttl must be positive")

        self._capacity: int = capacity
        self._default_ttl: float = default_ttl
        self._map: Dict[str, _Node] = {}
        self._head: Optional[_Node] = None  # least recently used
        self._tail: Optional[_Node] = None  # most recently used

    # ---- internal helpers ----

    def _is_expired(self, node: _Node) -> bool:
        """Return True if the node's expiry timestamp has passed."""
        return time.monotonic() >= node.expires_at

    def _unlink(self, node: _Node) -> None:
        """Remove a node from the doubly-linked list."""
        if node.prev is not None:
            node.prev.next = node.next
        else:
            self._head = node.next

        if node.next is not None:
            node.next.prev = node.prev
        else:
            self._tail = node.prev

        node.prev = node.next = None

    def _append_to_tail(self, node: _Node) -> None:
        """Append a node at the tail (most-recently-used position)."""
        node.prev = self._tail
        node.next = None
        if self._tail is not None:
            self._tail.next = node
        else:
            self._head = node
        self._tail = node

    def _move_to_tail(self, node: _Node) -> None:
        """Unlink and re-append node so it becomes most-recently-used."""
        self._unlink(node)
        self._append_to_tail(node)

    def _purge_expired(self) -> None:
        """Remove all expired nodes from the cache (walks the list)."""
        node = self._head
        while node is not None:
            nxt = node.next
            if self._is_expired(node):
                self._unlink(node)
                self._map.pop(node.key, None)
            node = nxt

    # ---- public API ----

    def get(self, key: str) -> Optional[Any]:
        """Return the value for key if present and unexpired, else None.

        Accessing a live key promotes it to most-recently-used.
        """
        node = self._map.get(key)
        if node is None:
            return None
        if self._is_expired(node):
            self._unlink(node)
            self._map.pop(key, None)
            return None
        self._move_to_tail(node)
        return node.value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Insert or update a key with (optionally) a per-key TTL.

        On capacity overflow, evicts the least-recently-used non-expired item;
        if every item is expired, the cache is cleared first.
        """
        now = time.monotonic()
        expires_at = now + (ttl if ttl is not None else self._default_ttl)

        existing = self._map.get(key)
        if existing is not None:
            existing.value = value
            existing.expires_at = expires_at
            self._move_to_tail(existing)
            return

        # Capacity check
        if len(self._map) >= self._capacity:
            # Evict LRU non-expired first. Walk from head until we find one.
            victim: Optional[_Node] = None
            node = self._head
            while node is not None:
                if not self._is_expired(node):
                    victim = node
                    break
                node = node.next

            if victim is None:
                # All entries expired — clear everything.
                self._purge_expired()
                if len(self._map) >= self._capacity:
                    # Still full (shouldn't happen unless entries share a
                    # boundary timestamp with `now`), fall back to dropping head.
                    head = self._head
                    if head is not None:
                        self._unlink(head)
                        self._map.pop(head.key, None)
            else:
                self._unlink(victim)
                self._map.pop(victim.key, None)

        node = _Node(key, value, expires_at)
        self._append_to_tail(node)
        self._map[key] = node

    def delete(self, key: str) -> bool:
        """Remove key if present; return True if it existed (expired or not)."""
        node = self._map.pop(key, None)
        if node is None:
            return False
        self._unlink(node)
        return True

    def size(self) -> int:
        """Return the number of non-expired items.

        Expired items are lazily purged during this call.
        """
        self._purge_expired()
        return len(self._map)
```

```python
# test_ttl_cache.py
import pytest
from unittest.mock import patch
from ttl_cache import TTLCache


def _make_clock(start: float = 1000.0):
    """Return a (clock_obj, fake_monotonic) pair exposing a settable time."""
    state = {"t": start}

    def fake_monotonic() -> float:
        return state["t"]

    return state, fake_monotonic


def test_basic_get_put():
    state, fake = _make_clock()
    with patch("ttl_cache.time.monotonic", side_effect=fake):
        cache = TTLCache(capacity=2, default_ttl=10.0)
        cache.put("a", 1)
        cache.put("b", 2)
        assert cache.get("a") == 1
        assert cache.get("b") == 2
        assert cache.get("missing") is None

        # Update existing
        cache.put("a", 10)
        assert cache.get("a") == 10
        assert cache.size() == 2


def test_capacity_eviction_lru_order():
    state, fake = _make_clock()
    with patch("ttl_cache.time.monotonic", side_effect=fake):
        cache = TTLCache(capacity=3, default_ttl=100.0)

        cache.put("a", 1)  # LRU
        cache.put("b", 2)
        cache.put("c", 3)  # MRU

        # Access "a" -> promotes it to MRU. Order is now b, c, a.
        assert cache.get("a") == 1

        # Add "d" -> should evict "b" (LRU).
        cache.put("d", 4)

        assert cache.get("b") is None       # evicted
        assert cache.get("a") == 1
        assert cache.get("c") == 3
        assert cache.get("d") == 4

        # Accessing "c" then adding "e" evicts "a" (now LRU).
        assert cache.get("c") == 3
        cache.put("e", 5)
        assert cache.get("a") is None
        assert cache.get("c") == 3
        assert cache.get("d") == 4
        assert cache.get("e") == 5


def test_ttl_expiry():
    state, fake = _make_clock()
    with patch("ttl_cache.time.monotonic", side_effect=fake):
        cache = TTLCache(capacity=2, default_ttl=5.0)
        cache.put("k", "v")

        # Just before expiry
        state["t"] += 4.0
        assert cache.get("k") == "v"

        # At/after expiry
        state["t"] += 2.0
        assert cache.get("k") is None
        assert cache.size() == 0

        # Re-put after expiry works
        cache.put("k", "v2")
        assert cache.get("k") == "v2"


def test_custom_per_key_ttl():
    state, fake = _make_clock()
    with patch("ttl_cache.time.monotonic", side_effect=fake):
        cache = TTLCache(capacity=10, default_ttl=100.0)

        cache.put("short", "s", ttl=5.0)
        cache.put("long", "l", ttl=200.0)

        # 6 seconds later: "short" is gone, "long" still alive
        state["t"] += 6.0
        assert cache.get("short") is None
        assert cache.get("long") == "l"

        # 190 more seconds (total 196s since put): "long" still valid
        state["t"] += 190.0
        assert cache.get("long") == "l"

        # Past 200 seconds: expired
        state["t"] += 5.0
        assert cache.get("long") is None

        # Default TTL still applies when ttl=None
        cache.put("d", "dv")
        state["t"] += 99.0
        assert cache.get("d") == "dv"
        state["t"] += 2.0
        assert cache.get("d") is None


def test_delete():
    state, fake = _make_clock()
    with patch("ttl_cache.time.monotonic", side_effect=fake):
        cache = TTLCache(capacity=3, default_ttl=10.0)

        cache.put("a", 1)
        cache.put("b", 2)

        assert cache.delete("a") is True
        assert cache.get("a") is None
        assert cache.size() == 1

        # Deleting missing key returns False
        assert cache.delete("a") is False
        assert cache.delete("nonexistent") is False

        # Deleting an expired-but-still-stored key still returns True
        cache.put("c", 3, ttl=1.0)
        state["t"] += 5.0
        assert cache.delete("c") is True
        assert cache.size() == 1  # only "b" remains


def test_size_with_mixed_expired_and_valid():
    state, fake = _make_clock()
    with patch("ttl_cache.time.monotonic", side_effect=fake):
        cache = TTLCache(capacity=10, default_ttl=10.0)

        cache.put("a", 1, ttl=1.0)      # expires at t+1
        cache.put("b", 2, ttl=100.0)    # expires at t+100
        cache.put("c", 3, ttl=5.0)      # expires at t+5
        cache.put("d", 4, ttl=50.0)     # expires at t+50

        assert cache.size() == 4  # all valid at start

        # At t+6: a and c expired, b and d valid
        state["t"] += 6.0
        assert cache.size() == 2
        assert cache.get("a") is None
        assert cache.get("c") is None
        assert cache.get("b") == 2
        assert cache.get("d") == 4

        # At t+60: b still valid, d expired
        state["t"] += 54.0
        assert cache.size() == 1
        assert cache.get("d") is None
        assert cache.get("b") == 2

        # At t+120: everything expired
        state["t"] += 60.0
        assert cache.size() == 0
        assert cache.get("b") is None
```
