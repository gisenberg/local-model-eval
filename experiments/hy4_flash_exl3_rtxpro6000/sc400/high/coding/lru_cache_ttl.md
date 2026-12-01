Below is a complete implementation plus 6 deterministic pytest tests. The LRU order uses a custom doubly-linked list, the key lookup uses a hash map, and a fixed-depth expiration trie lets TTL cleanup avoid scanning the whole cache.

```python
# ttl_cache.py

from __future__ import annotations

import math
import struct
import time
from typing import Any, Dict, List, Optional, Set, Tuple

_UINT64_MASK = (1 << 64) - 1
_SIGN_BIT = 1 << 63


def _float_to_sortable_uint(value: float) -> int:
    """Map a float to a uint64 whose integer order matches float order."""
    if value == 0.0:
        value = 0.0
    bits: int = struct.unpack(">Q", struct.pack(">d", value))[0]
    return (~bits & _UINT64_MASK) if bits & _SIGN_BIT else (bits ^ _SIGN_BIT)


class _Node:
    """A node in the LRU doubly-linked list."""

    __slots__ = ("key", "value", "expires_at", "lru_prev", "lru_next")

    def __init__(self, key: str, value: Any, expires_at: float) -> None:
        """Initialize a cache node."""
        self.key: str = key
        self.value: Any = value
        self.expires_at: float = expires_at
        self.lru_prev: Optional[_Node] = None
        self.lru_next: Optional[_Node] = None


class _TrieNode:
    """A node in the fixed-depth expiration trie."""

    __slots__ = ("children", "bucket", "expires_at")

    def __init__(self) -> None:
        """Initialize an empty trie node."""
        self.children: Dict[int, _TrieNode] = {}
        self.bucket: Optional[Set[str]] = None
        self.expires_at: Optional[float] = None


class _ExpirationTrie:
    """Fixed-depth binary trie indexed by sortable float bits."""

    def __init__(self) -> None:
        """Initialize an empty expiration trie."""
        self._root: _TrieNode = _TrieNode()

    def insert(self, expires_at: float, key: str) -> None:
        """Insert key into the bucket for expires_at."""
        code = _float_to_sortable_uint(expires_at)
        node = self._root

        for shift in range(63, -1, -1):
            bit = (code >> shift) & 1
            child = node.children.get(bit)
            if child is None:
                child = _TrieNode()
                node.children[bit] = child
            node = child

        if node.bucket is None:
            node.bucket = set()
            node.expires_at = expires_at
        node.bucket.add(key)

    def remove(self, expires_at: float, key: str) -> bool:
        """Remove key from the bucket for expires_at; return True if removed."""
        code = _float_to_sortable_uint(expires_at)
        path: List[Tuple[_TrieNode, int]] = []
        node = self._root

        for shift in range(63, -1, -1):
            bit = (code >> shift) & 1
            child = node.children.get(bit)
            if child is None:
                return False
            path.append((node, bit))
            node = child

        if node.bucket is None or key not in node.bucket:
            return False

        node.bucket.remove(key)
        if node.bucket:
            return True

        node.bucket = None
        node.expires_at = None
        self._prune(path)
        return True

    def min_expires_at(self) -> Optional[float]:
        """Return the smallest expiration time currently indexed."""
        node = self._root

        while True:
            if 0 in node.children:
                bit = 0
            elif 1 in node.children:
                bit = 1
            else:
                return None

            node = node.children[bit]
            if node.bucket is not None:
                return node.expires_at

    def pop_min_bucket(self) -> Optional[Tuple[float, Set[str]]]:
        """Remove and return the smallest expiration bucket."""
        node = self._root
        path: List[Tuple[_TrieNode, int]] = []

        while True:
            if 0 in node.children:
                bit = 0
            elif 1 in node.children:
                bit = 1
            else:
                return None

            child = node.children[bit]
            path.append((node, bit))
            node = child

            if node.bucket is not None:
                break

        expires_at = node.expires_at
        keys = node.bucket
        if expires_at is None or keys is None:
            return None

        result: Tuple[float, Set[str]] = (expires_at, set(keys))
        node.bucket = None
        node.expires_at = None
        self._prune(path)
        return result

    def _prune(self, path: List[Tuple[_TrieNode, int]]) -> None:
        """Remove empty trie nodes along the given path."""
        for parent, bit in reversed(path):
            child = parent.children.get(bit)
            if child is None:
                continue
            if child.bucket is None and not child.children:
                del parent.children[bit]
            else:
                break


class TTLCache:
    """An LRU cache with per-key time-to-live expiration."""

    def __init__(self, capacity: int, default_ttl: float) -> None:
        """Initialize an empty TTL cache."""
        if capacity <= 0:
            raise ValueError("capacity must be positive")

        default_ttl_value = float(default_ttl)
        if math.isnan(default_ttl_value):
            raise ValueError("default_ttl must not be NaN")

        self._capacity: int = capacity
        self._default_ttl: float = default_ttl_value
        self._items: Dict[str, _Node] = {}

        self._head: _Node = _Node("", None, 0.0)
        self._tail: _Node = _Node("", None, 0.0)
        self._head.lru_next = self._tail
        self._tail.lru_prev = self._head

        self._expirations: _ExpirationTrie = _ExpirationTrie()

    def get(self, key: str) -> Optional[Any]:
        """Return the value for key if present and unexpired, else None."""
        now = time.monotonic()
        self._purge_expired(now)

        node = self._items.get(key)
        if node is None:
            return None

        if node.expires_at <= now:
            self._remove_node(node)
            return None

        self._touch(node)
        return node.value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Insert or update key with value and optional per-key TTL."""
        now = time.monotonic()
        ttl_value = self._default_ttl if ttl is None else self._validate_ttl(ttl)
        expires_at: float = now + ttl_value

        self._purge_expired(now)

        existing = self._items.get(key)
        if existing is not None:
            self._remove_node(existing)

        if expires_at <= now:
            return

        if len(self._items) >= self._capacity:
            self._evict_lru()

        node: _Node = _Node(key, value, expires_at)
        self._items[key] = node
        self._expirations.insert(expires_at, key)
        self._link_mru(node)

    def delete(self, key: str) -> bool:
        """Delete key if present and unexpired; return True if removed."""
        now = time.monotonic()
        self._purge_expired(now)

        node = self._items.get(key)
        if node is None:
            return False

        self._remove_node(node)
        return True

    def size(self) -> int:
        """Return the number of unexpired items currently cached."""
        now = time.monotonic()
        self._purge_expired(now)
        return len(self._items)

    def _validate_ttl(self, ttl: float) -> float:
        """Validate and normalize a TTL value."""
        ttl_value = float(ttl)
        if math.isnan(ttl_value):
            raise ValueError("ttl must not be NaN")
        return ttl_value

    def _purge_expired(self, now: float) -> None:
        """Remove all items whose expiration time is not after now."""
        while True:
            next_expiry = self._expirations.min_expires_at()
            if next_expiry is None or next_expiry > now:
                return

            bucket = self._expirations.pop_min_bucket()
            if bucket is None:
                return

            expires_at, keys = bucket
            for key in keys:
                node = self._items.get(key)
                if node is not None and node.expires_at == expires_at:
                    self._remove_node(node)

    def _remove_node(self, node: _Node) -> None:
        """Remove a node from all cache indexes."""
        if self._items.get(node.key) is node:
            del self._items[node.key]

        self._expirations.remove(node.expires_at, node.key)

        if node.lru_prev is not None and node.lru_next is not None:
            self._unlink_lru(node)

    def _unlink_lru(self, node: _Node) -> None:
        """Detach node from the LRU list."""
        prev_node = node.lru_prev
        next_node = node.lru_next

        if prev_node is not None and next_node is not None:
            prev_node.lru_next = next_node
            next_node.lru_prev = prev_node

        node.lru_prev = None
        node.lru_next = None

    def _link_mru(self, node: _Node) -> None:
        """Insert node at the most-recently-used end of the LRU list."""
        first = self._head.lru_next
        assert first is not None

        node.lru_prev = self._head
        node.lru_next = first
        self._head.lru_next = node
        first.lru_prev = node

    def _touch(self, node: _Node) -> None:
        """Move node to the most-recently-used end."""
        self._unlink_lru(node)
        self._link_mru(node)

    def _evict_lru(self) -> None:
        """Evict the least-recently-used item."""
        lru = self._tail.lru_prev
        if lru is None or lru is self._head:
            return
        self._remove_node(lru)
```

```python
# test_ttl_cache.py

from unittest.mock import patch

from ttl_cache import TTLCache


def test_basic_get_put() -> None:
    with patch("time.monotonic", return_value=0.0):
        cache = TTLCache(capacity=2, default_ttl=10.0)

        assert cache.get("missing") is None

        cache.put("a", 1)
        assert cache.get("a") == 1

        cache.put("a", 2)
        assert cache.get("a") == 2


def test_capacity_eviction_lru_order() -> None:
    with patch("time.monotonic", return_value=0.0):
        cache = TTLCache(capacity=2, default_ttl=10.0)

        cache.put("a", "A")
        cache.put("b", "B")

        assert cache.get("a") == "A"  # "a" becomes MRU, "b" is LRU.

        cache.put("c", "C")

        assert cache.get("a") == "A"
        assert cache.get("b") is None
        assert cache.get("c") == "C"

    with patch("time.monotonic", return_value=20.0):
        # "a" and "c" are expired, so they are cleared before inserting "d".
        cache.put("d", "D")
        assert cache.size() == 1
        assert cache.get("d") == "D"


def test_ttl_expiry() -> None:
    with patch("time.monotonic", return_value=0.0):
        cache = TTLCache(capacity=2, default_ttl=10.0)
        cache.put("a", "A")

    with patch("time.monotonic", return_value=9.999):
        assert cache.get("a") == "A"

    with patch("time.monotonic", return_value=10.0):
        assert cache.get("a") is None
        assert cache.size() == 0


def test_custom_per_key_ttl() -> None:
    with patch("time.monotonic", return_value=0.0):
        cache = TTLCache(capacity=2, default_ttl=100.0)
        cache.put("short", "S", ttl=5.0)
        cache.put("long", "L")

    with patch("time.monotonic", return_value=6.0):
        assert cache.get("short") is None
        assert cache.get("long") == "L"


def test_delete() -> None:
    with patch("time.monotonic", return_value=0.0):
        cache = TTLCache(capacity=2, default_ttl=10.0)

        cache.put("a", "A")

        assert cache.delete("a") is True
        assert cache.get("a") is None
        assert cache.size() == 0
        assert cache.delete("a") is False


def test_size_with_mixed_expired_and_valid_items() -> None:
    with patch("time.monotonic", return_value=0.0):
        cache = TTLCache(capacity=5, default_ttl=10.0)
        cache.put("expired", "E", ttl=1.0)
        cache.put("valid1", "V1", ttl=10.0)
        cache.put("valid2", "V2", ttl=20.0)

    with patch("time.monotonic", return_value=2.0):
        assert cache.size() == 2
        assert cache.get("expired") is None
        assert cache.size() == 2

    with patch("time.monotonic", return_value=11.0):
        assert cache.size() == 1
        assert cache.get("valid2") == "V2"
```

Run with:

```bash
pytest -q
```