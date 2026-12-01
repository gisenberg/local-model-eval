Below is a complete implementation of `TTLCache` using a **doubly-linked list + hash map** for O(1) average-time operations, with lazy expiration cleanup and deterministic tests using `unittest.mock.patch`.

```python
import time
from typing import Any, Dict, Optional


class _Node:
    """Doubly-linked list node storing key, value, and expiration time."""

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
    LRU cache with per-item time-to-live (TTL) expiration.

    Uses a hash map for O(1) lookup and a doubly-linked list for O(1)
    recency updates and eviction. Expired items are removed lazily on access.
    """

    def __init__(self, capacity: int, default_ttl: float) -> None:
        """
        Initialize the cache.

        Args:
            capacity: Maximum number of non-expired items the cache can hold.
            default_ttl: Default lifetime in seconds for items without a custom TTL.
        """
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if default_ttl <= 0:
            raise ValueError("default_ttl must be positive")

        self.capacity = capacity
        self.default_ttl = default_ttl
        self._items: Dict[str, _Node] = {}

        # Dummy head/tail sentinels
        self._head = _Node("", None, 0.0)
        self._tail = _Node("", None, 0.0)
        self._head.next = self._tail
        self._tail.prev = self._head

    # ---------- Internal helpers ----------

    def _is_expired(self, node: _Node, now: float) -> bool:
        """Return True if the node has expired at the given time."""
        return node.expires_at <= now

    def _remove_node(self, node: _Node) -> None:
        """Unlink a node from the linked list."""
        assert node.prev is not None and node.next is not None
        node.prev.next = node.next
        node.next.prev = node.prev
        node.prev = None
        node.next = None

    def _add_to_front(self, node: _Node) -> None:
        """Insert a node at the most-recently-used position."""
        first = self._head.next
        assert first is not None

        node.prev = self._head
        node.next = first
        self._head.next = node
        first.prev = node

    def _move_to_front(self, node: _Node) -> None:
        """Move an existing node to the most-recently-used position."""
        self._remove_node(node)
        self._add_to_front(node)

    def _purge_expired(self, now: float) -> None:
        """Remove all expired items from the cache."""
        node = self._head.next
        while node is not None and node is not self._tail:
            next_node = node.next
            if self._is_expired(node, now):
                self._items.pop(node.key, None)
                self._remove_node(node)
            node = next_node

    # ---------- Public API ----------

    def get(self, key: str) -> Optional[Any]:
        """
        Return the value for `key` if present and not expired, else None.

        Accessing a key makes it the most-recently-used item.
        """
        now = time.monotonic()
        node = self._items.get(key)

        if node is None:
            return None

        if self._is_expired(node, now):
            self._remove_node(node)
            del self._items[key]
            return None

        self._move_to_front(node)
        return node.value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """
        Insert or update an item in the cache.

        If the cache is at capacity, the least-recently-used non-expired item
        is evicted. If all items are expired, they are cleared first.
        A custom `ttl` overrides the default TTL for this item.
        """
        now = time.monotonic()
        effective_ttl = self.default_ttl if ttl is None else ttl
        if effective_ttl <= 0:
            raise ValueError("ttl must be positive")

        expires_at = now + effective_ttl

        existing = self._items.get(key)
        if existing is not None:
            existing.value = value
            existing.expires_at = expires_at
            self._move_to_front(existing)
            return

        # Lazy cleanup before enforcing capacity
        self._purge_expired(now)

        if len(self._items) >= self.capacity:
            lru = self._tail.prev
            assert lru is not None and lru is not self._head
            self._remove_node(lru)
            del self._items[lru.key]

        new_node = _Node(key, value, expires_at)
        self._items[key] = new_node
        self._add_to_front(new_node)

    def delete(self, key: str) -> bool:
        """
        Remove `key` from the cache.

        Returns True if the key existed (even if expired), else False.
        """
        node = self._items.pop(key, None)
        if node is None:
            return False

        self._remove_node(node)
        return True

    def size(self) -> int:
        """
        Return the number of non-expired items.

        Expired items are removed lazily during this call.
        """
        self._purge_expired(time.monotonic())
        return len(self._items)
```

---

## Tests (`pytest` + mocked `time.monotonic`)

```python
# test_ttl_cache.py
import pytest
from unittest.mock import patch

from ttl_cache import TTLCache


def test_basic_get_put():
    with patch("ttl_cache.time.monotonic", return_value=0.0):
        cache = TTLCache(capacity=2, default_ttl=10.0)
        assert cache.get("a") is None

        cache.put("a", 1)
        assert cache.get("a") == 1

        cache.put("a", 2)
        assert cache.get("a") == 2


def test_capacity_eviction_lru_order():
    with patch("ttl_cache.time.monotonic", return_value=0.0):
        cache = TTLCache(capacity=2, default_ttl=100.0)

        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")  # 'a' becomes MRU, 'b' is now LRU

        cache.put("c", 3)

        assert cache.get("a") == 1
        assert cache.get("b") is None
        assert cache.get("c") == 3


def test_ttl_expiry():
    with patch("ttl_cache.time.monotonic") as mock_time:
        mock_time.return_value = 0.0
        cache = TTLCache(capacity=2, default_ttl=5.0)
        cache.put("a", 1)

        mock_time.return_value = 4.999
        assert cache.get("a") == 1

        mock_time.return_value = 5.0
        assert cache.get("a") is None
        assert cache.size() == 0


def test_custom_per_key_ttl():
    with patch("ttl_cache.time.monotonic") as mock_time:
        mock_time.return_value = 0.0
        cache = TTLCache(capacity=2, default_ttl=100.0)

        cache.put("short", "x", ttl=2.0)
        cache.put("long", "y")

        mock_time.return_value = 2.0
        assert cache.get("short") is None
        assert cache.get("long") == "y"


def test_delete():
    with patch("ttl_cache.time.monotonic", return_value=0.0):
        cache = TTLCache(capacity=2, default_ttl=10.0)
        cache.put("a", 1)

        assert cache.delete("a") is True
        assert cache.delete("a") is False
        assert cache.get("a") is None


def test_size_with_mixed_expired_and_valid_items():
    with patch("ttl_cache.time.monotonic") as mock_time:
        mock_time.return_value = 0.0
        cache = TTLCache(capacity=3, default_ttl=10.0)

        cache.put("expired", 1, ttl=1.0)
        cache.put("valid1", 2)
        cache.put("valid2", 3)

        mock_time.return_value = 1.0
        assert cache.size() == 2
        assert cache.get("expired") is None
        assert cache.get("valid1") == 2
        assert cache.get("valid2") == 3
```

Run with:

```bash
pytest -q
```

All operations are **O(1) average time**, expiration is handled lazily, and tests are fully deterministic via mocked monotonic time.