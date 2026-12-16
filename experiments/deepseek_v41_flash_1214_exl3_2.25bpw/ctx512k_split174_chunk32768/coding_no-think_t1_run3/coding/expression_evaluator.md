## Implementation

```python
"""Recursive-descent expression evaluator supporting +, -, *, /, parentheses, and unary minus."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple


class ExpressionEvaluator:
    """Evaluates arithmetic expressions with correct operator precedence.

    Supports:
      - +, -, *, / with standard precedence (* and / before + and -)
      - Parentheses for grouping
      - Unary minus (e.g. '-3', '-(2+1)', '2 * -3')
      - Floating-point literals (e.g. '3.14', '.5', '2.')

    Raises ValueError with a descriptive message for malformed input,
    mismatched parentheses, invalid tokens, empty expressions, and
    division by zero.
    """

    # Token pattern: numbers (including floats), operators, parentheses.
    # Order matters — numbers first so '3.14' isn't split into '3', '.', '14'.
    _TOKEN_RE = re.compile(
        r"""
        (?P<NUMBER>\d+\.\d*|\.\d+|\d+)      # int or float literal
      | (?P<OP>[+\-*/])                     # binary/unary operators
      | (?P<LPAREN>\()                      # left paren
      | (?P<RPAREN>\))                      # right paren
      | (?P<WS>\s+)                         # whitespace (ignored)
        """,
        re.VERBOSE,
    )

    def __init__(self) -> None:
        """Initialize with an empty token buffer (state is per-evaluation)."""
        self._tokens: List[Tuple[str, str]] = []
        self._pos: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def evaluate(self, expr: str) -> float:
        """Parse and evaluate ``expr``, returning the numeric result.

        Raises:
            ValueError: on empty input, invalid tokens, mismatched
                parentheses, or division by zero.
        """
        if expr is None or expr.strip() == "":
            raise ValueError("Empty expression")

        self._tokens = self._tokenize(expr)
        if not self._tokens:
            raise ValueError("Empty expression")

        self._pos = 0
        result = self._parse_expr()
        if self._pos != len(self._tokens):
            tok = self._tokens[self._pos]
            raise ValueError(f"Unexpected trailing token: {tok[1]!r}")
        return float(result)

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    def _tokenize(self, expr: str) -> List[Tuple[str, str]]:
        """Split ``expr`` into (kind, text) tokens, rejecting invalid characters."""
        tokens: List[Tuple[str, str]] = []
        idx = 0
        n = len(expr)
        while idx < n:
            m = self._TOKEN_RE.match(expr, idx)
            if m is None:
                raise ValueError(f"Invalid token at position {idx}: {expr[idx]!r}")
            kind = m.lastgroup
            text = m.group(kind)
            if kind != "WS":
                tokens.append((kind, text))
            idx = m.end()
        return tokens

    # ------------------------------------------------------------------
    # Parser helpers
    # ------------------------------------------------------------------
    def _peek(self) -> Optional[Tuple[str, str]]:
        """Return the current token without consuming it, or None at end."""
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def _advance(self) -> Tuple[str, str]:
        """Consume and return the current token; error if none remains."""
        if self._pos >= len(self._tokens):
            raise ValueError("Unexpected end of expression")
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    # ------------------------------------------------------------------
    # Recursive-descent grammar
    #   expr   := term (('+' | '-') term)*
    #   term   := unary (('*' | '/') unary)*
    #   unary  := '-' unary | primary
    #   primary:= NUMBER | '(' expr ')'
    # ------------------------------------------------------------------
    def _parse_expr(self) -> float:
        """Parse an expression: sequence of terms joined by + or -."""
        value = self._parse_term()
        while True:
            tok = self._peek()
            if tok is None or tok[0] != "OP" or tok[1] not in ("+", "-"):
                break
            self._advance()
            rhs = self._parse_term()
            value = value + rhs if tok[1] == "+" else value - rhs
        return value

    def _parse_term(self) -> float:
        """Parse a term: sequence of unaries joined by * or /."""
        value = self._parse_unary()
        while True:
            tok = self._peek()
            if tok is None or tok[0] != "OP" or tok[1] not in ("*", "/"):
                break
            self._advance()
            rhs = self._parse_unary()
            if tok[1] == "*":
                value = value * rhs
            else:
                if rhs == 0:
                    raise ValueError("Division by zero")
                value = value / rhs
        return value

    def _parse_unary(self) -> float:
        """Parse a unary-minus chain, then a primary."""
        tok = self._peek()
        if tok is not None and tok[0] == "OP" and tok[1] == "-":
            self._advance()
            return -self._parse_unary()
        return self._parse_primary()

    def _parse_primary(self) -> float:
        """Parse a number literal or a parenthesized expression."""
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")

        kind, text = tok
        if kind == "NUMBER":
            self._advance()
            try:
                return float(text)
            except ValueError as exc:  # pragma: no cover — regex guards this
                raise ValueError(f"Invalid number literal: {text!r}") from exc

        if kind == "LPAREN":
            self._advance()
            value = self._parse_expr()
            closing = self._peek()
            if closing is None or closing[0] != "RPAREN":
                raise ValueError("Mismatched parentheses: missing closing ')'")
            self._advance()
            return value

        raise ValueError(f"Unexpected token: {text!r}")
```

## Tests

```python
"""pytest test suite for ExpressionEvaluator."""

import pytest
from evaluator import ExpressionEvaluator


@pytest.fixture
def ev() -> ExpressionEvaluator:
    """Provide a fresh ExpressionEvaluator per test."""
    return ExpressionEvaluator()


# 1. Basic arithmetic
def test_basic_arithmetic(ev: ExpressionEvaluator) -> None:
    """Evaluate simple binary operations and floats."""
    assert ev.evaluate("2 + 3") == 5
    assert ev.evaluate("10 - 4") == 6
    assert ev.evaluate("3 * 4") == 12
    assert ev.evaluate("3.14") == pytest.approx(3.14)
    assert ev.evaluate("7 / 2") == pytest.approx(3.5)
    assert ev.evaluate("1.5 + 2.5") == pytest.approx(4.0)


# 2. Operator precedence
def test_operator_precedence(ev: ExpressionEvaluator) -> None:
    """Multiplication/division bind tighter than addition/subtraction."""
    assert ev.evaluate("2 + 3 * 4") == 14
    assert ev.evaluate("2 * 3 + 4") == 10
    assert ev.evaluate("20 / 4 + 1") == 6
    assert ev.evaluate("2 - 3 * 4") == -10
    assert ev.evaluate("10 - 6 / 2") == pytest.approx(7.0)


# 3. Parentheses grouping
def test_parentheses(ev: ExpressionEvaluator) -> None:
    """Parentheses override default precedence."""
    assert ev.evaluate("(2 + 3) * 4") == 20
    assert ev.evaluate("2 * (3 + 4)") == 14
    assert ev.evaluate("((1 + 2) * (3 + 4)) / 7") == pytest.approx(3.0)
    assert ev.evaluate("(10)") == pytest.approx(10.0)


# 4. Unary minus
def test_unary_minus(ev: ExpressionEvaluator) -> None:
    """Unary minus works on literals, parenthesized exprs, and chains."""
    assert ev.evaluate("-3") == -3
    assert ev.evaluate("-(2 + 1)") == -3
    assert ev.evaluate("--5") == 5
    assert ev.evaluate("2 * -3") == -6
    assert ev.evaluate("-2 * -3") == 6
    assert ev.evaluate("(-4 + 1)") == -3


# 5. Error cases
@pytest.mark.parametrize(
    "expr, match",
    [
        ("", r"Empty expression"),
        ("   ", r"Empty expression"),
        ("2 + (3 * 4", r"Mismatched parentheses"),
        ("2 + 3)", r"Unexpected trailing token"),
        ("2 @ 3", r"Invalid token"),
        ("2 + ", r"Unexpected end of expression"),
        ("1 / 0", r"Division by zero"),
        ("(1 + 2) / (3 - 3)", r"Division by zero"),
    ],
)
def test_error_cases(ev: ExpressionEvaluator, expr: str, match: str) -> None:
    """All malformed inputs raise ValueError with a descriptive message."""
    with pytest.raises(ValueError, match=match):
        ev.evaluate(expr)
```

### Notes on the design

- **Recursive descent**: The grammar (`expr → term → unary → primary`) encodes precedence naturally; `*`/`/` live in `_parse_term`, `+`/`-` in `_parse_expr`, unary `-` in `_parse_unary`.
- **Unary minus chains**: `_parse_unary` recurses into itself so `--5` and `---5` work; `2 * -3` works because `_parse_term` calls `_parse_unary` for the right-hand operand.
- **Tokenization**: A single compiled regex classifies each token; anything not matched (e.g. `@`, `!`, letters) raises immediately with the offending position.
- **Mismatched parentheses**: Detected when an `LPAREN`'s inner `_parse_expr` returns without a following `RPAREN`; stray `)` at the top level is caught by the trailing-token check.
- **Division by zero**: Checked *before* dividing, with a clear message.
- **No `eval`/`ast.literal_eval`**: Numbers are converted with plain `float()`; the parser walks the token stream explicitly.
- **Type hints**: `List[Tuple[str, str]]`, `Optional[Tuple[str, str]]`, `float`, `str`, `None` throughout, with `from __future__ import annotations` for clean forward refs.
- **Statelessness**: `evaluate()` resets internal position each call, so one instance can be reused across expressions.