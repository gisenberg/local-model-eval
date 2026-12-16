Here's a complete implementation using a hand-written recursive-descent parser, plus the pytest tests.

## `evaluator.py`

```python
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class _Token:
    """A single lexical token produced by the tokenizer."""
    kind: str    # 'NUMBER', '+', '-', '*', '/', '(', ')'
    value: str
    pos: int     # character offset in the original input


class _Parser:
    """Recursive-descent parser over a token stream.

    Grammar (lowest precedence at the top):

        expr    := term (('+' | '-') term)*
        term    := factor (('*' | '/') factor)*
        factor  := '-' factor | primary
        primary := NUMBER | '(' expr ')'
    """

    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens: list[_Token] = tokens
        self._pos: int = 0

    # ---------- token helpers ----------

    def _peek(self) -> _Token | None:
        """Return the upcoming token without consuming it, or None at end."""
        if self._pos >= len(self._tokens):
            return None
        return self._tokens[self._pos]

    def _peek_kind(self) -> str | None:
        """Return the kind of the upcoming token, or None at end."""
        tok = self._peek()
        return None if tok is None else tok.kind

    def _advance(self) -> _Token:
        """Consume and return the upcoming token; raise if input is exhausted."""
        tok = self._peek()
        if tok is None:
            raise ValueError("unexpected end of expression")
        self._pos += 1
        return tok

    # ---------- top-level entry ----------

    def parse(self) -> float:
        """Parse an entire expression and ensure no tokens remain."""
        value = self._expr()
        leftover = self._peek()
        if leftover is not None:
            if leftover.kind == ")":
                raise ValueError(
                    f"mismatched parentheses: unexpected ')' at position {leftover.pos}"
                )
            raise ValueError(
                f"unexpected token {leftover.value!r} at position {leftover.pos}"
            )
        return value

    # ---------- grammar rules ----------

    def _expr(self) -> float:
        """expr := term (('+' | '-') term)* -- lowest precedence."""
        value = self._term()
        while self._peek_kind() in ("+", "-"):
            op = self._advance().kind
            rhs = self._term()
            value = value + rhs if op == "+" else value - rhs
        return value

    def _term(self) -> float:
        """term := factor (('*' | '/') factor)* -- tighter than +/-."""
        value = self._factor()
        while self._peek_kind() in ("*", "/"):
            op = self._advance().kind
            rhs = self._factor()
            if op == "*":
                value = value * rhs
            else:
                if rhs == 0:
                    raise ValueError("division by zero")
                value = value / rhs
        return value

    def _factor(self) -> float:
        """factor := '-' factor | primary -- unary minus binds tightly."""
        if self._peek_kind() == "-":
            self._advance()
            return -self._factor()
        return self._primary()

    def _primary(self) -> float:
        """primary := NUMBER | '(' expr ')'."""
        tok = self._peek()
        if tok is None:
            raise ValueError("unexpected end of expression")
        if tok.kind == "NUMBER":
            self._advance()
            return float(tok.value)
        if tok.kind == "(":
            self._advance()
            value = self._expr()
            closing = self._peek()
            if closing is None:
                raise ValueError("mismatched parentheses: missing closing ')'")
            if closing.kind != ")":
                raise ValueError(
                    f"mismatched parentheses: expected ')' at position "
                    f"{closing.pos} but got {closing.value!r}"
                )
            self._advance()
            return value
        raise ValueError(
            f"unexpected token {tok.value!r} at position {tok.pos}"
        )


class ExpressionEvaluator:
    """Evaluates arithmetic expressions with a recursive-descent parser.

    Supported operators: +, -, *, / (standard precedence), parentheses
    for grouping, unary minus, and floating-point literals such as 3.14.
    """

    def evaluate(self, expr: str) -> float:
        """Parse and evaluate the arithmetic expression ``expr``, returning a float.

        Raises ValueError with a descriptive message when the expression is
        empty, contains invalid tokens/numbers, has mismatched parentheses,
        or divides by zero.
        """
        tokens = self._tokenize(expr)
        if not tokens:
            raise ValueError("empty expression")
        return _Parser(tokens).parse()

    @staticmethod
    def _tokenize(expr: str) -> list[_Token]:
        """Scan ``expr`` into NUMBER and operator tokens; raise on invalid input."""
        tokens: list[_Token] = []
        i = 0
        n = len(expr)
        while i < n:
            ch = expr[i]
            if ch.isspace():
                i += 1
                continue
            if ch in "+-*/()":
                tokens.append(_Token(ch, ch, i))
                i += 1
                continue
            if ch.isdigit() or ch == ".":
                j = i
                while j < n and (expr[j].isdigit() or expr[j] == "."):
                    j += 1
                num = expr[i:j]
                if num.count(".") > 1 or num == ".":
                    raise ValueError(
                        f"invalid number {num!r} at position {i}"
                    )
                tokens.append(_Token("NUMBER", num, i))
                i = j
                continue
            raise ValueError(f"invalid token {ch!r} at position {i}")
        return tokens
```

## `test_evaluator.py`

```python
import pytest

from evaluator import ExpressionEvaluator


def test_basic_arithmetic() -> None:
    """Basic +, -, *, / and a floating-point literal."""
    ev = ExpressionEvaluator()
    assert ev.evaluate("1 + 2") == 3
    assert ev.evaluate("10 - 4") == 6
    assert ev.evaluate("3 * 4") == 12
    assert ev.evaluate("10 / 4") == 2.5
    assert ev.evaluate("3.14") == 3.14


def test_operator_precedence() -> None:
    """* and / bind tighter than + and -."""
    ev = ExpressionEvaluator()
    assert ev.evaluate("2 + 3 * 4") == 14
    assert ev.evaluate("2 * 3 + 4") == 10
    assert ev.evaluate("10 - 2 * 3") == 4
    assert ev.evaluate("10 / 2 + 3") == 8


def test_parentheses() -> None:
    """Parenthesised subexpressions override precedence; nesting works."""
    ev = ExpressionEvaluator()
    assert ev.evaluate("(2 + 3) * 4") == 20
    assert ev.evaluate("2 * (3 + 4)") == 14
    assert ev.evaluate("((1 + 2) * (3 + 4))") == 21


def test_unary_minus() -> None:
    """Unary minus on literals, parenthesised expr, and inside terms."""
    ev = ExpressionEvaluator()
    assert ev.evaluate("-3") == -3
    assert ev.evaluate("-(2 + 1)") == -3
    assert ev.evaluate("2 * -3") == -6
    assert ev.evaluate("2 - -3") == 5
    assert ev.evaluate("-2 * -3") == 6
    assert ev.evaluate("--3") == 3


def test_error_cases() -> None:
    """Empty input, mismatched parentheses, division by zero, bad tokens."""
    ev = ExpressionEvaluator()

    # Empty / whitespace-only expressions
    with pytest.raises(ValueError):
        ev.evaluate("")
    with pytest.raises(ValueError):
        ev.evaluate("   ")

    # Mismatched parentheses (missing and extra)
    with pytest.raises(ValueError):
        ev.evaluate("(2 + 3")
    with pytest.raises(ValueError):
        ev.evaluate("2 + 3)")

    # Division by zero (literal and computed)
    with pytest.raises(ValueError):
        ev.evaluate("2 / 0")
    with pytest.raises(ValueError):
        ev.evaluate("1 / (3 - 3)")

    # Invalid token / malformed number
    with pytest.raises(ValueError):
        ev.evaluate("2 & 3")
    with pytest.raises(ValueError):
        ev.evaluate("3.14.15")

    # Trailing operator (unexpected end of input)
    with pytest.raises(ValueError):
        ev.evaluate("2 +")
```

### Notes

- All errors are raised as `ValueError` and include a position marker when relevant, e.g. `"invalid token '&' at position 4"`, `"mismatched parentheses: missing closing ')'"`, `"division by zero"`.
- No `eval`, `exec`, or `ast.literal_eval` is used anywhere.
- The parser operates on a fresh state per `evaluate()` call (state lives in `_Parser`), so `ExpressionEvaluator` is stateless and safe to reuse.
- Scientific notation (`1e5`) is not parsed — it raises `invalid token 'e'`, which keeps the grammar small and predictable per the requirements.