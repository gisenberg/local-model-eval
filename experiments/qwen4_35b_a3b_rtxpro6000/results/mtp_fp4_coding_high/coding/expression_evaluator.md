# Expression Evaluator

## Implementation (`expression_evaluator.py`)

```python
"""A recursive descent parser for arithmetic expressions.

Grammar:
    expression := term (('+' | '-') term)*
    term       := factor (('*' | '/') factor)*
    factor     := ('-' | '+') factor | primary
    primary    := NUMBER | '(' expression ')'
"""

import re
from typing import List, Optional, Tuple

Token = Tuple[str, str]  # (kind, value) where kind is "NUMBER" or an operator char


class ExpressionEvaluator:
    """Evaluates arithmetic expressions with +, -, *, /, parentheses, and unary minus."""

    def __init__(self) -> None:
        """Initialize the evaluator with empty parser state."""
        self._tokens: List[Token] = []
        self._pos: int = 0

    def evaluate(self, expr: str) -> float:
        """Tokenize and parse `expr`, returning its numeric value.

        Raises:
            ValueError: if the expression is empty, contains invalid tokens,
                has mismatched parentheses, or divides by zero.
        """
        if not isinstance(expr, str):
            raise TypeError(f"Expression must be a string, got {type(expr).__name__}")
        if not expr.strip():
            raise ValueError("Expression is empty")

        self._tokens = self._tokenize(expr)
        self._pos = 0
        result = self._parse_expression()

        if self._pos < len(self._tokens):
            _, value = self._tokens[self._pos]
            raise ValueError(f"Unexpected token '{value}' — check for mismatched parentheses")
        return result

    def _tokenize(self, expr: str) -> List[Token]:
        """Convert the input string into a list of (kind, value) tokens.

        Raises:
            ValueError: on invalid characters or malformed numbers.
        """
        tokens: List[Token] = []
        i, n = 0, len(expr)
        while i < n:
            ch = expr[i]
            if ch.isspace():
                i += 1
            elif ch in "+-*/()":
                tokens.append((ch, ch))
                i += 1
            elif ch.isdigit() or ch == ".":
                start = i
                while i < n and (expr[i].isdigit() or expr[i] == "."):
                    i += 1
                text = expr[start:i]
                if text.count(".") > 1:
                    raise ValueError(f"Invalid number '{text}': multiple decimal points")
                tokens.append(("NUMBER", text))
            else:
                raise ValueError(f"Invalid token '{ch}' at position {i}")
        return tokens

    def _peek(self) -> Optional[Token]:
        """Return the current token without consuming it, or None at end of input."""
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _parse_expression(self) -> float:
        """Parse an additive expression: terms joined by + or - (left-associative)."""
        value = self._parse_term()
        while self._peek() is not None and self._peek()[0] in ("+", "-"):
            op = self._tokens[self._pos][0]
            self._pos += 1
            rhs = self._parse_term()
            value = value + rhs if op == "+" else value - rhs
        return value

    def _parse_term(self) -> float:
        """Parse a multiplicative term: factors joined by * or / (left-associative).

        Raises:
            ValueError: on division by zero.
        """
        value = self._parse_factor()
        while self._peek() is not None and self._peek()[0] in ("*", "/"):
            op = self._tokens[self._pos][0]
            self._pos += 1
            rhs = self._parse_factor()
            if op == "*":
                value *= rhs
            else:
                if rhs == 0.0:
                    raise ValueError("Division by zero")
                value /= rhs
        return value

    def _parse_factor(self) -> float:
        """Parse a factor, including optional unary + or - prefixes."""
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression: missing operand")
        if tok[0] == "-":
            self._pos += 1
            return -self._parse_factor()
        if tok[0] == "+":
            self._pos += 1
            return self._parse_factor()
        return self._parse_primary()

    def _parse_primary(self) -> float:
        """Parse a number literal or a parenthesized expression.

        Raises:
            ValueError: on a missing closing parenthesis or unexpected token.
        """
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression: missing operand")
        kind, value = tok

        if kind == "NUMBER":
            self._pos += 1
            return float(value)
        if kind == "(":
            self._pos += 1
            result = self._parse_expression()
            nxt = self._peek()
            if nxt is None or nxt[0] != ")":
                raise ValueError("Mismatched parentheses: missing ')'")
            self._pos += 1
            return result

        raise ValueError(f"Unexpected token '{value}'")
```

## Tests (`test_expression_evaluator.py`)

```python
import pytest

from expression_evaluator import ExpressionEvaluator


@pytest.fixture
def evaluator() -> ExpressionEvaluator:
    """Provide a fresh evaluator instance for each test."""
    return ExpressionEvaluator()


def test_basic_arithmetic(evaluator: ExpressionEvaluator) -> None:
    """All four operations work on simple inputs, including floats."""
    assert evaluator.evaluate("2 + 3") == 5.0
    assert evaluator.evaluate("10 - 4") == 6.0
    assert evaluator.evaluate("6 * 7") == 42.0
    assert evaluator.evaluate("3.14 * 2") == pytest.approx(6.28)


def test_operator_precedence(evaluator: ExpressionEvaluator) -> None:
    """* and / bind tighter than + and -, and same-level ops are left-associative."""
    assert evaluator.evaluate("2 + 3 * 4") == 14.0
    assert evaluator.evaluate("10 - 4 - 3") == 3.0
    assert evaluator.evaluate("2 * 3 + 10 / 5") == 8.0


def test_parentheses(evaluator: ExpressionEvaluator) -> None:
    """Parentheses override precedence and nest correctly."""
    assert evaluator.evaluate("(2 + 3) * 4") == 20.0
    assert evaluator.evaluate("((1 + 2) * (3 + 4))") == 21.0


def test_unary_minus(evaluator: ExpressionEvaluator) -> None:
    """Unary minus works on literals, groups, and after operators."""
    assert evaluator.evaluate("-3") == -3.0
    assert evaluator.evaluate("-(2 + 1)") == -3.0
    assert evaluator.evaluate("-3 + 5") == 2.0
    assert evaluator.evaluate("2 * -3") == -6.0


def test_error_cases(evaluator: ExpressionEvaluator) -> None:
    """All invalid inputs raise ValueError with descriptive messages."""
    with pytest.raises(ValueError, match="empty"):
        evaluator.evaluate("")
    with pytest.raises(ValueError, match="parentheses"):
        evaluator.evaluate("(2 + 1")
    with pytest.raises(ValueError, match="zero"):
        evaluator.evaluate("5 / (3 - 3)")
    with pytest.raises(ValueError, match="Invalid token"):
        evaluator.evaluate("2 & 3")
```

## Design notes

- **Precedence via grammar levels**: `expression` → `term` → `factor` → `primary`. Each level only consumes its own operators, so `*`/`/` naturally bind tighter than `+`/`-` without any precedence table.
- **Unary minus** is handled in `_parse_factor` by recursion (`-self._parse_factor()`), which correctly handles chains like `--3` and groups like `-(2+1)`.
- **Left associativity** comes from the `while` loops in `_parse_expression`/`_parse_term` (e.g., `10 - 4 - 3` = `(10-4)-3` = 3).
- **Error handling**: division by zero is checked at the division site; mismatched parens are caught both when a `)` is missing and when a stray `)` remains after parsing; malformed numbers (e.g., `1.2.3`) and bad characters get position-aware messages.
- **State is per-call**: `_tokenize` resets `_tokens`/`_pos` at the start of `evaluate`, so a single instance is reusable across calls.

Run with: `pytest test_expression_evaluator.py -v`