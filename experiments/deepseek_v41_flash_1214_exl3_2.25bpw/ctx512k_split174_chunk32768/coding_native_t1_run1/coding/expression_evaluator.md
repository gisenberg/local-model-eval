Here's a complete implementation with a recursive-descent parser and the requested pytest suite.

## `evaluator.py`

```python
"""Recursive-descent arithmetic expression evaluator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

_NUMBER_RE = re.compile(r"(?:\d+\.\d+|\.\d+|\d+)")


@dataclass(frozen=True)
class _Token:
    """A single lexical token with kind, raw text, and source position."""

    kind: str          # one of "NUM", "OP", "LPAREN", "RPAREN"
    value: str
    pos: int


class ExpressionEvaluator:
    """Evaluates arithmetic expressions using a recursive-descent parser."""

    def __init__(self) -> None:
        """Initialize the evaluator with empty parser state."""
        self._tokens: List[_Token] = []
        self._pos: int = 0

    def evaluate(self, expr: str) -> float:
        """Parse and evaluate *expr*, returning a float result.

        Grammar (informal):

            expr    := term (('+' | '-') term)*
            term    := unary (('*' | '/') unary)*
            unary   := ('+' | '-') unary | primary
            primary := NUMBER | '(' expr ')'

        Supports standard operator precedence, parentheses, unary minus,
        and floating-point literals.

        Raises:
            ValueError: for non-string input, empty expressions, invalid
                tokens, mismatched parentheses, or division by zero.
        """
        if not isinstance(expr, str):
            raise ValueError(
                f"Expression must be a string, got {type(expr).__name__}"
            )
        if expr.strip() == "":
            raise ValueError("Empty expression: nothing to evaluate")

        self._tokens = self._tokenize(expr)
        self._pos = 0

        result = self._parse_expr()

        if self._pos < len(self._tokens):
            tok = self._tokens[self._pos]
            if tok.kind == "RPAREN":
                raise ValueError(
                    f"Mismatched parentheses: unexpected ')' at position {tok.pos}"
                )
            raise ValueError(
                f"Unexpected token {tok.value!r} at position {tok.pos}"
            )
        return float(result)

    def _tokenize(self, expr: str) -> List[_Token]:
        """Split *expr* into tokens; raise ValueError on unknown characters."""
        tokens: List[_Token] = []
        i = 0
        n = len(expr)
        while i < n:
            ch = expr[i]
            if ch.isspace():
                i += 1
                continue
            if ch in "+-*/":
                tokens.append(_Token("OP", ch, i))
                i += 1
                continue
            if ch == "(":
                tokens.append(_Token("LPAREN", ch, i))
                i += 1
                continue
            if ch == ")":
                tokens.append(_Token("RPAREN", ch, i))
                i += 1
                continue
            m = _NUMBER_RE.match(expr, i)
            if m is not None:
                tokens.append(_Token("NUM", m.group(0), i))
                i = m.end()
                continue
            raise ValueError(f"Invalid token {ch!r} at position {i}")
        return tokens

    def _peek(self) -> Optional[_Token]:
        """Return the current token without consuming it, or None at EOF."""
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def _advance(self) -> _Token:
        """Consume and return the current token."""
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _parse_expr(self) -> float:
        """Parse an expression: ``term (('+' | '-') term)*``."""
        value = self._parse_term()
        while True:
            tok = self._peek()
            if tok is None or tok.kind != "OP" or tok.value not in ("+", "-"):
                break
            op = self._advance().value
            rhs = self._parse_term()
            value = value + rhs if op == "+" else value - rhs
        return value

    def _parse_term(self) -> float:
        """Parse a term: ``unary (('*' | '/') unary)*``."""
        value = self._parse_unary()
        while True:
            tok = self._peek()
            if tok is None or tok.kind != "OP" or tok.value not in ("*", "/"):
                break
            op = self._advance().value
            rhs = self._parse_unary()
            if op == "*":
                value *= rhs
            else:
                if rhs == 0.0:
                    raise ValueError("Division by zero")
                value /= rhs
        return value

    def _parse_unary(self) -> float:
        """Parse a unary expression: ``('+' | '-') unary | primary``."""
        tok = self._peek()
        if tok is not None and tok.kind == "OP" and tok.value == "-":
            self._advance()
            return -self._parse_unary()
        if tok is not None and tok.kind == "OP" and tok.value == "+":
            self._advance()
            return self._parse_unary()
        return self._parse_primary()

    def _parse_primary(self) -> float:
        """Parse a primary: ``NUMBER | '(' expr ')'``."""
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")
        if tok.kind == "NUM":
            self._advance()
            return float(tok.value)
        if tok.kind == "LPAREN":
            self._advance()
            value = self._parse_expr()
            closing = self._peek()
            if closing is None or closing.kind != "RPAREN":
                raise ValueError(
                    f"Mismatched parentheses: expected ')' for '(' at position {tok.pos}"
                )
            self._advance()
            return value
        if tok.kind == "RPAREN":
            raise ValueError(
                f"Mismatched parentheses: unexpected ')' at position {tok.pos}"
            )
        raise ValueError(f"Unexpected token {tok.value!r} at position {tok.pos}")


if __name__ == "__main__":
    evaluator = ExpressionEvaluator()
    print(evaluator.evaluate("(2 + 3) * -4.5"))
```

## `test_evaluator.py`

```python
"""Pytest suite for ExpressionEvaluator."""

import pytest

from evaluator import ExpressionEvaluator


@pytest.fixture()
def evaluator():
    """Provide a fresh ExpressionEvaluator for each test."""
    return ExpressionEvaluator()


def test_basic_arithmetic(evaluator):
    """Addition, subtraction, multiplication, division, and floats."""
    assert evaluator.evaluate("2 + 3") == 5.0
    assert evaluator.evaluate("10 - 4") == 6.0
    assert evaluator.evaluate("6 * 7") == 42.0
    assert evaluator.evaluate("8 / 2") == 4.0
    assert evaluator.evaluate("3.14 + 1.86") == pytest.approx(5.0)
    assert evaluator.evaluate("2+3*4") == 14.0  # no whitespace


def test_precedence(evaluator):
    """Multiplication/division bind tighter; same-level ops are left-to-right."""
    assert evaluator.evaluate("2 + 3 * 4") == 14.0
    assert evaluator.evaluate("10 - 2 * 3") == 4.0
    assert evaluator.evaluate("2 * 3 + 4 * 5") == 26.0
    assert evaluator.evaluate("20 / 4 / 5") == 1.0       # left-to-right
    assert evaluator.evaluate("10 - 3 - 2") == 5.0       # left-to-right
    assert evaluator.evaluate("2 + 3 * 4 - 5 / 5") == 13.0


def test_parentheses(evaluator):
    """Parentheses override precedence, including nested groups."""
    assert evaluator.evaluate("(2 + 3) * 4") == 20.0
    assert evaluator.evaluate("2 * (3 + (4 - 1))") == 12.0
    assert evaluator.evaluate("((1 + 2) * (3 + 4)) / 7") == 3.0
    assert evaluator.evaluate("(2 + 3) * (4 - 1)") == 15.0


def test_unary_minus(evaluator):
    """Unary minus applies to literals, parenthesized expressions, and repeats."""
    assert evaluator.evaluate("-3") == -3.0
    assert evaluator.evaluate("-(2 + 1)") == -3.0
    assert evaluator.evaluate("2 * -3") == -6.0
    assert evaluator.evaluate("5 - -2") == 7.0
    assert evaluator.evaluate("--4") == 4.0
    assert evaluator.evaluate("(-3) * (-2)") == 6.0
    assert evaluator.evaluate("-3.5") == -3.5


def test_error_cases(evaluator):
    """ValueError is raised for invalid inputs with descriptive messages."""
    with pytest.raises(ValueError, match="Empty expression"):
        evaluator.evaluate("")

    with pytest.raises(ValueError, match="Empty expression"):
        evaluator.evaluate("   ")

    with pytest.raises(ValueError, match="Mismatched parentheses"):
        evaluator.evaluate("(2 + 3")

    with pytest.raises(ValueError, match="Mismatched parentheses"):
        evaluator.evaluate("2 + 3)")

    with pytest.raises(ValueError, match="Mismatched parentheses"):
        evaluator.evaluate("((1 + 2)")

    with pytest.raises(ValueError, match="Division by zero"):
        evaluator.evaluate("1 / 0")

    with pytest.raises(ValueError, match="Division by zero"):
        evaluator.evaluate("1 / (3 - 3)")

    with pytest.raises(ValueError, match="Invalid token"):
        evaluator.evaluate("2 + $3")

    with pytest.raises(ValueError, match="Invalid token"):
        evaluator.evaluate("3.14.15")

    with pytest.raises(ValueError, match="Unexpected token"):
        evaluator.evaluate("1 + * 2")

    with pytest.raises(ValueError, match="Unexpected end of expression"):
        evaluator.evaluate("1 +")
```

## How it works

- **Tokenizer** scans the string into `_Token` objects: numbers matching `\d+\.\d+ | \.\d+ | \d+`, the four operators, and parentheses. Anything else (including a lone or repeated `.`) triggers `ValueError: Invalid token ... at position N`.
- **Grammar** enforces precedence:
  - `expr` handles `+` and `-` (lowest precedence),
  - `term` handles `*` and `/`,
  - `unary` handles leading `-`/`+` recursively (so `--4`, `-(2+1)`, `2 * -3` all work),
  - `primary` handles numbers and parenthesized sub-expressions.
- **Errors**: empty input is rejected up front, missing `)` is detected when a `primary` opens a group, stray `)` is detected at end-of-parse, and division checks `rhs == 0.0` before dividing.
- No `eval`, no `ast`, pure recursive descent.

Run the tests with:

```bash
pytest test_evaluator.py -v
```