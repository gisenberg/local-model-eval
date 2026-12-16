```python
from __future__ import annotations

import re
from typing import List, Optional, Tuple


class ExpressionEvaluator:
    """A recursive-descent parser/evaluator for arithmetic expressions.

    Supports +, -, *, / with standard precedence, parentheses, unary minus,
    and floating-point literals. Raises ValueError on malformed input.
    """

    # Token pattern: numbers (with optional decimal), operators, parens, whitespace
    _TOKEN_RE = re.compile(r"\s*(?:(\d+(?:\.\d+)?|\.\d+)|([+\-*/()]))")

    def evaluate(self, expr: str) -> float:
        """Parse and evaluate the given expression string, returning a float."""
        if not isinstance(expr, str):
            raise ValueError("Expression must be a string.")
        tokens = self._tokenize(expr)
        if not tokens:
            raise ValueError("Empty expression.")
        parser = _Parser(tokens)
        result = parser.parse()
        return float(result)

    def _tokenize(self, expr: str) -> List[str]:
        """Split the expression into a list of tokens, rejecting invalid characters."""
        tokens: List[str] = []
        pos = 0
        n = len(expr)
        while pos < n:
            m = self._TOKEN_RE.match(expr, pos)
            if not m:
                # Skip trailing whitespace
                if expr[pos:].strip() == "":
                    break
                raise ValueError(
                    f"Invalid token at position {pos}: {expr[pos:pos+10]!r}"
                )
            tokens.append(m.group(1) or m.group(2))
            pos = m.end()
        return tokens


class _Parser:
    """Internal recursive-descent parser over a token list."""

    def __init__(self, tokens: List[str]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _peek(self) -> Optional[str]:
        """Return the current token without consuming it, or None at end."""
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def _consume(self) -> str:
        """Consume and return the current token."""
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> float:
        """Parse the full expression and ensure all tokens are consumed."""
        value = self._parse_expr()
        if self.pos != len(self.tokens):
            raise ValueError(
                f"Unexpected token {self.tokens[self.pos]!r} at position {self.pos}."
            )
        return value

    def _parse_expr(self) -> float:
        """expr := term (('+' | '-') term)*"""
        value = self._parse_term()
        while self._peek() in ("+", "-"):
            op = self._consume()
            rhs = self._parse_term()
            value = value + rhs if op == "+" else value - rhs
        return value

    def _parse_term(self) -> float:
        """term := factor (('*' | '/') factor)*"""
        value = self._parse_factor()
        while self._peek() in ("*", "/"):
            op = self._consume()
            rhs = self._parse_factor()
            if op == "*":
                value = value * rhs
            else:
                if rhs == 0:
                    raise ValueError("Division by zero.")
                value = value / rhs
        return value

    def _parse_factor(self) -> float:
        """factor := '-' factor | '(' expr ')' | NUMBER"""
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression.")

        if tok == "-":
            self._consume()
            return -self._parse_factor()

        if tok == "(":
            self._consume()
            value = self._parse_expr()
            if self._peek() != ")":
                raise ValueError("Mismatched parentheses: missing closing ')'.")
            self._consume()
            return value

        if tok == ")":
            raise ValueError("Mismatched parentheses: unexpected ')'.")

        if tok in ("+", "*", "/"):
            raise ValueError(f"Unexpected operator {tok!r}.")

        # Must be a number
        self._consume()
        try:
            return float(tok)
        except ValueError:
            raise ValueError(f"Invalid number token: {tok!r}.")
```

Now the tests:

```python
import pytest
from evaluator import ExpressionEvaluator


@pytest.fixture
def ev():
    return ExpressionEvaluator()


def test_basic_arithmetic(ev):
    assert ev.evaluate("2 + 3") == 5.0
    assert ev.evaluate("10 - 4") == 6.0
    assert ev.evaluate("6 * 7") == 42.0
    assert ev.evaluate("8 / 2") == 4.0
    assert ev.evaluate("3.14 + 1.86") == pytest.approx(5.0)


def test_precedence(ev):
    assert ev.evaluate("2 + 3 * 4") == 14.0
    assert ev.evaluate("2 * 3 + 4") == 10.0
    assert ev.evaluate("10 - 2 * 3") == 4.0
    assert ev.evaluate("20 / 4 + 1") == 6.0
    assert ev.evaluate("2 + 3 * 4 - 5 / 5") == 13.0


def test_parentheses(ev):
    assert ev.evaluate("(2 + 3) * 4") == 20.0
    assert ev.evaluate("2 * (3 + 4)") == 14.0
    assert ev.evaluate("((1 + 2) * (3 + 4))") == 21.0
    assert ev.evaluate("(10 - (2 + 3)) * 2") == 10.0


def test_unary_minus(ev):
    assert ev.evaluate("-3") == -3.0
    assert ev.evaluate("-(2 + 1)") == -3.0
    assert ev.evaluate("-2 * 3") == -6.0
    assert ev.evaluate("5 + -3") == 2.0
    assert ev.evaluate("--4") == 4.0
    assert ev.evaluate("-3.5") == -3.5


def test_error_cases(ev):
    with pytest.raises(ValueError, match="Empty"):
        ev.evaluate("")
    with pytest.raises(ValueError, match="Empty"):
        ev.evaluate("   ")

    with pytest.raises(ValueError, match="Mismatched parentheses"):
        ev.evaluate("(2 + 3")
    with pytest.raises(ValueError, match="Mismatched parentheses"):
        ev.evaluate("2 + 3)")

    with pytest.raises(ValueError, match="Division by zero"):
        ev.evaluate("1 / 0")
    with pytest.raises(ValueError, match="Division by zero"):
        ev.evaluate("5 / (3 - 3)")

    with pytest.raises(ValueError, match="Invalid token"):
        ev.evaluate("2 + abc")
    with pytest.raises(ValueError, match="Invalid token"):
        ev.evaluate("2 $ 3")

    with pytest.raises(ValueError):
        ev.evaluate("2 +")
    with pytest.raises(ValueError):
        ev.evaluate("* 3")
```

### Design notes

- **Grammar** (recursive descent, one method per production):
  - `expr → term (('+'|'-') term)*`
  - `term → factor (('*'|'/') factor)*`
  - `factor → '-' factor | '(' expr ')' | NUMBER`
- **Precedence** falls out naturally: `term` binds tighter than `expr`, and `factor` handles grouping and unary minus.
- **Unary minus** is handled in `factor`, so `-2 * 3` parses as `(-2) * 3` and `-(2+1)` works because the recursive call descends into a parenthesized `expr`.
- **Division by zero** is checked explicitly before dividing (Python would raise `ZeroDivisionError`, which we convert to a descriptive `ValueError`).
- **Mismatched parentheses** are caught in two places: an unclosed `(` when `)` is missing, and a stray `)` encountered where a factor was expected.
- **Invalid tokens** are rejected during tokenization; leftover tokens after parsing (e.g. `2 +`) are caught by the final position check.
- **No `eval`/`ast`** — everything is parsed by hand.