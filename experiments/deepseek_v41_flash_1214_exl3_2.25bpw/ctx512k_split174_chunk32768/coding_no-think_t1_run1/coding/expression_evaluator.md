## `evaluator.py`

```python
"""A small recursive-descent mathematical expression evaluator."""

from __future__ import annotations

from dataclasses import dataclass


class TokenError(ValueError):
    """Raised when the input contains a token that cannot be parsed."""


@dataclass(frozen=True)
class Token:
    """A single lexical token: either a number or an operator/paren."""

    kind: str  # "NUM", "OP", "LPAREN", "RPAREN"
    value: str


class ExpressionEvaluator:
    """Evaluate arithmetic expressions using a recursive-descent parser."""

    def __init__(self) -> None:
        """Initialize the evaluator with an empty token stream."""
        self._tokens: list[Token] = []
        self._pos: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def evaluate(self, expr: str) -> float:
        """Parse and evaluate ``expr``, returning the numeric result.

        Raises:
            ValueError: For empty input, unknown tokens, mismatched
                parentheses, malformed numbers, or division by zero.
        """
        if not isinstance(expr, str):
            raise ValueError("Expression must be a string")
        stripped = expr.strip()
        if not stripped:
            raise ValueError("Expression is empty")

        self._tokens = self._tokenize(stripped)
        self._pos = 0
        result = self._parse_expr()

        if self._pos != len(self._tokens):
            raise ValueError(
                f"Unexpected trailing token {self._tokens[self._pos].value!r}"
            )
        return result

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    def _tokenize(self, expr: str) -> list[Token]:
        """Split ``expr`` into tokens, rejecting unrecognized characters."""
        tokens: list[Token] = []
        i = 0
        n = len(expr)
        while i < n:
            ch = expr[i]
            if ch.isspace():
                i += 1
                continue
            if ch in "+-*/":
                tokens.append(Token("OP", ch))
                i += 1
                continue
            if ch == "(":
                tokens.append(Token("LPAREN", ch))
                i += 1
                continue
            if ch == ")":
                tokens.append(Token("RPAREN", ch))
                i += 1
                continue
            if ch.isdigit() or ch == ".":
                start = i
                seen_dot = False
                seen_digit = False
                while i < n and (expr[i].isdigit() or expr[i] == "."):
                    if expr[i] == ".":
                        if seen_dot:
                            raise TokenError(
                                f"Malformed number near position {start}"
                            )
                        seen_dot = True
                    else:
                        seen_digit = True
                    i += 1
                if not seen_digit:
                    raise TokenError(f"Malformed number {expr[start:i]!r}")
                tokens.append(Token("NUM", expr[start:i]))
                continue
            raise TokenError(f"Invalid token {ch!r} at position {i}")
        return tokens

    # ------------------------------------------------------------------
    # Parser
    # ------------------------------------------------------------------
    def _peek(self) -> Token | None:
        """Return the current token without consuming it, or None at end."""
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def _advance(self) -> Token:
        """Consume and return the current token."""
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")
        self._pos += 1
        return tok

    def _match_op(self, *ops: str) -> bool:
        """Consume the next token if it is an operator in ``ops``."""
        tok = self._peek()
        if tok is not None and tok.kind == "OP" and tok.value in ops:
            self._pos += 1
            return True
        return False

    def _parse_expr(self) -> float:
        """Parse ``term (('+'|'-') term)*``."""
        value = self._parse_term()
        while self._match_op("+", "-"):
            op = self._tokens[self._pos - 1].value
            rhs = self._parse_term()
            if op == "+":
                value += rhs
            else:
                value -= rhs
        return value

    def _parse_term(self) -> float:
        """Parse ``factor (('*'|'/') factor)*``."""
        value = self._parse_factor()
        while self._match_op("*", "/"):
            op = self._tokens[self._pos - 1].value
            rhs = self._parse_factor()
            if op == "*":
                value *= rhs
            else:
                if rhs == 0:
                    raise ValueError("Division by zero")
                value /= rhs
        return value

    def _parse_factor(self) -> float:
        """Parse a number, a parenthesized expression, or a unary minus."""
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")

        if tok.kind == "OP" and tok.value == "-":
            self._advance()
            return -self._parse_factor()
        if tok.kind == "OP" and tok.value == "+":
            self._advance()
            return self._parse_factor()

        return self._parse_atom()

    def _parse_atom(self) -> float:
        """Parse a numeric literal or a parenthesized sub-expression."""
        tok = self._advance()

        if tok.kind == "NUM":
            try:
                return float(tok.value)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid numeric literal {tok.value!r}"
                ) from exc

        if tok.kind == "LPAREN":
            value = self._parse_expr()
            closing = self._peek()
            if closing is None or closing.kind != "RPAREN":
                raise ValueError("Mismatched parentheses: missing ')'")
            self._advance()
            return value

        if tok.kind == "RPAREN":
            raise ValueError("Mismatched parentheses: unexpected ')'")

        raise ValueError(f"Unexpected token {tok.value!r}")
```

## `test_evaluator.py`

```python
"""Tests for the ExpressionEvaluator."""

import pytest

from evaluator import ExpressionEvaluator, TokenError


@pytest.fixture
def ev() -> ExpressionEvaluator:
    """Provide a fresh evaluator instance for each test."""
    return ExpressionEvaluator()


def test_basic_arithmetic(ev: ExpressionEvaluator) -> None:
    """Simple add/subtract/multiply/divide with floats and ints."""
    assert ev.evaluate("2 + 3") == pytest.approx(5)
    assert ev.evaluate("10 - 4") == pytest.approx(6)
    assert ev.evaluate("6 * 7") == pytest.approx(42)
    assert ev.evaluate("3.14 / 2") == pytest.approx(1.57)
    assert ev.evaluate("0.1 + 0.2") == pytest.approx(0.3)


def test_precedence(ev: ExpressionEvaluator) -> None:
    """Multiplication/division bind tighter than addition/subtraction."""
    assert ev.evaluate("2 + 3 * 4") == pytest.approx(14)
    assert ev.evaluate("2 * 3 + 4") == pytest.approx(10)
    assert ev.evaluate("20 - 4 / 2") == pytest.approx(18)
    assert ev.evaluate("2 * 3 * 4") == pytest.approx(24)
    assert ev.evaluate("100 / 5 / 2") == pytest.approx(10)


def test_parentheses(ev: ExpressionEvaluator) -> None:
    """Parentheses override precedence and can nest."""
    assert ev.evaluate("(2 + 3) * 4") == pytest.approx(20)
    assert ev.evaluate("((1 + 2) * (3 + 4))") == pytest.approx(21)
    assert ev.evaluate("2 * (3 + (4 - 1))") == pytest.approx(12)


def test_unary_minus(ev: ExpressionEvaluator) -> None:
    """Unary minus works on numbers, parens, and nested expressions."""
    assert ev.evaluate("-3") == pytest.approx(-3)
    assert ev.evaluate("-(2 + 1)") == pytest.approx(-3)
    assert ev.evaluate("-2 * -3") == pytest.approx(6)
    assert ev.evaluate("5 - -2") == pytest.approx(7)
    assert ev.evaluate("--4") == pytest.approx(4)


def test_error_cases(ev: ExpressionEvaluator) -> None:
    """All error conditions raise ValueError with descriptive messages."""
    # empty / whitespace-only
    for bad in ("", "   "):
        with pytest.raises(ValueError, match="empty"):
            ev.evaluate(bad)

    # mismatched parentheses
    with pytest.raises(ValueError, match="Mismatched parentheses"):
        ev.evaluate("(2 + 3")
    with pytest.raises(ValueError, match="Mismatched parentheses"):
        ev.evaluate("2 + 3)")
    with pytest.raises(ValueError, match="Mismatched parentheses"):
        ev.evaluate("((2 + 3)")

    # division by zero (literal and computed)
    with pytest.raises(ValueError, match="Division by zero"):
        ev.evaluate("1 / 0")
    with pytest.raises(ValueError, match="Division by zero"):
        ev.evaluate("5 / (2 - 2)")

    # invalid tokens and malformed numbers
    with pytest.raises(TokenError):
        ev.evaluate("2 + $3")
    with pytest.raises(TokenError):
        ev.evaluate("2.3.4")
    with pytest.raises(TokenError):
        ev.evaluate(".")
    with pytest.raises(ValueError):
        ev.evaluate("2 +")
```

### Notes on the design

- **Precedence** is enforced by the grammar shape: `expr → term (+ | - term)*`, `term → factor (* | / factor)*`, `factor → - factor | ( expr ) | NUM`. Because `term` is parsed before `+`/`-` are handled, `*` and `/` naturally bind tighter and left-associatively.
- **Unary minus** is handled in `_parse_factor`, so it can appear at the start of any factor — including before a parenthesized group (`-(2+1)`) or before another minus (`--4`). Note that `2 * -3` also parses correctly because the `*` loop calls `_parse_factor` for the right operand.
- **Errors**: `TokenError` subclasses `ValueError`, so all abnormal inputs satisfy requirement 5. Each message identifies the specific failure (invalid character + position, malformed number, mismatched parens, division by zero, empty expression, trailing garbage).
- **No `eval`/`ast.literal_eval`**: the tokenizer and parser build the result purely from arithmetic on `float` values.
- **Type hints** are complete (`list[Token]`, `float`, `Token | None`, etc.) and every method has a docstring.