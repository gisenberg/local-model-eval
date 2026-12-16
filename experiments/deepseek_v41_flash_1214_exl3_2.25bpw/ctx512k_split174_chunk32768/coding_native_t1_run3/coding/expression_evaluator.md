# Recursive-Descent Expression Evaluator

The grammar used by the parser:

```
expr   := term (('+' | '-') term)*
term   := factor (('*' | '/') factor)*
factor := '-' factor | '(' expr ')' | NUMBER
```

## `evaluator.py`

```python
"""Recursive-descent arithmetic expression evaluator.

Grammar:
    expr   := term (('+' | '-') term)*
    term   := factor (('*' | '/') factor)*
    factor := '-' factor | '(' expr ')' | NUMBER
"""

from typing import List, Optional, Tuple

Token = Tuple[str, str]  # (kind, text)


class ExpressionEvaluator:
    """Evaluate arithmetic expressions with +, -, *, / and parentheses."""

    def __init__(self) -> None:
        self._tokens: List[Token] = []
        self._pos: int = 0

    def evaluate(self, expr: str) -> float:
        """Parse and evaluate ``expr``, returning the numeric result as a float."""
        if not isinstance(expr, str):
            raise ValueError("Expression must be a string")
        if expr.strip() == "":
            raise ValueError("Empty expression: nothing to evaluate")

        self._tokens = self._tokenize(expr)
        self._pos = 0
        if not self._tokens:
            raise ValueError("Empty expression: nothing to evaluate")

        result = self._parse_expr()

        if self._pos != len(self._tokens):
            remaining = self._tokens[self._pos:]
            if any(tok[0] in ("(", ")") for tok in remaining):
                raise ValueError(
                    "Mismatched parentheses: unmatched trailing parenthesis"
                )
            raise ValueError(
                f"Unexpected trailing tokens after expression: {remaining!r}"
            )

        return result

    def _tokenize(self, expr: str) -> List[Token]:
        """Split ``expr`` into operator tokens and validated number literals."""
        tokens: List[Token] = []
        i: int = 0
        n: int = len(expr)

        while i < n:
            ch = expr[i]

            if ch.isspace():
                i += 1
                continue

            if ch in "+-*/()":
                tokens.append((ch, ch))
                i += 1
                continue

            if ch in "0123456789" or ch == ".":
                start = i
                while i < n and (expr[i] in "0123456789" or expr[i] == "."):
                    i += 1
                text = expr[start:i]
                try:
                    float(text)
                except ValueError:
                    raise ValueError(f"Invalid number literal: {text!r}")
                tokens.append(("NUMBER", text))
                continue

            raise ValueError(f"Invalid token: {ch!r}")

        return tokens

    def _peek(self) -> Optional[Token]:
        """Return the next token without consuming it, or None at end of input."""
        if self._pos >= len(self._tokens):
            return None
        return self._tokens[self._pos]

    def _parse_expr(self) -> float:
        """Parse an expression: term (('+' | '-') term)*."""
        value = self._parse_term()

        while True:
            tok = self._peek()
            if tok is not None and tok[0] in ("+", "-"):
                self._pos += 1
                rhs = self._parse_term()
                value = value + rhs if tok[0] == "+" else value - rhs
            else:
                break

        return value

    def _parse_term(self) -> float:
        """Parse a term: factor (('*' | '/') factor)*."""
        value = self._parse_factor()

        while True:
            tok = self._peek()
            if tok is not None and tok[0] in ("*", "/"):
                self._pos += 1
                rhs = self._parse_factor()
                if tok[0] == "*":
                    value = value * rhs
                else:
                    if rhs == 0:
                        raise ValueError("Division by zero")
                    value = value / rhs
            else:
                break

        return value

    def _parse_factor(self) -> float:
        """Parse a factor: '-' factor | '(' expr ')' | NUMBER."""
        tok = self._peek()
        if tok is None:
            raise ValueError(
                "Unexpected end of expression: expected a value"
            )

        kind, text = tok

        if kind == "-":
            self._pos += 1
            return -self._parse_factor()

        if kind == "(":
            self._pos += 1
            inner = self._parse_expr()
            closing = self._peek()
            if closing is None or closing[0] != ")":
                raise ValueError(
                    "Mismatched parentheses: expected closing ')'"
                )
            self._pos += 1
            return inner

        if kind == ")":
            raise ValueError("Mismatched parentheses: unexpected ')'")

        if kind == "NUMBER":
            self._pos += 1
            return float(text)

        raise ValueError(
            f"Unexpected token {text!r}: expected a number, '(' or unary '-'"
        )
```

## `test_evaluator.py`

```python
import pytest

from evaluator import ExpressionEvaluator


@pytest.fixture()
def evaluator() -> ExpressionEvaluator:
    return ExpressionEvaluator()


def test_basic_arithmetic(evaluator: ExpressionEvaluator) -> None:
    assert evaluator.evaluate("1 + 2") == pytest.approx(3.0)
    assert evaluator.evaluate("10 - 4") == pytest.approx(6.0)
    assert evaluator.evaluate("6 * 7") == pytest.approx(42.0)
    assert evaluator.evaluate("10 / 4") == pytest.approx(2.5)
    assert evaluator.evaluate("3.14 + 1.0") == pytest.approx(4.14)


def test_operator_precedence(evaluator: ExpressionEvaluator) -> None:
    assert evaluator.evaluate("2 + 3 * 4") == pytest.approx(14.0)
    assert evaluator.evaluate("10 - 2 * 3") == pytest.approx(4.0)
    assert evaluator.evaluate("10 / 2 + 3") == pytest.approx(8.0)
    assert evaluator.evaluate("2 * 3 - 4 / 2") == pytest.approx(4.0)


def test_parentheses_grouping(evaluator: ExpressionEvaluator) -> None:
    assert evaluator.evaluate("(2 + 3) * 4") == pytest.approx(20.0)
    assert evaluator.evaluate("2 * (3 + 4)") == pytest.approx(14.0)
    assert evaluator.evaluate("((1 + 2) * (3 + 4))") == pytest.approx(21.0)


def test_unary_minus(evaluator: ExpressionEvaluator) -> None:
    assert evaluator.evaluate("-3") == pytest.approx(-3.0)
    assert evaluator.evaluate("-(2 + 1)") == pytest.approx(-3.0)
    assert evaluator.evaluate("-2 * 3") == pytest.approx(-6.0)
    assert evaluator.evaluate("5 - -2") == pytest.approx(7.0)
    assert evaluator.evaluate("3 * -4") == pytest.approx(-12.0)


def test_error_cases(evaluator: ExpressionEvaluator) -> None:
    with pytest.raises(ValueError, match="Empty expression"):
        evaluator.evaluate("")
    with pytest.raises(ValueError, match="Empty expression"):
        evaluator.evaluate("   ")
    with pytest.raises(ValueError, match="Mismatched parentheses"):
        evaluator.evaluate("(1 + 2")
    with pytest.raises(ValueError, match="Mismatched parentheses"):
        evaluator.evaluate("1 + (2 + 3))")
    with pytest.raises(ValueError, match="Division by zero"):
        evaluator.evaluate("1 / 0")
    with pytest.raises(ValueError, match="Invalid token"):
        evaluator.evaluate("1 @ 2")
    with pytest.raises(ValueError, match="Unexpected end of expression"):
        evaluator.evaluate("2 +")
```

## Design notes

- **Precedence**: `_parse_expr` (lowest) → `_parse_term` (higher) → `_parse_factor` (highest). Loops over `*`/`/` in `_parse_term` give left-associative evaluation for equal precedence.
- **Unary minus** lives in `_parse_factor`, so it binds tighter than `*`/`/` (`-2 * 3 == -6`) and works on parenthesized groups (`-(2+1) == -3`).
- **Division by zero** checks `rhs == 0` after evaluating the divisor, so `1 / (2 - 2)` is also caught.
- **Mismatched parentheses**: a missing `)` after a group raises at parse time; an unmatched trailing `)` is caught by the final token-position check.
- **Numbers** are validated by `float(...)` in the tokenizer, so literals like `3.14`, `.5`, `2.` are accepted while `3.14.15` or `.` raise `ValueError`.
- **No `eval()` / `ast.literal_eval()`** — the parser walks the token list manually.

Run the tests with:

```bash
pip install pytest
pytest -q
```