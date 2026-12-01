Below is a complete recursive-descent implementation plus pytest tests.

```python
# expression_evaluator.py
from __future__ import annotations

class ExpressionEvaluator:
    """Recursive-descent evaluator for +, -, *, /, parentheses, unary minus."""

    def __init__(self) -> None:
        """Initialize evaluator state (tokens are set per evaluate call)."""
        self._tokens: list[str] = []
        self._pos: int = 0

    def evaluate(self, expr: str) -> float:
        """
        Evaluate a mathematical expression string and return a float.

        Raises:
            ValueError: On empty input, invalid tokens, mismatched parentheses,
                        division by zero, or malformed syntax.
        """
        if not isinstance(expr, str):
            raise ValueError("Expression must be a string")

        stripped = expr.strip()
        if not stripped:
            raise ValueError("Empty expression")

        self._tokens = self._tokenize(stripped)
        self._pos = 0

        result = self._parse_expression()

        if self._pos != len(self._tokens):
            token = self._tokens[self._pos]
            raise ValueError(f"Unexpected token: '{token}'")

        return result

    def _tokenize(self, expr: str) -> list[str]:
        """Convert an expression string into a list of number/operator tokens."""
        tokens: list[str] = []
        i = 0
        n = len(expr)

        while i < n:
            ch = expr[i]

            if ch.isspace():
                i += 1
                continue

            if ch in "+-*/()":
                tokens.append(ch)
                i += 1
                continue

            if ch.isdigit() or ch == ".":
                start = i
                dot_count = 0

                while i < n and (expr[i].isdigit() or expr[i] == "."):
                    if expr[i] == ".":
                        dot_count += 1
                        if dot_count > 1:
                            raise ValueError(f"Invalid number near '{expr[start:i + 1]}'")
                    i += 1

                token = expr[start:i]
                if token == ".":
                    raise ValueError("Invalid token: '.'")
                tokens.append(token)
                continue

            raise ValueError(f"Invalid token: '{ch}'")

        return tokens

    def _current(self) -> str | None:
        """Return the current token, or None if at end of input."""
        if self._pos >= len(self._tokens):
            return None
        return self._tokens[self._pos]

    def _consume(self) -> str:
        """Return the current token and advance the parser position."""
        token = self._current()
        if token is None:
            raise ValueError("Unexpected end of expression")
        self._pos += 1
        return token

    def _parse_expression(self) -> float:
        """Parse addition and subtraction (lowest precedence)."""
        value = self._parse_term()

        while self._current() in ("+", "-"):
            op = self._consume()
            right = self._parse_term()

            if op == "+":
                value += right
            else:
                value -= right

        return value

    def _parse_term(self) -> float:
        """Parse multiplication and division."""
        value = self._parse_unary()

        while self._current() in ("*", "/"):
            op = self._consume()
            right = self._parse_unary()

            if op == "*":
                value *= right
            else:
                if right == 0:
                    raise ValueError("Division by zero")
                value /= right

        return value

    def _parse_unary(self) -> float:
        """Parse unary plus/minus."""
        token = self._current()

        if token == "+":
            self._consume()
            return self._parse_unary()

        if token == "-":
            self._consume()
            return -self._parse_unary()

        return self._parse_primary()

    def _parse_primary(self) -> float:
        """Parse numbers and parenthesized expressions."""
        token = self._current()

        if token is None:
            raise ValueError("Unexpected end of expression")

        if token == "(":
            self._consume()
            value = self._parse_expression()

            if self._current() != ")":
                raise ValueError("Mismatched parentheses: missing ')'")

            self._consume()
            return value

        if token == ")":
            raise ValueError("Mismatched parentheses: unexpected ')'")

        if token in ("+", "-", "*", "/"):
            raise ValueError(f"Unexpected operator: '{token}'")

        self._consume()
        try:
            return float(token)
        except ValueError:
            raise ValueError(f"Invalid number: '{token}'") from None
```

```python
# test_expression_evaluator.py
import pytest

from expression_evaluator import ExpressionEvaluator


@pytest.fixture
def evaluator() -> ExpressionEvaluator:
    return ExpressionEvaluator()


def test_basic_arithmetic(evaluator: ExpressionEvaluator) -> None:
    assert evaluator.evaluate("2 + 3") == 5
    assert evaluator.evaluate("10 - 4") == 6
    assert evaluator.evaluate("3 * 4") == 12
    assert evaluator.evaluate("8 / 2") == 4


def test_operator_precedence(evaluator: ExpressionEvaluator) -> None:
    assert evaluator.evaluate("2 + 3 * 4") == 14
    assert evaluator.evaluate("10 - 6 / 2") == 7
    assert evaluator.evaluate("2 * 3 + 4 * 5") == 26


def test_parentheses(evaluator: ExpressionEvaluator) -> None:
    assert evaluator.evaluate("(2 + 3) * 4") == 20
    assert evaluator.evaluate("10 / (2 + 3)") == 2
    assert evaluator.evaluate("((1 + 2) * (3 + 4))") == 21


def test_unary_minus(evaluator: ExpressionEvaluator) -> None:
    assert evaluator.evaluate("-3") == -3
    assert evaluator.evaluate("-(2 + 1)") == -3
    assert evaluator.evaluate("2 * -3") == -6
    assert evaluator.evaluate("--5") == 5


def test_error_cases(evaluator: ExpressionEvaluator) -> None:
    with pytest.raises(ValueError, match="Empty expression"):
        evaluator.evaluate("   ")

    with pytest.raises(ValueError, match="Invalid token"):
        evaluator.evaluate("2 + @")

    with pytest.raises(ValueError, match="Division by zero"):
        evaluator.evaluate("5 / 0")

    with pytest.raises(ValueError, match="Mismatched parentheses"):
        evaluator.evaluate("(2 + 3")

    with pytest.raises(ValueError, match="Mismatched parentheses"):
        evaluator.evaluate("2 + 3)")
```

Run tests with:

```bash
pytest -q
```

This implementation uses a grammar equivalent to:

```text
expression -> term (('+' | '-') term)*
term       -> unary (('*' | '/') unary)*
unary      -> ('+' | '-') unary | primary
primary    -> NUMBER | '(' expression ')'
```

It does not use `eval()` or `ast.literal_eval()`.