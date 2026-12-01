Below is a complete recursive-descent expression evaluator plus pytest tests.

```python
from __future__ import annotations

from typing import Optional


class ExpressionEvaluator:
    """
    Evaluates arithmetic expressions using a recursive descent parser.

    Supported:
    - Binary operators: +, -, *, /
    - Parentheses: (, )
    - Unary minus: -3, -(2 + 1)
    - Floating point numbers: 3.14, .5, 1., 1e-3

    Grammar:
        expression   := term (('+' | '-') term)*
        term         := factor (('*' | '/') factor)*
        factor       := ('+' | '-') factor | primary
        primary      := NUMBER | '(' expression ')'
    """

    def evaluate(self, expr: str) -> float:
        """
        Evaluate a mathematical expression string and return its float value.

        Args:
            expr: The expression to evaluate.

        Returns:
            The evaluated result as a float.

        Raises:
            ValueError: If the expression is empty, contains invalid tokens,
                has mismatched parentheses, or attempts division by zero.
        """
        if expr is None or expr.strip() == "":
            raise ValueError("Empty expression")

        self._text: str = expr
        self._pos: int = 0

        result: float = self._expression()

        self._skip_whitespace()
        if self._pos != len(self._text):
            char: str = self._text[self._pos]
            raise ValueError(f"Invalid token '{char}' at position {self._pos}")

        return result

    def _expression(self) -> float:
        """
        Parse addition and subtraction.

        expression := term (('+' | '-') term)*
        """
        value: float = self._term()

        while True:
            self._skip_whitespace()
            char: Optional[str] = self._peek()

            if char == "+":
                self._advance()
                right: float = self._term()
                value += right
            elif char == "-":
                self._advance()
                right = self._term()
                value -= right
            else:
                break

        return value

    def _term(self) -> float:
        """
        Parse multiplication and division.

        term := factor (('*' | '/') factor)*
        """
        value: float = self._factor()

        while True:
            self._skip_whitespace()
            char: Optional[str] = self._peek()

            if char == "*":
                self._advance()
                right: float = self._factor()
                value *= right
            elif char == "/":
                self._advance()
                right = self._factor()
                if right == 0:
                    raise ValueError("Division by zero")
                value /= right
            else:
                break

        return value

    def _factor(self) -> float:
        """
        Parse unary plus/minus and primary values.

        factor := ('+' | '-') factor | primary
        """
        self._skip_whitespace()
        char: Optional[str] = self._peek()

        if char == "+":
            self._advance()
            return self._factor()

        if char == "-":
            self._advance()
            return -self._factor()

        return self._primary()

    def _primary(self) -> float:
        """
        Parse numbers and parenthesized expressions.

        primary := NUMBER | '(' expression ')'
        """
        self._skip_whitespace()
        char: Optional[str] = self._peek()

        if char is None:
            raise ValueError("Unexpected end of expression")

        if char == "(":
            self._advance()
            value: float = self._expression()

            self._skip_whitespace()
            if self._peek() != ")":
                raise ValueError("Mismatched parentheses: missing ')'")

            self._advance()
            return value

        if char.isdigit() or char == ".":
            return self._number()

        raise ValueError(f"Invalid token '{char}' at position {self._pos}")

    def _number(self) -> float:
        """
        Parse a floating point number from the current position.

        Supports forms like: 123, 3.14, .5, 1., 1e-3, 2E+4.
        """
        start: int = self._pos
        seen_digit: bool = False
        seen_dot: bool = False
        seen_exp: bool = False

        while self._pos < len(self._text):
            char: str = self._text[self._pos]

            if char.isdigit():
                seen_digit = True
                self._advance()
            elif char == "." and not seen_dot and not seen_exp:
                seen_dot = True
                self._advance()
            elif char in "eE" and seen_digit and not seen_exp:
                seen_exp = True
                self._advance()

                if self._peek() in ("+", "-"):
                    self._advance()

                if self._peek() is None or not self._peek().isdigit():
                    raise ValueError("Invalid number format")
            else:
                break

        token: str = self._text[start:self._pos]

        if not seen_digit:
            raise ValueError(f"Invalid number '{token}' at position {start}")

        try:
            return float(token)
        except ValueError:
            raise ValueError(f"Invalid number '{token}' at position {start}") from None

    def _peek(self) -> Optional[str]:
        """
        Return the current character without advancing, or None at end.
        """
        if self._pos >= len(self._text):
            return None
        return self._text[self._pos]

    def _advance(self) -> None:
        """
        Advance the current position by one character.
        """
        self._pos += 1

    def _skip_whitespace(self) -> None:
        """
        Skip whitespace characters from the current position.
        """
        while self._pos < len(self._text) and self._text[self._pos].isspace():
            self._advance()
```

### `test_expression_evaluator.py`

```python
import pytest

from expression_evaluator import ExpressionEvaluator


@pytest.fixture
def evaluator() -> ExpressionEvaluator:
    return ExpressionEvaluator()


def test_basic_arithmetic(evaluator: ExpressionEvaluator) -> None:
    assert evaluator.evaluate("2 + 3") == 5
    assert evaluator.evaluate("10 - 4") == 6
    assert evaluator.evaluate("6 * 7") == 42
    assert evaluator.evaluate("8 / 2") == 4
    assert evaluator.evaluate("3.5 + 1.25") == 4.75


def test_operator_precedence(evaluator: ExpressionEvaluator) -> None:
    assert evaluator.evaluate("2 + 3 * 4") == 14
    assert evaluator.evaluate("10 - 6 / 2") == 7
    assert evaluator.evaluate("2 * 3 + 4 * 5") == 26


def test_parentheses(evaluator: ExpressionEvaluator) -> None:
    assert evaluator.evaluate("(2 + 3) * 4") == 20
    assert evaluator.evaluate("10 - (6 / 2)") == 7
    assert evaluator.evaluate("((1 + 2) * (3 + 4))") == 21


def test_unary_minus(evaluator: ExpressionEvaluator) -> None:
    assert evaluator.evaluate("-3") == -3
    assert evaluator.evaluate("-(2 + 1)") == -3
    assert evaluator.evaluate("5 * -2") == -10
    assert evaluator.evaluate("--4") == 4


def test_error_cases(evaluator: ExpressionEvaluator) -> None:
    with pytest.raises(ValueError, match="Empty expression"):
        evaluator.evaluate("   ")

    with pytest.raises(ValueError, match="Division by zero"):
        evaluator.evaluate("5 / 0")

    with pytest.raises(ValueError, match="Invalid token"):
        evaluator.evaluate("2 + @")

    with pytest.raises(ValueError, match="Mismatched parentheses"):
        evaluator.evaluate("(2 + 3")

    with pytest.raises(ValueError, match="Mismatched parentheses"):
        evaluator.evaluate("2 + 3)")
```

Run the tests with:

```bash
pytest -q
```