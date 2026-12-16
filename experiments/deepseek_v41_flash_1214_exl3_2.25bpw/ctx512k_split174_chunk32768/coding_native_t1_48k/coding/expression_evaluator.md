# Solution

Two files: `evaluator.py` (implementation) and `test_evaluator.py` (tests).

## `evaluator.py`

```python
from typing import List


class ExpressionEvaluator:
    """Recursive-descent evaluator for simple arithmetic expressions.

    Grammar:

        expr   := term (('+' | '-') term)*
        term   := factor (('*' | '/') factor)*
        factor := '-' factor | '(' expr ')' | NUMBER

    Precedence: unary minus binds to a factor; * and / bind tighter than
    + and -. Numbers may be integer or floating point.
    """

    def __init__(self) -> None:
        """Initialize parser state."""
        self._tokens: List[str] = []
        self._pos: int = 0

    def evaluate(self, expr: str) -> float:
        """Evaluate the given expression string.

        Args:
            expr: The expression to evaluate.

        Returns:
            float: The numeric value of the expression.

        Raises:
            ValueError: On empty input, invalid tokens, mismatched
                parentheses, or division by zero.
        """
        if not isinstance(expr, str):
            raise ValueError("Expression must be a string.")
        tokens = self._tokenize(expr)
        if not tokens:
            raise ValueError("Empty expression.")
        self._tokens = tokens
        self._pos = 0
        value = self._parse_expr()
        if self._pos != len(self._tokens):
            raise ValueError(
                f"Unexpected trailing token '{self._tokens[self._pos]}' "
                f"at token index {self._pos}."
            )
        return value

    def _tokenize(self, expr: str) -> List[str]:
        """Split an expression string into number and operator tokens."""
        tokens: List[str] = []
        i = 0
        n = len(expr)
        while i < n:
            ch = expr[i]
            if ch.isspace():
                i += 1
                continue
            if ch.isdigit() or ch == '.':
                start = i
                has_digit = False
                while i < n and expr[i].isdigit():
                    has_digit = True
                    i += 1
                if i < n and expr[i] == '.':
                    i += 1
                    while i < n and expr[i].isdigit():
                        has_digit = True
                        i += 1
                if not has_digit:
                    raise ValueError(f"Invalid number token at position {start}.")
                tokens.append(expr[start:i])
            elif ch in '+-*/()':
                tokens.append(ch)
                i += 1
            else:
                raise ValueError(f"Invalid token '{ch}' at position {i}.")
        return tokens

    def _parse_expr(self) -> float:
        """Parse an addition/subtraction expression."""
        left = self._parse_term()
        while self._pos < len(self._tokens) and self._tokens[self._pos] in ('+', '-'):
            op = self._tokens[self._pos]
            self._pos += 1
            right = self._parse_term()
            left = left + right if op == '+' else left - right
        return left

    def _parse_term(self) -> float:
        """Parse a multiplication/division expression."""
        left = self._parse_factor()
        while self._pos < len(self._tokens) and self._tokens[self._pos] in ('*', '/'):
            op = self._tokens[self._pos]
            self._pos += 1
            right = self._parse_factor()
            if op == '*':
                left = left * right
            else:
                if right == 0:
                    raise ValueError("Division by zero.")
                left = left / right
        return left

    def _parse_factor(self) -> float:
        """Parse a unary minus, parenthesized expression, or number."""
        if self._pos >= len(self._tokens):
            raise ValueError("Unexpected end of expression.")
        tok = self._tokens[self._pos]
        if tok == '-':
            self._pos += 1
            return -self._parse_factor()
        if tok == '(':
            self._pos += 1
            value = self._parse_expr()
            if self._pos >= len(self._tokens) or self._tokens[self._pos] != ')':
                raise ValueError(
                    "Unmatched opening parenthesis: missing closing ')'."
                )
            self._pos += 1
            return value
        if tok == ')':
            raise ValueError(
                f"Unexpected closing parenthesis at token index {self._pos}."
            )
        if tok in ('+', '*', '/'):
            raise ValueError(
                f"Unexpected operator '{tok}' at token index {self._pos}."
            )
        try:
            value = float(tok)
        except ValueError:
            raise ValueError(
                f"Unexpected token '{tok}' at token index {self._pos}."
            )
        self._pos += 1
        return value
```

## `test_evaluator.py`

```python
import pytest
from evaluator import ExpressionEvaluator


@pytest.fixture()
def evaluator() -> ExpressionEvaluator:
    """Return a fresh ExpressionEvaluator instance."""
    return ExpressionEvaluator()


def test_basic_arithmetic(evaluator):
    """Test the four basic operators and floating-point literals."""
    assert evaluator.evaluate("1+2") == pytest.approx(3.0)
    assert evaluator.evaluate("10-4") == pytest.approx(6.0)
    assert evaluator.evaluate("3*4") == pytest.approx(12.0)
    assert evaluator.evaluate("10/4") == pytest.approx(2.5)
    assert evaluator.evaluate("3.14 + 2.86") == pytest.approx(6.0)


def test_operator_precedence(evaluator):
    """Test that * and / bind tighter than + and -."""
    assert evaluator.evaluate("2+3*4") == pytest.approx(14.0)
    assert evaluator.evaluate("2*3+4") == pytest.approx(10.0)
    assert evaluator.evaluate("10-2*3") == pytest.approx(4.0)
    assert evaluator.evaluate("10/2+3") == pytest.approx(8.0)
    assert evaluator.evaluate("2+3*4-5") == pytest.approx(9.0)


def test_parentheses(evaluator):
    """Test grouping via parentheses, including nesting."""
    assert evaluator.evaluate("(2+3)*4") == pytest.approx(20.0)
    assert evaluator.evaluate("2+(3*4)") == pytest.approx(14.0)
    assert evaluator.evaluate("((1+2)*(3+4))") == pytest.approx(21.0)
    assert evaluator.evaluate("((2))") == pytest.approx(2.0)


def test_unary_minus(evaluator):
    """Test unary minus on numbers and parenthesized expressions."""
    assert evaluator.evaluate("-3") == pytest.approx(-3.0)
    assert evaluator.evaluate("-(2+1)") == pytest.approx(-3.0)
    assert evaluator.evaluate("-2*3") == pytest.approx(-6.0)
    assert evaluator.evaluate("2*-3") == pytest.approx(-6.0)
    assert evaluator.evaluate("--3") == pytest.approx(3.0)
    assert evaluator.evaluate("-3+5") == pytest.approx(2.0)


def test_error_cases(evaluator):
    """Test that the expected error conditions raise ValueError."""
    with pytest.raises(ValueError, match="Empty expression"):
        evaluator.evaluate("")
    with pytest.raises(ValueError, match="Empty expression"):
        evaluator.evaluate("   ")

    with pytest.raises(ValueError, match="Unmatched"):
        evaluator.evaluate("(2+3")
    with pytest.raises(ValueError, match="Unexpected"):
        evaluator.evaluate("2+3)")

    with pytest.raises(ValueError, match="Division by zero"):
        evaluator.evaluate("1/0")
    with pytest.raises(ValueError, match="Division by zero"):
        evaluator.evaluate("1/(2-2)")

    with pytest.raises(ValueError, match="Invalid token"):
        evaluator.evaluate("2+abc")
    with pytest.raises(ValueError, match="Invalid token"):
        evaluator.evaluate("2#3")
```

## Notes

- **Parsing strategy:** The class implements three mutually recursive methods (`_parse_expr` → `_parse_term` → `_parse_factor`) plus a `_parse_factor` that recurses on itself for unary minus. This gives the correct precedence (`*`/`/` before `+`/`-`) without any expression-tree construction or `eval`/`ast` usage.
- **Unary minus:** Modeled with `factor := '-' factor` so `-3`, `-(2+1)`, `-2*3`, `2*-3`, and even `--3` all parse correctly. Note that unary minus binds tighter than `*` and `/`, matching conventional math notation.
- **Parentheses validation:** An opening `(` triggers a nested `_parse_expr` call; after it returns, the parser checks for the matching `)` and raises `Unmatched opening parenthesis` if it is missing. A stray `)` that appears where a factor is expected triggers `Unexpected closing parenthesis`. Any leftover tokens after the top-level parse (e.g. `2+3)`) trigger `Unexpected trailing token`.
- **Tokenization:** Numbers accept `3`, `3.14`, and `.5`; a lone `.` or malformed input raises `Invalid number token`. Unknown characters raise `Invalid token '<char>' at position <i>`.
- **Division by zero:** Checked explicitly in `_parse_term` (`if right == 0`), so both `1/0` and expressions like `1/(2-2)` raise descriptively.
- **State:** `evaluate` resets `_tokens` and `_pos` on each call, so reusing the same instance is safe for sequential calls (though not thread-safe).