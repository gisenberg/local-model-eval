# Mathematical Expression Evaluator

## Implementation

```python
from typing import List, NamedTuple, Optional


class Token(NamedTuple):
    """A lexical token with its kind and numeric value (if any)."""
    kind: str       # 'NUM', 'OP', 'LPAREN', 'RPAREN'
    value: str      # raw text of the token


class ExpressionEvaluator:
    """Recursive-descent evaluator for arithmetic expressions.

    Supports +, -, *, /, parentheses, unary minus, and floating point
    numbers. Raises ValueError with a descriptive message for malformed
    input.
    """

    def evaluate(self, expr: str) -> float:
        """Parse and evaluate an arithmetic expression, returning a float.

        Raises ValueError on empty input, invalid tokens, mismatched
        parentheses, or division by zero.
        """
        if expr is None:
            raise ValueError("Expression is None")
        expr = expr.strip()
        if not expr:
            raise ValueError("Empty expression")

        self._tokens: List[Token] = self._tokenize(expr)
        self._pos: int = 0

        result = self._parse_expr()
        if self._pos < len(self._tokens):
            raise ValueError(
                f"Unexpected trailing token '{self._tokens[self._pos].value}'"
            )
        return result

    # ---------- Tokenizer ----------

    def _tokenize(self, expr: str) -> List[Token]:
        """Split the expression string into a list of Tokens.

        Raises ValueError for characters that are not valid in expressions.
        """
        tokens: List[Token] = []
        i = 0
        n = len(expr)
        while i < n:
            ch = expr[i]
            if ch.isspace():
                i += 1
            elif ch.isdigit() or ch == '.':
                start = i
                while i < n and (expr[i].isdigit() or expr[i] == '.'):
                    i += 1
                text = expr[start:i]
                # Validate the number: must have at least one digit and
                # at most one decimal point.
                if text.count('.') > 1 or text == '.':
                    raise ValueError(f"Invalid number token '{text}'")
                tokens.append(Token("NUM", text))
            elif ch in "+-*/":
                tokens.append(Token("OP", ch))
                i += 1
            elif ch == '(':
                tokens.append(Token("LPAREN", ch))
                i += 1
            elif ch == ')':
                tokens.append(Token("RPAREN", ch))
                i += 1
            else:
                raise ValueError(f"Invalid token '{ch}' at position {i}")
        return tokens

    # ---------- Parser helpers ----------

    def _peek(self) -> Optional[Token]:
        """Return the current token without consuming it, or None at end."""
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def _consume(self) -> Token:
        """Return the current token and advance the position."""
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    # ---------- Grammar ----------
    # expr   := term (('+' | '-') term)*
    # term   := factor (('*' | '/') factor)*
    # factor := '-' factor | number | '(' expr ')'

    def _parse_expr(self) -> float:
        """Parse an additive expression: term (('+'|'-') term)*."""
        value = self._parse_term()
        while True:
            tok = self._peek()
            if tok and tok.kind == "OP" and tok.value in ("+", "-"):
                op = self._consume().value
                rhs = self._parse_term()
                value = value + rhs if op == "+" else value - rhs
            else:
                break
        return value

    def _parse_term(self) -> float:
        """Parse a multiplicative expression: factor (('*'|'/') factor)*."""
        value = self._parse_factor()
        while True:
            tok = self._peek()
            if tok and tok.kind == "OP" and tok.value in ("*", "/"):
                op = self._consume().value
                rhs = self._parse_factor()
                if op == "*":
                    value = value * rhs
                else:
                    if rhs == 0.0:
                        raise ValueError("Division by zero")
                    value = value / rhs
            else:
                break
        return value

    def _parse_factor(self) -> float:
        """Parse a factor: unary minus, a number, or a parenthesized expr."""
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")

        if tok.kind == "OP" and tok.value == "-":
            self._consume()
            # Unary minus applies recursively, allowing e.g. '--3' or '-(...)'
            return -self._parse_factor()

        if tok.kind == "OP" and tok.value == "+":
            # Unary plus is harmless; consume and continue
            self._consume()
            return self._parse_factor()

        if tok.kind == "NUM":
            self._consume()
            try:
                return float(tok.value)
            except ValueError:
                raise ValueError(f"Invalid number token '{tok.value}'")

        if tok.kind == "LPAREN":
            self._consume()
            value = self._parse_expr()
            closing = self._peek()
            if closing is None or closing.kind != "RPAREN":
                raise ValueError("Mismatched parentheses: missing ')'")
            self._consume()
            return value

        raise ValueError(f"Unexpected token '{tok.value}'")
```

## Test suite (`test_evaluator.py`)

```python
import pytest
from evaluator import ExpressionEvaluator


@pytest.fixture
def evaluator() -> ExpressionEvaluator:
    """Provide a fresh ExpressionEvaluator for each test."""
    return ExpressionEvaluator()


def test_basic_arithmetic(evaluator):
    """Basic +, -, *, / on simple numbers."""
    assert evaluator.evaluate("2 + 3") == 5.0
    assert evaluator.evaluate("7 - 4") == 3.0
    assert evaluator.evaluate("6 * 7") == 42.0
    assert evaluator.evaluate("9 / 2") == 4.5
    assert evaluator.evaluate("3.14 + 1") == pytest.approx(4.14)


def test_operator_precedence(evaluator):
    """Multiplication and division bind tighter than + and -."""
    assert evaluator.evaluate("2 + 3 * 4") == 14.0
    assert evaluator.evaluate("2 * 3 + 4") == 10.0
    assert evaluator.evaluate("10 - 2 * 3") == 4.0
    assert evaluator.evaluate("10 / 2 + 3") == 8.0
    assert evaluator.evaluate("2 * 3 * 4") == 24.0


def test_parentheses(evaluator):
    """Parentheses override default precedence."""
    assert evaluator.evaluate("(2 + 3) * 4") == 20.0
    assert evaluator.evaluate("2 * (3 + 4)") == 14.0
    assert evaluator.evaluate("((1 + 2) * (3 + 4))") == 21.0
    assert evaluator.evaluate("(10) / (2 + 3)") == 2.0


def test_unary_minus(evaluator):
    """Unary minus works on numbers, expressions, and groups."""
    assert evaluator.evaluate("-3") == -3.0
    assert evaluator.evaluate("-(2 + 1)") == -3.0
    assert evaluator.evaluate("2 * -3") == -6.0
    assert evaluator.evaluate("-2 + 5") == 3.0
    assert evaluator.evaluate("-(3 * (4 - 1))") == -9.0


def test_error_cases(evaluator):
    """Malformed input and division by zero raise ValueError."""
    # Empty / whitespace
    with pytest.raises(ValueError, match="Empty expression"):
        evaluator.evaluate("")
    with pytest.raises(ValueError, match="Empty expression"):
        evaluator.evaluate("   ")

    # Mismatched parentheses
    with pytest.raises(ValueError, match="mismatched parentheses"):
        evaluator.evaluate("(2 + 3")
    with pytest.raises(ValueError, match="unexpected|mismatched"):
        evaluator.evaluate("2 + 3)")

    # Division by zero
    with pytest.raises(ValueError, match="Division by zero"):
        evaluator.evaluate("1 / 0")
    with pytest.raises(ValueError, match="Division by zero"):
        evaluator.evaluate("(4 + 0) / (2 - 2)")

    # Invalid tokens
    with pytest.raises(ValueError, match="Invalid token"):
        evaluator.evaluate("2 + abc")
    with pytest.raises(ValueError, match="Invalid token"):
        evaluator.evaluate("2 $ 3")
    with pytest.raises(ValueError, match="Invalid number"):
        evaluator.evaluate("3.4.5")
```

## Design notes

- **Precedence** is handled by the grammar layering: `expr` → `term` → `factor`. Multiplicative ops are parsed inside `_parse_term`, so they bind before additive ops in `_parse_expr`.
- **Unary minus** is handled in `_parse_factor` by recursing on the factor itself — which means `-(2+1)`, `-3`, `--3`, and `2 * -3` all work without a special case.
- **Parentheses** are validated structurally in `_parse_factor`; an unmatched `(` raises immediately. A stray `)` at top level leaves a trailing token which the `evaluate()` post-check rejects.
- **Division by zero** is detected at evaluation time using the actual parsed divisor, so even `(2 - 2)` in the denominator is caught.
- **No `eval()` / `ast`** — everything goes through the hand-written tokenizer and recursive-descent parser.
- Tokens are a `NamedTuple` for readability and type safety; `_pos` is an instance attribute updated during parsing (freshly reset per `evaluate()` call).