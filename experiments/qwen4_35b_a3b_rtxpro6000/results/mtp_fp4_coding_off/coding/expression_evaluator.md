# Mathematical Expression Evaluator

## Implementation

```python
"""
ExpressionEvaluator: A recursive descent parser for mathematical expressions.

Grammar (in BNF-like notation):
    expression  -> term (('+' | '-') term)*
    term        -> factor (('*' | '/') factor)*
    factor      -> ('+' | '-') factor | atom
    atom        -> NUMBER | '(' expression ')'
"""

from __future__ import annotations

import re
from typing import List, Tuple


class ExpressionEvaluator:
    """Evaluates mathematical expression strings using recursive descent parsing.

    Supports:
        - Binary operators: +, -, *, /
        - Parentheses for grouping
        - Unary plus/minus
        - Floating-point and integer literals

    Raises:
        ValueError: On empty expressions, mismatched parentheses,
                    division by zero, or invalid tokens.
    """

    # Regex patterns for tokenization
    _NUMBER_RE: re.Pattern[str] = re.compile(r"\d+\.?\d*|\.\d+")
    _OPERATOR_RE: re.Pattern[str] = re.compile(r"[+\-*/()]")

    def evaluate(self, expr: str) -> float:
        """Parse and evaluate a mathematical expression string.

        Args:
            expr: A string containing a valid mathematical expression.

        Returns:
            The numeric result as a float.

        Raises:
            ValueError: If the expression is empty, contains invalid tokens,
                        has mismatched parentheses, or divides by zero.
        """
        if not expr or not expr.strip():
            raise ValueError("Expression cannot be empty")

        tokens: List[Tuple[str, str]] = self._tokenize(expr)
        if not tokens:
            raise ValueError("Expression cannot be empty")

        self._pos: int = 0
        self._tokens: List[Tuple[str, str]] = tokens
        result: float = self._parse_expression()

        # Ensure the entire expression was consumed
        if self._pos < len(self._tokens):
            tok_type, tok_value = self._tokens[self._pos]
            raise ValueError(
                f"Unexpected token '{tok_value}' at position {self._pos}"
            )

        return result

    # ------------------------------------------------------------------ #
    #  Tokenizer                                                          #
    # ------------------------------------------------------------------ #

    def _tokenize(self, expr: str) -> List[Tuple[str, str]]:
        """Convert an expression string into a list of (type, value) tokens.

        Token types are 'NUMBER' or 'OPERATOR'.

        Args:
            expr: The raw expression string.

        Returns:
            A list of token tuples.

        Raises:
            ValueError: If an unrecognized character is encountered.
        """
        tokens: List[Tuple[str, str]] = []
        i: int = 0
        n: int = len(expr)

        while i < n:
            # Skip whitespace
            if expr[i].isspace():
                i += 1
                continue

            # Try to match a number
            match: re.Match[str] | None = self._NUMBER_RE.match(expr, i)
            if match:
                tokens.append(("NUMBER", match.group()))
                i = match.end()
                continue

            # Try to match an operator / parenthesis
            match = self._OPERATOR_RE.match(expr, i)
            if match:
                tokens.append(("OPERATOR", match.group()))
                i = match.end()
                continue

            # Nothing matched — invalid character
            raise ValueError(
                f"Invalid character '{expr[i]}' at position {i}"
            )

        return tokens

    # ------------------------------------------------------------------ #
    #  Parser helpers                                                     #
    # ------------------------------------------------------------------ #

    def _current_token(self) -> Tuple[str, str] | None:
        """Return the current token, or None if we've reached the end.

        Returns:
            A (type, value) tuple or None.
        """
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def _peek(self) -> str | None:
        """Return the value of the current token, or None at end.

        Returns:
            The token value string, or None.
        """
        tok = self._current_token()
        return tok[1] if tok else None

    def _advance(self) -> Tuple[str, str]:
        """Consume and return the current token, advancing the position.

        Returns:
            The consumed (type, value) tuple.

        Raises:
            ValueError: If there are no more tokens to consume.
        """
        if self._pos >= len(self._tokens):
            raise ValueError("Unexpected end of expression")
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    # ------------------------------------------------------------------ #
    #  Recursive descent rules                                            #
    # ------------------------------------------------------------------ #

    def _parse_expression(self) -> float:
        """Parse an expression: term (('+' | '-') term)*.

        This is the lowest-precedence rule and handles addition/subtraction.

        Returns:
            The evaluated result as a float.
        """
        result: float = self._parse_term()

        while True:
            tok = self._current_token()
            if tok and tok[0] == "OPERATOR" and tok[1] in ("+", "-"):
                op: str = self._advance()[1]
                rhs: float = self._parse_term()
                if op == "+":
                    result += rhs
                else:
                    result -= rhs
            else:
                break

        return result

    def _parse_term(self) -> float:
        """Parse a term: factor (('*' | '/') factor)*.

        Handles multiplication and division (higher precedence than +/−).

        Returns:
            The evaluated result as a float.

        Raises:
            ValueError: If a division by zero is attempted.
        """
        result: float = self._parse_factor()

        while True:
            tok = self._current_token()
            if tok and tok[0] == "OPERATOR" and tok[1] in ("*", "/"):
                op: str = self._advance()[1]
                rhs: float = self._parse_factor()
                if op == "*":
                    result *= rhs
                else:
                    if rhs == 0.0:
                        raise ValueError("Division by zero")
                    result /= rhs
            else:
                break

        return result

    def _parse_factor(self) -> float:
        """Parse a factor: ('+' | '-') factor | atom.

        Handles unary plus and minus, then delegates to atom.

        Returns:
            The evaluated result as a float.
        """
        tok = self._current_token()
        if tok and tok[0] == "OPERATOR" and tok[1] in ("+", "-"):
            op: str = self._advance()[1]
            value: float = self._parse_factor()
            return -value if op == "-" else value

        return self._parse_atom()

    def _parse_atom(self) -> float:
        """Parse an atom: NUMBER | '(' expression ')'.

        The base case of the recursive descent parser.

        Returns:
            The numeric value of the atom.

        Raises:
            ValueError: On unexpected tokens or mismatched parentheses.
        """
        tok = self._current_token()

        if tok is None:
            raise ValueError("Unexpected end of expression")

        # --- Number literal ---
        if tok[0] == "NUMBER":
            return float(self._advance()[1])

        # --- Parenthesized expression ---
        if tok[0] == "OPERATOR" and tok[1] == "(":
            self._advance()  # consume '('
            result: float = self._parse_expression()

            closing = self._current_token()
            if closing is None:
                raise ValueError("Mismatched parentheses: missing closing ')'")
            if closing[0] != "OPERATOR" or closing[1] != ")":
                raise ValueError(
                    f"Mismatched parentheses: expected ')', got '{closing[1]}'"
                )
            self._advance()  # consume ')'
            return result

        # --- Anything else is invalid ---
        raise ValueError(
            f"Unexpected token '{tok[1]}'"
        )
```

## Tests

```python
"""Pytest suite for ExpressionEvaluator."""

import pytest
from expression_evaluator import ExpressionEvaluator


@pytest.fixture
def evaluator() -> ExpressionEvaluator:
    """Provide a fresh ExpressionEvaluator instance for each test."""
    return ExpressionEvaluator()


class TestBasicArithmetic:
    """Test simple arithmetic without precedence or grouping."""

    def test_addition_and_subtraction(self, evaluator: ExpressionEvaluator) -> None:
        assert evaluator.evaluate("3 + 4") == 7.0
        assert evaluator.evaluate("10 - 3") == 7.0
        assert evaluator.evaluate("1.5 + 2.5") == 4.0

    def test_multiplication_and_division(self, evaluator: ExpressionEvaluator) -> None:
        assert evaluator.evaluate("6 * 7") == 42.0
        assert evaluator.evaluate("15 / 4") == 3.75
        assert evaluator.evaluate("3.14 * 2.0") == pytest.approx(6.28)


class TestOperatorPrecedence:
    """Test that * and / bind tighter than + and -."""

    def test_mul_before_add(self, evaluator: ExpressionEvaluator) -> None:
        # 2 + 3 * 4 should be 14, not 20
        assert evaluator.evaluate("2 + 3 * 4") == 14.0

    def test_div_before_sub(self, evaluator: ExpressionEvaluator) -> None:
        # 10 - 6 / 2 should be 7, not 2
        assert evaluator.evaluate("10 - 6 / 2") == 7.0

    def test_complex_precedence(self, evaluator: ExpressionEvaluator) -> None:
        # 2 + 3 * 4 - 6 / 3  =>  2 + 12 - 2  =>  12
        assert evaluator.evaluate("2 + 3 * 4 - 6 / 3") == 12.0


class TestParentheses:
    """Test grouping with parentheses."""

    def test_simple_grouping(self, evaluator: ExpressionEvaluator) -> None:
        # (2 + 3) * 4 should be 20, not 14
        assert evaluator.evaluate("(2 + 3) * 4") == 20.0

    def test_nested_grouping(self, evaluator: ExpressionEvaluator) -> None:
        # ((1 + 2) * (3 + 4)) => 3 * 7 => 21
        assert evaluator.evaluate("((1 + 2) * (3 + 4))") == 21.0

    def test_parentheses_override_precedence(self, evaluator: ExpressionEvaluator) -> None:
        # 2 * (3 + 4) * 5 => 2 * 7 * 5 => 70
        assert evaluator.evaluate("2 * (3 + 4) * 5") == 70.0


class TestUnaryMinus:
    """Test unary minus and plus."""

    def test_unary_minus_number(self, evaluator: ExpressionEvaluator) -> None:
        assert evaluator.evaluate("-3") == -3.0
        assert evaluator.evaluate("-3 + 5") == 2.0

    def test_unary_minus_parenthesized(self, evaluator: ExpressionEvaluator) -> None:
        # -(2 + 1) => -3
        assert evaluator.evaluate("-(2 + 1)") == -3.0

    def test_double_unary_minus(self, evaluator: ExpressionEvaluator) -> None:
        # --3 => 3
        assert evaluator.evaluate("--3") == 3.0

    def test_unary_minus_in_expression(self, evaluator: ExpressionEvaluator) -> None:
        # 3 * -2 + 1 => -6 + 1 => -5
        assert evaluator.evaluate("3 * -2 + 1") == -5.0


class TestErrorCases:
    """Test that invalid inputs raise ValueError with descriptive messages."""

    def test_empty_expression(self, evaluator: ExpressionEvaluator) -> None:
        with pytest.raises(ValueError, match="empty"):
            evaluator.evaluate("")

    def test_whitespace_only(self, evaluator: ExpressionEvaluator) -> None:
        with pytest.raises(ValueError, match="empty"):
            evaluator.evaluate("   ")

    def test_mismatched_parentheses(self, evaluator: ExpressionEvaluator) -> None:
        with pytest.raises(ValueError, match="[Mm]ismatched parentheses"):
            evaluator.evaluate("(2 + 3")

    def test_extra_closing_paren(self, evaluator: ExpressionEvaluator) -> None:
        with pytest.raises(ValueError, match="[Mm]ismatched parentheses"):
            evaluator.evaluate("2 + 3)")

    def test_division_by_zero(self, evaluator: ExpressionEvaluator) -> None:
        with pytest.raises(ValueError, match="[Dd]ivision by zero"):
            evaluator.evaluate("10 / 0")

    def test_division_by_zero_computed(self, evaluator: ExpressionEvaluator) -> None:
        with pytest.raises(ValueError, match="[Dd]ivision by zero"):
            evaluator.evaluate("5 / (3 - 3)")

    def test_invalid_characters(self, evaluator: ExpressionEvaluator) -> None:
        with pytest.raises(ValueError, match="Invalid character"):
            evaluator.evaluate("2 & 3")

    def test_invalid_token_in_expression(self, evaluator: ExpressionEvaluator) -> None:
        with pytest.raises(ValueError, match="Unexpected token"):
            evaluator.evaluate("2 + + * 3")
```

## How It Works

The parser follows a classic **recursive descent** structure where each grammar rule maps to a method:

```
expression  →  term (('+' | '-') term)*          ← lowest precedence
term        →  factor (('*' | '/') factor)*       ← higher precedence
factor      →  ('+' | '-') factor | atom          ← unary operators
atom        →  NUMBER | '(' expression ')'        ← base cases
```

**Tokenization** converts the raw string into `(type, value)` pairs using regex. The **parser** then walks these tokens left-to-right, calling the appropriate rule method at each level. Because `expression` calls `term` which calls `factor` which calls `atom`, multiplication naturally binds tighter than addition — no precedence table needed.

**Key design decisions:**
- Unary minus is handled in `_parse_factor` by recursively calling itself, so `--3` correctly yields `3`
- Division by zero is checked at the point of division, including computed zeros like `5 / (3 - 3)`
- After parsing, we verify all tokens were consumed to catch trailing garbage like `2 + 3)`