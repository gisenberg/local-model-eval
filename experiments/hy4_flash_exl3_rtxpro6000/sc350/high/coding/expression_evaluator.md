I'll build a mathematical expression evaluator using a recursive descent parser. Let me implement this step by step:

```python
import re
from typing import List, Union, Optional

class ExpressionEvaluator:
    """
    A mathematical expression evaluator using recursive descent parsing.
    Supports basic arithmetic operations, parentheses, unary minus, and floating point numbers.
    """
    
    def __init__(self) -> None:
        """Initialize the ExpressionEvaluator."""
        self.tokens: List[str] = []
        self.current_position: int = 0
    
    def evaluate(self, expr: str) -> float:
        """
        Evaluate a mathematical expression string.
        
        Args:
            expr: The mathematical expression to evaluate
            
        Returns:
            The result of the evaluation as a float
            
        Raises:
            ValueError: For invalid expressions, mismatched parentheses, 
                       division by zero, or invalid tokens
        """
        if not expr or expr.strip() == "":
            raise ValueError("Empty expression")
        
        self.tokens = self._tokenize(expr)
        self.current_position = 0
        
        if not self.tokens:
            raise ValueError("Empty expression")
        
        result = self._parse_expression()
        
        if self.current_position < len(self.tokens):
            raise ValueError(f"Unexpected token: {self.tokens[self.current_position]}")
        
        return result
    
    def _tokenize(self, expr: str) -> List[str]:
        """
        Tokenize the input expression string.
        
        Args:
            expr: The expression string to tokenize
            
        Returns:
            List of tokens
            
        Raises:
            ValueError: For invalid tokens
        """
        tokens: List[str] = []
        i = 0
        
        while i < len(expr):
            char = expr[i]
            
            if char.isspace():
                i += 1
                continue
            
            if char in '+-*/()':
                tokens.append(char)
                i += 1
                continue
            
            if char.isdigit() or char == '.':
                # Parse number (integer or float)
                start = i
                dot_count = 0
                
                while i < len(expr) and (expr[i].isdigit() or expr[i] == '.'):
                    if expr[i] == '.':
                        dot_count += 1
                        if dot_count > 1:
                            raise ValueError(f"Invalid number format at position {i}")
                    i += 1
                
                number = expr[start:i]
                if number == '.':
                    raise ValueError(f"Invalid number format at position {start}")
                
                tokens.append(number)
                continue
            
            raise ValueError(f"Invalid token '{char}' at position {i}")
        
        return tokens
    
    def _parse_expression(self) -> float:
        """
        Parse an expression (handles + and - operations).
        
        Returns:
            The result of the expression
            
        Raises:
            ValueError: For invalid syntax
        """
        result = self._parse_term()
        
        while (self.current_position < len(self.tokens) and 
               self.tokens[self.current_position] in ['+', '-']):
            operator = self.tokens[self.current_position]
            self.current_position += 1
            
            right = self._parse_term()
            
            if operator == '+':
                result += right
            else:
                result -= right
        
        return result
    
    def _parse_term(self) -> float:
        """
        Parse a term (handles * and / operations).
        
        Returns:
            The result of the term
            
        Raises:
            ValueError: For division by zero or invalid syntax
        """
        result = self._parse_factor()
        
        while (self.current_position < len(self.tokens) and 
               self.tokens[self.current_position] in ['*', '/']):
            operator = self.tokens[self.current_position]
            self.current_position += 1
            
            right = self._parse_factor()
            
            if operator == '*':
                result *= right
            else:
                if right == 0:
                    raise ValueError("Division by zero")
                result /= right
        
        return result
    
    def _parse_factor(self) -> float:
        """
        Parse a factor (handles numbers, parentheses, and unary minus).
        
        Returns:
            The result of the factor
            
        Raises:
            ValueError: For mismatched parentheses or invalid syntax
        """
        if self.current_position >= len(self.tokens):
            raise ValueError("Unexpected end of expression")
        
        token = self.tokens[self.current_position]
        
        if token == '-':
            # Unary minus
            self.current_position += 1
            return -self._parse_factor()
        
        if token == '+':
            # Unary plus
            self.current_position += 1
            return self._parse_factor()
        
        if token == '(':
            self.current_position += 1
            result = self._parse_expression()
            
            if (self.current_position >= len(self.tokens) or 
                self.tokens[self.current_position] != ')'):
                raise ValueError("Mismatched parentheses: missing closing parenthesis")
            
            self.current_position += 1
            return result
        
        if token == ')':
            raise ValueError("Mismatched parentheses: unexpected closing parenthesis")
        
        # Must be a number
        try:
            self.current_position += 1
            return float(token)
        except ValueError:
            raise ValueError(f"Invalid number: {token}")
```

Now let me write the pytest tests:

```python
import pytest

class TestExpressionEvaluator:
    """Test cases for ExpressionEvaluator class."""
    
    def setup_method(self) -> None:
        """Set up test fixtures before each test method."""
        self.evaluator = ExpressionEvaluator()
    
    def test_basic_arithmetic(self) -> None:
        """Test basic arithmetic operations (+, -, *, /)."""
        assert self.evaluator.evaluate("2 + 3") == 5.0
        assert self.evaluator.evaluate("10 - 4") == 6.0
        assert self.evaluator.evaluate("3 * 4") == 12.0
        assert self.evaluator.evaluate("8 / 2") == 4.0
        assert self.evaluator.evaluate("3.5 + 1.5") == 5.0
    
    def test_operator_precedence(self) -> None:
        """Test correct operator precedence (PEMDAS)."""
        assert self.evaluator.evaluate("2 + 3 * 4") == 14.0  # 2 + (3 * 4)
        assert self.evaluator.evaluate("(2 + 3) * 4") == 20.0  # (2 + 3) * 4
        assert self.evaluator.evaluate("8 / 2 + 1") == 5.0  # (8 / 2) + 1
        assert self.evaluator.evaluate("2 * 3 + 4 * 5") == 26.0  # (2*3) + (4*5)
        assert self.evaluator.evaluate("10 - 6 / 2") == 7.0  # 10 - (6/2)
    
    def test_parentheses(self) -> None:
        """Test parentheses for grouping."""
        assert self.evaluator.evaluate("(2 + 3) * 4") == 20.0
        assert self.evaluator.evaluate("2 * (3 + 4)") == 14.0
        assert self.evaluator.evaluate("((2 + 3) * 4) - 5") == 15.0
        assert self.evaluator.evaluate("(10 - 2) / (3 + 1)") == 2.0
        assert self.evaluator.evaluate("((1))") == 1.0
    
    def test_unary_minus(self) -> None:
        """Test unary minus operations."""
        assert self.evaluator.evaluate("-3") == -3.0
        assert self.evaluator.evaluate("-(2 + 1)") == -3.0
        assert self.evaluator.evaluate("5 + (-3)") == 2.0
        assert self.evaluator.evaluate("5 - (-3)") == 8.0
        assert self.evaluator.evaluate("-(-(-5))") == -5.0
        assert self.evaluator.evaluate("2 * -3") == -6.0
        assert self.evaluator.evaluate("+5") == 5.0  # unary plus
    
    def test_error_cases(self) -> None:
        """Test error handling for invalid expressions."""
        # Empty expressions
        with pytest.raises(ValueError, match="Empty expression"):
            self.evaluator.evaluate("")
        with pytest.raises(ValueError, match="Empty expression"):
            self.evaluator.evaluate("   ")
        
        # Division by zero
        with pytest.raises(ValueError, match="Division by zero"):
            self.evaluator.evaluate("5 / 0")
        with pytest.raises(ValueError, match="Division by zero"):
            self.evaluator.evaluate("10 / (3 - 3)")
        
        # Mismatched parentheses
        with pytest.raises(ValueError, match="Mismatched parentheses"):
            self.evaluator.evaluate("(2 + 3")
        with pytest.raises(ValueError, match="Mismatched parentheses"):
            self.evaluator.evaluate("2 + 3)")
        with pytest.raises(ValueError, match="Mismatched parentheses"):
            self.evaluator.evaluate("((2 + 3)")
        
        # Invalid tokens
        with pytest.raises(ValueError, match="Invalid token"):
            self.evaluator.evaluate("2 + abc")
        with pytest.raises(ValueError, match="Invalid token"):
            self.evaluator.evaluate("2 @ 3")
        
        # Invalid number format
        with pytest.raises(ValueError, match="Invalid number format"):
            self.evaluator.evaluate("1.2.3")
        with pytest.raises(ValueError, match="Invalid number format"):
            self.evaluator.evaluate(".")
        
        # Unexpected end of expression
        with pytest.raises(ValueError, match="Unexpected end of expression"):
            self.evaluator.evaluate("2 +")
        with pytest.raises(ValueError, match="Unexpected end of expression"):
            self.evaluator.evaluate("2 *")

# Additional comprehensive tests
def test_floating_point_operations() -> None:
    """Test floating point number operations."""
    evaluator = ExpressionEvaluator()
    assert abs(evaluator.evaluate("3.14 + 2.86") - 6.0) < 1e-10
    assert abs(evaluator.evaluate("0.1 + 0.2") - 0.3) < 1e-10
    assert abs(evaluator.evaluate("3.14159 * 2") - 6.28318) < 1e-10

def test_complex_expressions() -> None:
    """Test complex nested expressions."""
    evaluator = ExpressionEvaluator()
    assert evaluator.evaluate("2 + 3 * (4 - 1) / 2") == 6.5
    assert evaluator.evaluate("((2 + 3) * (4 - 1)) / 3") == 5.0
    assert evaluator.evaluate("-(-(2 + 3)) * 2") == 10.0

def test_whitespace_handling() -> None:
    """Test that whitespace is properly handled."""
    evaluator = ExpressionEvaluator()
    assert evaluator.evaluate("  2   +   3  ") == 5.0
    assert evaluator.evaluate("\t2\t*\t3\t") == 6.0
    assert evaluator.evaluate("( 2 + 3 ) * 4") == 20.0

if __name__ == "__main__":
    pytest.main([__file__])
```

Let me also create a simple demo to show how it works:

```python
def demo() -> None:
    """Demonstrate the ExpressionEvaluator functionality."""
    evaluator = ExpressionEvaluator()
    
    test_expressions = [
        "2 + 3 * 4",
        "(2 + 3) * 4", 
        "-(2 + 1)",
        "3.14 * 2",
        "10 / 2 + 3",
        "-(-5)",
        "((2 + 3) * 4) / 2"
    ]
    
    print("Expression Evaluator Demo")
    print("=" * 30)
    
    for expr in test_expressions:
        try:
            result = evaluator.evaluate(expr)
            print(f"{expr:20} = {result}")
        except ValueError as e:
            print(f"{expr:20} = ERROR: {e}")

if __name__ == "__main__":
    demo()
```

This implementation includes:

1. **Recursive Descent Parser**: Uses three parsing methods (`_parse_expression`, `_parse_term`, `_parse_factor`) that follow the grammar rules for operator precedence.

2. **Proper Error Handling**: Descriptive ValueError messages for all required error cases.

3. **Complete Tokenization**: Handles numbers, operators, parentheses, and whitespace with proper error detection.

4. **Type Hints**: Throughout the implementation as requested.

5. **Comprehensive Documentation**: Docstrings on all methods.

6. **Test Coverage**: Five main test functions covering all required scenarios plus additional edge cases.

The parser correctly handles:
- Operator precedence (* and / before + and -)
- Parentheses for grouping
- Unary minus and plus
- Floating point numbers
- Whitespace
- All required error conditions

The recursive descent approach ensures that the parsing follows the natural precedence rules of arithmetic expressions.