"""Bounded arithmetic: no eval, names, calls, attributes, or powers."""
import ast
from decimal import Decimal, DecimalException, localcontext


def calculate(expression: str) -> str:
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 256:
        raise ValueError("Provide an arithmetic expression of 1–256 characters")
    expression = expression.strip()
    try:
        tree = ast.parse(expression, mode="eval")
        if len(list(ast.walk(tree))) > 64:
            raise ValueError("Expression is too complex")

        def visit(node):
            if isinstance(node, ast.Expression):
                value = visit(node.body)
            elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
                value = Decimal(ast.get_source_segment(expression, node))
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                value = visit(node.operand)
                if isinstance(node.op, ast.USub):
                    value = -value
            elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                left, right = visit(node.left), visit(node.right)
                if isinstance(node.op, ast.Add):
                    value = left + right
                elif isinstance(node.op, ast.Sub):
                    value = left - right
                elif isinstance(node.op, ast.Mult):
                    value = left * right
                else:
                    value = left / right
            else:
                raise ValueError("Only numbers, +, -, *, / and parentheses are supported")
            if not value.is_finite() or abs(value) > Decimal("1e20"):
                raise ValueError("Result exceeds numeric limits")
            if value and abs(value) < Decimal("1e-20"):
                raise ValueError("Result is below numeric precision limits")
            return value

        with localcontext() as ctx:
            ctx.prec = 28
            result = visit(tree)
            return format(result.normalize(), "f")
    except (SyntaxError, DecimalException, RecursionError) as exc:
        raise ValueError("Invalid arithmetic or division by zero") from exc


def tool_result(parameters) -> tuple[str, bool]:
    try:
        if not isinstance(parameters, dict) or set(parameters) != {"expression"}:
            raise ValueError("Expected exactly one expression argument")
        return calculate(parameters["expression"]), True
    except ValueError as exc:
        return f"ERROR: {exc}", False
