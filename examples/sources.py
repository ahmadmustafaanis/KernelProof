"""Extract trusted fixture text without importing GPU modules or running code."""
import ast
from pathlib import Path


def read_functions(filename):
    text = Path(__file__).with_name(filename).read_text(encoding='utf8')
    lines = text.splitlines(keepends=True)
    functions = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef):
            first = node.decorator_list[0] if node.decorator_list else node
            functions[node.name] = ''.join(lines[first.lineno - 1:node.end_lineno])
    return functions
