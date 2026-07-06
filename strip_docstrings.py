"""One-off: strip module/class/function docstrings from the core modules
before Cython compilation, so no math/formula commentary survives even
in the compiled artifact. Run once against the build copy only.
"""
import ast
import glob
import os


class DocstringStripper(ast.NodeTransformer):
    def _strip(self, node):
        if (node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)):
            node.body = node.body[1:] or [ast.Pass()]
        self.generic_visit(node)
        return node

    visit_Module = _strip
    visit_FunctionDef = _strip
    visit_AsyncFunctionDef = _strip
    visit_ClassDef = _strip


for path in glob.glob("daeg/*.py") + glob.glob("daeg/studio/*.py"):
    if os.path.basename(path) == "__init__.py":
        continue
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    tree = DocstringStripper().visit(tree)
    ast.fix_missing_locations(tree)
    with open(path, "w", encoding="utf-8") as f:
        f.write(ast.unparse(tree))
    print("stripped:", path)
