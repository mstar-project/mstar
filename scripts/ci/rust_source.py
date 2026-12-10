"""Read the Axum registrations that feed axum::serve in the HTTP frontend."""

from functools import cache

import tree_sitter_rust
from tree_sitter import Language, Parser, Query, QueryCursor

RUST = Language(tree_sitter_rust.language())


def text(node):
    return node.text.decode()


@cache
def query(pattern):
    return Query(RUST, pattern)


def captures(node, pattern, name):
    return QueryCursor(query(pattern)).captures(node).get(name, [])


def arguments(call):
    return [arg for arg in call.child_by_field_name("arguments").named_children if not arg.is_extra]


def binding(node):
    """Follow a local name back across rebindings, including `let app = app.route(...)`."""
    name = text(node)
    child = node
    while child.parent is not None:
        if child.parent.type == "block":
            stmt = child.prev_named_sibling
            while stmt is not None:
                if stmt.type == "let_declaration":
                    target, value = stmt.child_by_field_name("pattern"), stmt.child_by_field_name("value")
                elif stmt.type == "expression_statement" and stmt.named_child(0).type == "assignment_expression":
                    assign = stmt.named_child(0)
                    target, value = assign.child_by_field_name("left"), assign.child_by_field_name("right")
                else:
                    target = None
                if target is not None and text(target) == name:
                    return value
                # A conditional assignment can replace the router on one path.
                # Report it instead of silently following the older binding.
                writes = captures(stmt, "(assignment_expression left: (identifier) @name)", "name")
                if any(text(write) == name for write in writes):
                    raise AssertionError(f"conditional reassignment of {name}: {text(stmt)}")
                stmt = stmt.prev_named_sibling
        child = child.parent
    raise AssertionError(f"unknown router binding {name}")


def methods(expr):
    if expr.type == "identifier":
        return methods(binding(expr))
    func = expr.child_by_field_name("function")
    if func.type == "field_expression":
        result = methods(func.child_by_field_name("value"))
        name = text(func.child_by_field_name("field"))
        # A method router's fallback answers the methods it does not route (the
        # agent routes' 405 in their API's shape), so it adds no route.
        if name in {"layer", "fallback"}:
            return result
    else:
        result = set()
        name = text(func).split("::")[-1]
    # The server uses any() for the HTTP upgrade of its WebSocket handlers.
    if name == "any":
        return result | {"WS"}
    assert name in {"get", "post", "put", "patch", "delete", "head", "options", "trace"}, text(expr)
    return result | {name.upper()}


def routes(expr):
    if expr.type == "identifier":
        return routes(binding(expr))
    if expr.type == "block":
        return routes(expr.named_children[-1])
    assert expr.type == "call_expression", f"unknown Axum router expression: {text(expr)}"
    func = expr.child_by_field_name("function")
    args = arguments(expr)
    if func.type == "field_expression":
        receiver = routes(func.child_by_field_name("value"))
        method = text(func.child_by_field_name("field"))
        if method in {"route_layer", "layer", "with_state", "into_make_service"}:
            return receiver
        if method == "merge":
            return receiver | routes(args[0])
        if method in {"route", "nest"}:
            assert args[0].type == "string_literal", text(expr)
            path = text(args[0])[1:-1]
            if method == "route":
                return receiver | {(verb, path) for verb in methods(args[1])}
            return receiver | {(verb, path if suffix == "/" else path.rstrip("/") + suffix)
                               for verb, suffix in routes(args[1])}
    elif text(func) == "Router::new":
        return set()
    elif text(func) == "tower::Layer::layer" or text(func).endswith("::into_make_service"):
        return routes(args[-1])
    raise AssertionError(f"unknown Axum router registration: {text(expr)}")


def served_routes(path):
    tree = Parser(RUST).parse(path.read_bytes())
    # Start at the service passed to the listener. Unused and test routers do
    # not serve endpoints. An unfamiliar registration on the served path fails.
    [serve] = captures(tree.root_node, '''
        (call_expression function: (scoped_identifier) @function
          (#eq? @function "axum::serve")) @call''', "call")
    return routes(arguments(serve)[1])
