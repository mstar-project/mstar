"""Compare the Python frontend's public endpoints with the HTTP reference."""

from fastapi import routing
from starlette.routing import Mount, Route, WebSocketRoute

from mstar.api_server.entrypoint import app
from scripts.ci.docs_reference import documented_routes


def public_routes(routes, prefix=""):
    # Newer FastAPI keeps included routers as branches. Its iterator applies
    # every include prefix. Older releases already flatten them into app.routes.
    iter_contexts = getattr(routing, "iter_route_contexts", iter)
    for context in iter_contexts(routes):
        route = getattr(context, "original_route", context)
        mounted = getattr(context, "starlette_route", None)
        path = prefix + (mounted or context).path
        if isinstance(route, Mount):
            yield from public_routes(route.routes, path)
        elif isinstance(route, WebSocketRoute):
            yield "WS", path
        elif isinstance(route, Route):
            if route.endpoint.__module__ == "fastapi.applications" and route.name in {
                "openapi", "swagger_ui_html", "swagger_ui_redirect", "redoc_html",
            }:
                continue
            for method in route.methods:
                # Starlette adds HEAD automatically to plain GET routes.
                if method == "HEAD" and "GET" in route.methods and not isinstance(route, routing.APIRoute):
                    continue
                yield method, path
        else:
            raise AssertionError(f"unrecognized route: {route!r}")


def test_served_routes_match_docs():
    assert set(public_routes(app.routes)) == documented_routes()
