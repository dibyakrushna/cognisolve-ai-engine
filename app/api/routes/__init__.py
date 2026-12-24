"""API route modules."""

from app.api.routes.extraction import router as extraction_router
from app.api.routes.health import router as health_router
from app.api.routes.reasoning import router as reasoning_router
from app.api.routes.solve import router as solve_router

__all__ = ["extraction_router", "health_router", "reasoning_router", "solve_router"]
