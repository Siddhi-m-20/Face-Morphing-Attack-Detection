"""Routes package containing Flask Blueprints for all application features."""
from .mad_routes import mad_bp
from .live_routes import live_bp
from .dashboard_routes import dashboard_bp

__all__ = ["mad_bp", "live_bp", "dashboard_bp"]
