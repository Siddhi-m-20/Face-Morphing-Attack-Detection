"""
Dashboard and History Analytics Routes.
Provides visual overview, history table, and CSV data export.
"""

import io
from flask import Blueprint, Response, jsonify, render_template, request

from database.db import export_csv, get_history, get_summary_stats
from services.mad_service import MADService

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/dashboard")
def dashboard_page():
    """Render analytics dashboard and audit history page."""
    stats = get_summary_stats()
    history = get_history(limit=25)
    mad = MADService.get_instance()

    return render_template(
        "dashboard.html",
        current_page="dashboard",
        stats=stats,
        history=history,
        model_ready=mad.is_ready,
        checkpoint_info=mad.checkpoint_info,
    )


@dashboard_bp.route("/api/history")
def api_history():
    """Paginated JSON endpoint for scan history."""
    limit = request.args.get("limit", 50, type=int)
    offset = request.args.get("offset", 0, type=int)
    module_type = request.args.get("module_type", None)

    limit = max(1, min(limit if limit is not None else 50, 500))
    offset = max(0, offset if offset is not None else 0)

    records = get_history(limit=limit, offset=offset, module_type=module_type)
    return jsonify({"records": records, "count": len(records)})


@dashboard_bp.route("/api/stats")
def api_stats():
    """JSON summary statistics for charts and widgets."""
    stats = get_summary_stats()
    return jsonify(stats)


@dashboard_bp.route("/api/export-csv")
def api_export_csv():
    """Export complete audit history as a CSV download."""
    csv_data = export_csv()
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=mad_verification_history.csv"},
    )
