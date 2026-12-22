"""Field-mode API routes. `docmind.app` mounts them under /api in field mode only.

- GET /api/field/ingest-report: the field-ingest report, for managers only
"""

import json
from pathlib import Path
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status

from docmind.core.auth import Principal, get_current_principal

router = APIRouter()
logger = structlog.get_logger()


@router.get("/field/ingest-report")
def ingest_report(
    request: Request,
    principal: Annotated[Principal, Depends(get_current_principal)],
) -> dict:
    """Return the ingest report file as it is.

    The report names restricted files (`acl_conflicts[].paths`,
    `failures[].rel_path`). So the group check runs before the file is
    touched, and no other group gets any part of it, not even a 404.
    """
    if "managers" not in principal.groups:
        logger.warning("ingest_report_denied", sub=principal.sub, role=principal.role)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Managers role required"
        )
    path = Path(request.app.state.settings.ingest_report_path)
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="No ingest report found"
        )
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # half-written during a re-ingest, or damaged
        report = None
    if not isinstance(report, dict):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The ingest report is not readable. Try again after the ingest.",
        )
    return report
