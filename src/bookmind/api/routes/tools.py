"""Tool catalog for the Settings page.

The registry already owns the tool names, their group and which ones are switched off; this route
only shapes that into what the page draws. The page must not keep its own copy of the list: a tool
renamed in the registry would otherwise stay on screen under its old name.
"""
from fastapi import APIRouter

from bookmind.tools.registry import CATALOG, GROUP_INFO, GROUPS, INFO, disabled_tools

router = APIRouter(prefix="/api", tags=["Tools"])


@router.get("/tools")
def list_tools():
    off = disabled_tools()
    return {
        "tools": [
            {
                "name": name,
                "group": next((g for g, names in GROUPS.items() if name in names), None),
                "label": INFO.get(name, (name, ""))[0],
                "description": INFO.get(name, (name, ""))[1],
                "disabled": name in off,
            }
            for name in CATALOG
        ],
        "groups": [{"id": g, "label": GROUP_INFO.get(g, g)} for g in GROUPS],
        "disabled": sorted(off),
    }
