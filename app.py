"""
Sentilyze Unified Workstation Entry Point (NiceGUI).

Replaces the legacy Streamlit multi-cockpit shell with the pure-Python
NiceGUI Quant OS workstation (`web_app.py`).
"""

from __future__ import annotations

from nicegui import ui

import web_app  # noqa: F401  registers @ui.page("/")

if __name__ in {"__main__", "__mp_main__"}:
    ui.run(
        title="Sentilyze Quant OS",
        port=8502,
        reload=False,
        show=False,
        reconnect_timeout=15.0,
    )
