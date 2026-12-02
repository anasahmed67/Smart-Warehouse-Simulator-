"""Streamlit application entry point for the Smart Warehouse Robot Simulator."""

from __future__ import annotations

from visualization.dashboard import DashboardApp


def main() -> None:
    """Initialize and render the Streamlit dashboard."""
    app = DashboardApp()
    app.render()


if __name__ == "__main__":
    main()
