"""Streamlit dashboard layout and UI orchestration for the Smart Warehouse Robot Simulator."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import pandas as pd
import streamlit as st

from algorithms.astar import AStarPathfinder
from algorithms.bfs import BFSPathfinder
from algorithms.collision_avoidance import PriorityCollisionAvoidance
from algorithms.task_assignment import FirstAvailableTaskAssigner, NearestTaskAssigner
from analytics.metrics import MetricsCalculator, SimulationMetrics
from analytics.statistics import StatisticsAnalyzer
from experiments.run_experiments import ExperimentRunner
from simulation.controller import FleetController
from simulation.engine import SimulationConfig, SimulationEngine
from simulation.robot import RobotStatus
from simulation.task import Task, TaskStatus
from simulation.warehouse import Warehouse
from visualization.charts import ChartBuilder
from visualization.live_canvas import (
    build_playback_frames,
    capture_frame,
    render_smooth_canvas,
)
from visualization.warehouse_view import WarehouseRenderer

_PAGES = (
    "Simulation Control Center",
    "Performance Analytics",
    "Scenario Comparison",
    "Robot Monitoring",
    "Experimental Results",
)


@dataclass(frozen=True)
class SavedScenario:
    """Snapshot of a saved simulation configuration and its resulting metrics."""

    name: str
    num_robots: int
    total_products: int
    width: int
    height: int
    num_shelves: int
    algorithm: str
    strategy: str
    random_seed: int
    metrics: SimulationMetrics


def _inject_styles() -> None:
    """Apply minimal retro + neobrutalist industrial dashboard styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Archivo:wght@500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

        :root {
            --bg-paper: #F4F0E6;
            --bg-card: #FFFDF8;
            --bg-muted: #EAE3D2;
            --ink: #111111;
            --ink-muted: #4A463E;
            --border-subtle: #D6CFC0;
            --accent-orange: #FF4D00;
            --accent-blue: #1D4ED8;
            --accent-green: #15803D;
            --accent-amber: #D97706;
            --space-1: 4px;
            --space-2: 8px;
            --space-3: 12px;
            --space-4: 16px;
            --space-6: 24px;
            --space-8: 32px;
            --shadow-hard: 3px 3px 0 var(--ink);
            --radius-sharp: 2px;
        }

        ::selection {
            background: #FF4D00;
            color: #FFFDF8;
        }

        *:focus-visible {
            outline: 2px solid var(--accent-orange) !important;
            outline-offset: 2px !important;
        }

        ::-webkit-scrollbar {
            width: 10px;
            height: 10px;
        }
        ::-webkit-scrollbar-track {
            background: var(--bg-paper);
        }
        ::-webkit-scrollbar-thumb {
            background: #B8B0A0;
            border: 2px solid var(--bg-paper);
            border-radius: 2px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: var(--ink-muted);
        }

        [data-stale="true"],
        .stElementContainer[data-stale="true"],
        div[data-testid="stVerticalBlock"] [data-stale="true"] {
            opacity: 1 !important;
            transition: none !important;
        }

        .stApp {
            background-color: var(--bg-paper);
            color: var(--ink);
            font-family: "Archivo", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }

        [data-testid="stHeader"] {
            background-color: var(--bg-paper);
            border-bottom: 2px solid var(--ink);
        }

        [data-testid="stHeader"] * {
            color: var(--ink) !important;
        }

        [data-testid="stSidebar"] {
            background-color: var(--bg-card);
            border-right: 2px solid var(--ink);
            color: var(--ink);
        }

        [data-testid="stSidebar"][aria-expanded="true"] {
            min-width: 280px;
        }

        [data-testid="stSidebar"][aria-expanded="false"] {
            min-width: 0 !important;
            border-right: none !important;
        }

        [data-testid="stSidebarHeader"] {
            padding: 0.55rem 1rem 0.1rem 1rem !important;
            min-height: 0 !important;
        }

        [data-testid="stSidebarUserContent"] {
            padding: 0.25rem 1.05rem 1.5rem 1.05rem !important;
        }

        [data-testid="stSidebarContent"]::-webkit-scrollbar {
            width: 7px;
        }
        [data-testid="stSidebarContent"]::-webkit-scrollbar-track {
            background: var(--bg-card);
        }
        [data-testid="stSidebarContent"]::-webkit-scrollbar-thumb {
            background: var(--border-subtle);
            border: 1px solid var(--bg-card);
            border-radius: 2px;
        }
        [data-testid="stSidebarContent"]::-webkit-scrollbar-thumb:hover {
            background: var(--ink-muted);
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span {
            color: var(--ink) !important;
        }

        [data-testid="stSidebar"] h3 {
            font-family: "JetBrains Mono", monospace !important;
            font-size: 0.72rem !important;
            font-weight: 700 !important;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--ink-muted) !important;
            margin-top: 0.95rem !important;
            margin-bottom: 0.45rem !important;
            padding-bottom: 4px;
            border-bottom: 1.5px solid var(--border-subtle);
            white-space: nowrap;
        }

        [data-testid="stSidebar"] hr {
            border-top: 1.5px solid var(--border-subtle) !important;
            margin: 0.8rem 0 0.6rem 0 !important;
        }

        .sidebar-brand {
            padding: 0 0 10px 0;
            margin-bottom: 8px;
            border-bottom: 2px solid var(--ink);
        }
        .sidebar-brand-title {
            font-family: "Archivo", sans-serif;
            font-size: 1.06rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: var(--ink);
            line-height: 1.15;
        }
        .sidebar-brand-sub {
            font-family: "JetBrains Mono", monospace;
            font-size: 0.68rem;
            font-weight: 700;
            color: var(--ink-muted);
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-top: 3px;
        }
        .sidebar-active-spec {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            margin-top: 8px;
            padding: 3px 8px;
            background-color: var(--bg-paper);
            border: 1.5px solid var(--ink);
            border-radius: var(--radius-sharp);
            font-family: "JetBrains Mono", monospace;
            font-variant-numeric: tabular-nums;
            font-size: 0.68rem;
            font-weight: 700;
            color: var(--ink);
        }
        .sidebar-active-dot {
            width: 6px;
            height: 6px;
            border-radius: 1px;
            background-color: var(--accent-orange);
            display: inline-block;
            flex-shrink: 0;
        }

        /* Sidebar Navigation Radio -> Crisp Industrial Nav Rail */
        [data-testid="stSidebar"] [role="radiogroup"] {
            display: flex;
            flex-direction: column;
            gap: 4px;
        }

        [data-testid="stSidebar"] label[data-baseweb="radio"] {
            display: flex !important;
            align-items: center !important;
            width: 100% !important;
            padding: 7px 10px !important;
            margin: 0 !important;
            border: 2px solid transparent !important;
            border-radius: var(--radius-sharp) !important;
            background-color: transparent !important;
            cursor: pointer;
            transition: background-color 0.12s ease, border-color 0.12s ease, box-shadow 0.12s ease, transform 0.08s ease;
        }

        [data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {
            display: none !important;
        }

        [data-testid="stSidebar"] label[data-baseweb="radio"]::before {
            content: "";
            width: 7px;
            height: 7px;
            flex-shrink: 0;
            margin-right: 9px;
            border: 1.5px solid var(--ink-muted);
            border-radius: 1px;
            background-color: transparent;
            transition: background-color 0.12s ease, border-color 0.12s ease;
        }

        [data-testid="stSidebar"] label[data-baseweb="radio"] p,
        [data-testid="stSidebar"] label[data-baseweb="radio"] span {
            font-family: "Archivo", sans-serif !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            line-height: 1.25 !important;
            white-space: nowrap !important;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        [data-testid="stSidebar"] label[data-baseweb="radio"]:hover {
            background-color: var(--bg-muted) !important;
            border-color: var(--ink) !important;
        }

        [data-testid="stSidebar"] label[data-baseweb="radio"]:hover::before {
            border-color: var(--ink);
        }

        [data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {
            background-color: var(--bg-muted) !important;
            border-color: var(--ink) !important;
            box-shadow: 2px 2px 0 var(--ink) !important;
        }

        [data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked)::before {
            background-color: var(--accent-orange);
            border-color: var(--ink);
        }

        [data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p,
        [data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) span {
            font-weight: 800 !important;
        }

        [data-testid="stSidebar"] label[data-baseweb="radio"]:focus-within {
            outline: 2px solid var(--accent-orange) !important;
            outline-offset: 2px !important;
        }

        /* Sidebar Sliders & Inputs */
        [data-testid="stSidebar"] [data-testid="stSlider"] {
            margin-bottom: 0.15rem !important;
        }

        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
            font-size: 0.8rem !important;
            font-weight: 600 !important;
            line-height: 1.2 !important;
        }

        [data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] {
            width: 14px !important;
            height: 14px !important;
            border-radius: var(--radius-sharp) !important;
            background-color: var(--accent-orange) !important;
            border: 2px solid var(--ink) !important;
            box-shadow: 1px 1px 0 var(--ink) !important;
        }

        [data-testid="stSidebar"] [data-testid="stSliderThumbValue"] {
            font-family: "JetBrains Mono", monospace !important;
            font-variant-numeric: tabular-nums !important;
            font-size: 0.72rem !important;
            font-weight: 700 !important;
            color: var(--ink) !important;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] > div,
        [data-testid="stSidebar"] [data-baseweb="input"] > div,
        [data-testid="stSidebar"] .stNumberInput input {
            min-height: 36px !important;
            font-size: 0.82rem !important;
        }

        [data-testid="stSidebar"] .stNumberInput input {
            font-family: "JetBrains Mono", monospace !important;
            font-variant-numeric: tabular-nums !important;
            font-weight: 700 !important;
        }

        .pending-notice {
            background-color: #FEF3C7;
            border: 2px solid var(--ink);
            border-radius: var(--radius-sharp);
            padding: 8px 10px;
            margin-top: 8px;
            margin-bottom: 8px;
            font-family: "JetBrains Mono", monospace;
            font-size: 0.71rem;
            line-height: 1.38;
            color: #78350F;
            box-shadow: 2px 2px 0 var(--ink);
        }

        .block-container {
            padding: 3.5rem 2.25rem 3.25rem 2.25rem !important;
            max-width: 1400px !important;
            margin: 0 auto !important;
        }

        @media (max-width: 768px) {
            .block-container {
                padding: 3rem 1rem 2.25rem 1rem !important;
            }
        }

        h1, h2, h3, h4 {
            font-family: "Archivo", sans-serif !important;
            color: var(--ink) !important;
            font-weight: 800 !important;
            letter-spacing: -0.02em;
        }

        h2 {
            font-size: 1.7rem !important;
            margin-top: 0.25rem !important;
            margin-bottom: 0.35rem !important;
        }

        h3 {
            font-size: 1.2rem !important;
            margin-top: 1.15rem !important;
            margin-bottom: 0.4rem !important;
        }

        h4 {
            font-size: 1.02rem !important;
            margin-top: 1rem !important;
            margin-bottom: 0.45rem !important;
        }

        p, span, label, [data-testid="stCaptionContainer"] {
            color: var(--ink);
        }

        [data-testid="stCaptionContainer"] p {
            color: var(--ink-muted) !important;
            font-family: "JetBrains Mono", monospace;
            font-size: 0.78rem;
            line-height: 1.45;
            margin-bottom: 0.75rem;
        }

        /* Spec Chips Strip */
        .spec-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 6px;
            margin-bottom: 14px;
        }
        .spec-chip {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background-color: var(--bg-card);
            border: 1.5px solid var(--ink);
            border-radius: var(--radius-sharp);
            padding: 4px 10px;
            font-family: "JetBrains Mono", monospace;
            font-size: 0.74rem;
            color: var(--ink);
        }
        .spec-chip-key {
            color: var(--ink-muted);
            text-transform: uppercase;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }
        .spec-chip-val {
            font-weight: 700;
            color: var(--ink);
        }

        /* Neobrutalist Buttons */
        .stButton > button,
        .stFormSubmitButton > button {
            min-height: 42px !important;
            border: 2px solid var(--ink) !important;
            border-radius: var(--radius-sharp) !important;
            font-family: "Archivo", sans-serif !important;
            font-weight: 700 !important;
            font-size: 0.84rem !important;
            letter-spacing: 0.01em;
            line-height: 1.2 !important;
            padding: 0.52rem 0.9rem !important;
            box-shadow: var(--shadow-hard) !important;
            white-space: nowrap !important;
            transition: transform 0.08s ease, box-shadow 0.08s ease, background-color 0.1s ease !important;
        }

        @media (max-width: 768px) {
            .stButton > button,
            .stFormSubmitButton > button {
                white-space: normal !important;
            }
        }

        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {
            background-color: var(--accent-orange) !important;
            color: #FFFDF8 !important;
        }

        .stButton > button[kind="primary"] *,
        .stFormSubmitButton > button[kind="primary"] * {
            color: #FFFDF8 !important;
        }

        .stButton > button[kind="secondary"],
        .stFormSubmitButton > button[kind="secondary"] {
            background-color: var(--bg-card) !important;
            color: var(--ink) !important;
        }

        .stButton > button[kind="secondary"] *,
        .stFormSubmitButton > button[kind="secondary"] * {
            color: var(--ink) !important;
        }

        .stButton > button:not(:disabled):hover,
        .stFormSubmitButton > button:not(:disabled):hover {
            transform: translate(-1px, -1px);
            box-shadow: 4px 4px 0 var(--ink) !important;
        }

        .stButton > button:not(:disabled):active,
        .stFormSubmitButton > button:not(:disabled):active {
            transform: translate(2px, 2px);
            box-shadow: 1px 1px 0 var(--ink) !important;
        }

        .stButton > button:disabled,
        .stFormSubmitButton > button:disabled {
            background-color: #E2DDD1 !important;
            color: #6E685C !important;
            border: 2px dashed #8C8577 !important;
            box-shadow: none !important;
            opacity: 1 !important;
            cursor: not-allowed !important;
        }

        .stButton > button:disabled *,
        .stFormSubmitButton > button:disabled * {
            color: #6E685C !important;
        }

        /* Inputs, Selectboxes & Popovers */
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        .stNumberInput input,
        .stTextInput input {
            background-color: var(--bg-card) !important;
            color: var(--ink) !important;
            border: 2px solid var(--ink) !important;
            border-radius: var(--radius-sharp) !important;
            min-height: 40px;
        }

        [data-baseweb="popover"] > div,
        [role="listbox"] {
            background-color: var(--bg-card) !important;
            border: 2px solid var(--ink) !important;
            border-radius: var(--radius-sharp) !important;
            box-shadow: var(--shadow-hard) !important;
        }

        [role="option"] {
            color: var(--ink) !important;
        }

        [role="option"]:hover,
        [role="option"][aria-selected="true"] {
            background-color: var(--bg-muted) !important;
            font-weight: 700;
        }

        /* Framed Charts, Dataframes & Expanders */
        [data-testid="stPlotlyChart"] {
            background-color: var(--bg-card);
            border: 2px solid var(--ink);
            border-radius: var(--radius-sharp);
            box-shadow: var(--shadow-hard);
            padding: 12px 12px 6px 12px;
            margin-bottom: 14px;
        }

        [data-testid="stDataFrame"],
        [data-testid="stExpander"] {
            background-color: var(--bg-card);
            border: 2px solid var(--ink) !important;
            border-radius: var(--radius-sharp) !important;
            box-shadow: var(--shadow-hard);
            margin-bottom: 14px;
        }

        [data-testid="stDataFrame"] {
            padding: 4px;
        }

        hr {
            border-top: 2px solid var(--ink) !important;
            opacity: 1 !important;
            margin: 1.5rem 0 1.25rem 0 !important;
        }

        /* Uniform Responsive KPI & Best-Scenario Card Grids */
        .kpi-grid {
            display: grid;
            gap: 14px;
            align-items: stretch;
            margin-top: 8px;
            margin-bottom: 20px;
        }
        .kpi-grid-3 {
            grid-template-columns: repeat(3, minmax(0, 1fr));
        }
        .kpi-grid-5 {
            grid-template-columns: repeat(5, minmax(0, 1fr));
        }
        @media (max-width: 1120px) {
            .kpi-grid-5 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
        }
        @media (max-width: 820px) {
            .kpi-grid-3,
            .kpi-grid-5 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @media (max-width: 520px) {
            .kpi-grid-3,
            .kpi-grid-5 { grid-template-columns: 1fr; }
        }

        .kpi-card {
            background-color: var(--bg-card);
            border: 2px solid var(--ink);
            border-radius: var(--radius-sharp);
            padding: 14px 16px;
            box-shadow: var(--shadow-hard);
            min-width: 0;
            min-height: 108px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .kpi-label {
            font-family: "JetBrains Mono", monospace;
            font-size: 0.7rem;
            font-weight: 700;
            color: var(--ink-muted);
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 6px;
            line-height: 1.25;
        }
        .kpi-value {
            font-family: "JetBrains Mono", monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.5rem;
            font-weight: 700;
            color: var(--ink);
            line-height: 1.15;
            word-break: break-word;
        }
        .kpi-sub {
            font-family: "JetBrains Mono", monospace;
            font-size: 0.72rem;
            color: var(--ink-muted);
            margin-top: 6px;
            line-height: 1.25;
        }

        /* Retro Stamp Status Badge */
        .status-wrap {
            display: flex;
            justify-content: flex-end;
            align-items: flex-start;
            padding-top: 8px;
        }
        .status-badge {
            display: inline-block;
            padding: 7px 14px;
            border: 2px solid var(--ink);
            border-radius: var(--radius-sharp);
            font-family: "JetBrains Mono", monospace;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            box-shadow: 2px 2px 0 var(--ink);
            white-space: nowrap;
        }
        .status-idle { background-color: var(--bg-muted); color: var(--ink); }
        .status-running { background-color: #DBEAFE; color: #1E3A8A; }
        .status-paused { background-color: #FEF3C7; color: #92400E; }
        .status-completed { background-color: #DCFCE7; color: #14532D; }

        /* Best Scenario Cards */
        .best-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 14px;
            align-items: stretch;
            margin-top: 8px;
            margin-bottom: 20px;
        }
        @media (max-width: 900px) {
            .best-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @media (max-width: 560px) {
            .best-grid { grid-template-columns: 1fr; }
        }
        .best-card {
            background-color: var(--bg-card);
            border: 2px solid var(--ink);
            border-radius: var(--radius-sharp);
            padding: 14px 16px;
            box-shadow: var(--shadow-hard);
            min-height: 112px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 4px;
        }
        .best-name {
            font-weight: 800;
            font-size: 0.96rem;
            color: var(--ink);
            line-height: 1.3;
        }
        .best-metric {
            color: var(--accent-green);
            font-family: "JetBrains Mono", monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.05rem;
            font-weight: 700;
        }

        /* Demo Mode Banner */
        .demo-banner {
            background-color: var(--bg-card);
            border: 2px solid var(--ink);
            border-radius: var(--radius-sharp);
            padding: 12px 16px;
            margin-bottom: 10px;
            box-shadow: var(--shadow-hard);
            font-size: 0.9rem;
            line-height: 1.45;
            color: var(--ink);
        }
        .demo-tag {
            display: inline-block;
            background-color: var(--ink);
            color: var(--bg-card);
            font-family: "JetBrains Mono", monospace;
            font-size: 0.7rem;
            font-weight: 700;
            padding: 3px 8px;
            margin-right: 10px;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }

        /* Control Group Labels */
        .control-group-label {
            font-family: "JetBrains Mono", monospace;
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--ink-muted);
            margin-top: 8px;
            margin-bottom: 6px;
        }

        /* Interpretation Card (Page 5) */
        .interpretation-card {
            background-color: var(--bg-card);
            border: 2px solid var(--ink);
            border-radius: var(--radius-sharp);
            box-shadow: var(--shadow-hard);
            padding: 18px 22px;
            margin-top: 8px;
            margin-bottom: 16px;
        }
        .interpretation-card ul {
            margin: 0;
            padding-left: 1.25rem;
            max-width: 82ch;
        }
        .interpretation-card li {
            margin-bottom: 8px;
            line-height: 1.55;
            color: var(--ink);
        }
        .interpretation-card li:last-child {
            margin-bottom: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_grid(
    cards: list[tuple[str, str, str, str]],
    *,
    columns: int = 3,
) -> None:
    """Render a uniform, equal-height responsive grid of KPI cards."""
    grid_cls = "kpi-grid-5" if columns == 5 else "kpi-grid-3"
    items_html: list[str] = []
    for label, value, sub, accent in cards:
        sub_text = sub if sub else "&nbsp;"
        items_html.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value" style="color: {accent};">{value}</div>'
            f'<div class="kpi-sub">{sub_text}</div>'
            f'</div>'
        )
    st.markdown(
        f'<div class="kpi-grid {grid_cls}">{"".join(items_html)}</div>',
        unsafe_allow_html=True,
    )


def _render_spec_chips(items: list[tuple[str, str]]) -> None:
    """Render compact configuration metadata chips beneath a page header."""
    chips = "".join(
        f'<span class="spec-chip">'
        f'<span class="spec-chip-key">{key}</span>'
        f'<span class="spec-chip-val">{val}</span>'
        f'</span>'
        for key, val in items
    )
    st.markdown(f'<div class="spec-strip">{chips}</div>', unsafe_allow_html=True)


def _is_simulation_complete(engine: SimulationEngine) -> bool:
    """Return True when all products/tasks are finished or max_steps is reached."""
    if engine.current_step >= engine.config.max_steps:
        return True
    if engine.current_step == 0:
        return False

    no_eligible_products = not any(
        not p.collected and not p.delivered and p.assigned_task_id is None
        for p in engine.warehouse.products.values()
    )
    no_active_tasks = not any(
        t.status in (TaskStatus.PENDING, TaskStatus.ASSIGNED, TaskStatus.IN_PROGRESS)
        for t in engine.tasks.values()
    )
    return no_eligible_products and no_active_tasks


def _build_robot_table(engine: SimulationEngine) -> pd.DataFrame:
    """Build a comprehensive per-robot telemetry DataFrame including utilization."""
    total_steps = engine.current_step
    rows: list[dict[str, Any]] = []
    for robot in engine.robots:
        active_time = (
            max(0, total_steps - robot.total_idle_time - robot.wait_steps)
            if total_steps > 0
            else max(0, robot.total_active_time - robot.wait_steps)
        )
        utilization_pct = (active_time / total_steps) * 100.0 if total_steps > 0 else 0.0
        rows.append(
            {
                "robot_id": robot.robot_id,
                "position": str(robot.position),
                "status": robot.status.value,
                "assigned_task": robot.current_task_id or "-",
                "tasks_completed": robot.tasks_completed,
                "products_collected": robot.products_collected,
                "distance_travelled": robot.distance_travelled,
                "active_time": active_time,
                "idle_time": robot.total_idle_time,
                "waiting_time": robot.wait_steps,
                "utilization_pct": round(utilization_pct, 1),
            }
        )
    return pd.DataFrame(rows)


class DashboardApp:
    """Presentation layer for the Smart Warehouse Robot Simulator."""

    _DEFAULT_PARAMS: dict[str, Any] = {
        "width": 15,
        "height": 15,
        "num_robots": 5,
        "num_shelves": 20,
        "num_products": 12,
        "algorithm": "A*",
        "strategy": "Nearest Available",
        "random_seed": 42,
        "max_steps": 500,
    }

    @staticmethod
    def build_engine(params: dict[str, Any]) -> SimulationEngine:
        """Create a fresh SimulationEngine from configuration parameters."""
        warehouse = Warehouse.generate_random(
            width=int(params["width"]),
            height=int(params["height"]),
            num_shelves=int(params["num_shelves"]),
            num_products=int(params["num_products"]),
            seed=int(params["random_seed"]),
            name="Smart Warehouse",
        )
        pathfinder = AStarPathfinder() if params["algorithm"] == "A*" else BFSPathfinder()
        assigner = (
            NearestTaskAssigner()
            if params["strategy"] == "Nearest Available"
            else FirstAvailableTaskAssigner()
        )
        controller = FleetController(
            warehouse=warehouse,
            pathfinder=pathfinder,
            task_assigner=assigner,
            collision_avoidance=PriorityCollisionAvoidance(),
        )
        config = SimulationConfig(
            num_robots=int(params["num_robots"]),
            max_steps=int(params.get("max_steps", 500)),
            random_seed=int(params["random_seed"]),
            auto_generate_tasks=True,
        )
        engine = SimulationEngine(warehouse=warehouse, controller=controller, config=config)
        engine.initialize_fleet()
        return engine

    _DEMO_PARAMS: dict[str, Any] = {
        "width": 15,
        "height": 15,
        "num_robots": 3,
        "num_shelves": 25,
        "num_products": 25,
        "algorithm": "A*",
        "strategy": "Nearest Available",
        "random_seed": 42,
        "max_steps": 600,
    }

    @staticmethod
    def build_demo_engine(num_robots: int = 3) -> SimulationEngine:
        """Build the predefined 15x15 demonstration warehouse with 25 shelves and 30 tasks."""
        warehouse = Warehouse(width=15, height=15, name="Smart Warehouse Demo")
        station = warehouse.place_packing_station("PS-1", (7, 7), require_accessible=True)

        # 25 predefined shelves arranged in 5 clean aisles (5 shelves per aisle)
        shelf_positions = [
            (r, c)
            for r in (2, 4, 6, 10, 12)
            for c in (2, 4, 10, 12, 13)
        ]
        shelves = [
            warehouse.place_shelf(f"S-{idx}", pos)
            for idx, pos in enumerate(shelf_positions, start=1)
        ]

        # 25 predefined products placed on the 25 shelves
        for idx, shelf in enumerate(shelves, start=1):
            warehouse.place_product(f"P-{idx}", shelf.position)

        controller = FleetController(
            warehouse=warehouse,
            pathfinder=AStarPathfinder(),
            task_assigner=NearestTaskAssigner(),
            collision_avoidance=PriorityCollisionAvoidance(),
        )
        config = SimulationConfig(
            num_robots=num_robots,
            max_steps=600,
            random_seed=42,
            auto_generate_tasks=False,
        )
        engine = SimulationEngine(warehouse=warehouse, controller=controller, config=config)
        engine.initialize_fleet()

        # Prepare 30 collection tasks: 25 product picks + 5 replenishment picks
        for idx, shelf in enumerate(shelves, start=1):
            engine.add_task(
                Task(
                    task_id=f"T-{idx}",
                    shelf_id=shelf.shelf_id,
                    pickup_pos=shelf.position,
                    dropoff_pos=station.position,
                    product_id=f"P-{idx}",
                    created_step=0,
                )
            )
        for extra_idx in range(5):
            shelf = shelves[extra_idx * 5]
            engine.add_task(
                Task(
                    task_id=f"T-{26 + extra_idx}",
                    shelf_id=shelf.shelf_id,
                    pickup_pos=shelf.position,
                    dropoff_pos=station.position,
                    product_id=None,
                    created_step=0,
                )
            )
        return engine

    @staticmethod
    def run_demo_comparison() -> pd.DataFrame:
        """Run actual 1, 3, and 5 robot simulations on the demo scenario and return metrics."""
        rows: list[dict[str, Any]] = []
        for n_robots in (1, 3, 5):
            engine = DashboardApp.build_demo_engine(num_robots=n_robots)
            while not _is_simulation_complete(engine):
                engine.step()
            metrics = MetricsCalculator.compute(engine)
            rows.append(
                {
                    "Scenario": f"{n_robots} Robot{'s' if n_robots > 1 else ''}",
                    "Robots": n_robots,
                    "Completed Tasks": metrics.completed_tasks,
                    "Completion Time (ticks)": metrics.total_simulation_time,
                    "Avg Delivery Time (ticks)": round(metrics.average_delivery_time, 2),
                    "Throughput (tasks/100 ticks)": round(metrics.throughput_per_100_steps, 2),
                    "Total Distance (cells)": metrics.total_distance_travelled,
                    "Utilization (%)": round(metrics.robot_utilization, 1),
                    "Waiting Time (ticks)": metrics.total_waiting_time,
                }
            )
        return pd.DataFrame(rows)

    def _init_session_state(self) -> None:
        """Initialize persistent Streamlit session state without recreating existing engines."""
        if "sim_params" not in st.session_state:
            st.session_state["sim_params"] = dict(self._DEFAULT_PARAMS)
        if "sim_status" not in st.session_state:
            st.session_state["sim_status"] = "idle"
        if "saved_scenarios" not in st.session_state:
            st.session_state["saved_scenarios"] = []
        if "sim_error" not in st.session_state:
            st.session_state["sim_error"] = None
        if "demo_comparison" not in st.session_state:
            st.session_state["demo_comparison"] = None
        if "sim_engine" not in st.session_state:
            st.session_state["sim_engine"] = self.build_engine(st.session_state["sim_params"])
        if "anim_frames" not in st.session_state:
            st.session_state["anim_frames"] = None
        if "anim_base_step" not in st.session_state:
            st.session_state["anim_base_step"] = 0
        if "anim_start_time" not in st.session_state:
            st.session_state["anim_start_time"] = None
        if "anim_speed" not in st.session_state:
            st.session_state["anim_speed"] = 5.0

    def _clear_playback_buffer(self) -> None:
        """Reset cached client-side playback frames."""
        st.session_state["anim_frames"] = None
        st.session_state["anim_base_step"] = 0
        st.session_state["anim_start_time"] = None

    def _start_playback_buffer(self, engine: SimulationEngine, sim_speed: float) -> None:
        """Pre-compute smooth playback frames from the current engine state."""
        st.session_state["anim_frames"] = build_playback_frames(
            engine, _is_simulation_complete
        )
        st.session_state["anim_base_step"] = engine.current_step
        st.session_state["anim_start_time"] = time.monotonic()
        st.session_state["anim_speed"] = float(sim_speed)

    def _sync_running_engine(self, current_speed: float) -> None:
        """Advance the real engine to match elapsed client playback time before any rerun action."""
        if st.session_state.get("sim_status") != "running":
            return
        start_time = st.session_state.get("anim_start_time")
        if start_time is None:
            return

        engine: SimulationEngine = st.session_state["sim_engine"]
        prev_speed = float(st.session_state.get("anim_speed", current_speed))
        elapsed = max(0.0, time.monotonic() - float(start_time))
        ticks_to_advance = int(elapsed * prev_speed)

        if ticks_to_advance > 0:
            for _ in range(ticks_to_advance):
                if _is_simulation_complete(engine):
                    break
                engine.step()
            st.session_state["anim_start_time"] = time.monotonic()

        st.session_state["anim_speed"] = float(current_speed)

        if _is_simulation_complete(engine):
            st.session_state["sim_status"] = "completed"
            self._clear_playback_buffer()
        elif ticks_to_advance > 0 and st.session_state.get("anim_frames"):
            base_step = int(st.session_state.get("anim_base_step", 0))
            offset = max(0, engine.current_step - base_step)
            frames = st.session_state["anim_frames"]
            if offset < len(frames):
                st.session_state["anim_frames"] = frames[offset:]
                st.session_state["anim_base_step"] = engine.current_step
            else:
                self._start_playback_buffer(engine, current_speed)

    @staticmethod
    def _format_mean_std(df: pd.DataFrame, prefix: str, decimals: int = 1) -> list[str]:
        """Format `<prefix>_mean` and `<prefix>_std` columns as compact 'mean ± std' strings."""
        mean_col = f"{prefix}_mean"
        std_col = f"{prefix}_std"
        fmt = f"{{:.{decimals}f}}"
        out: list[str] = []
        for _, row in df.iterrows():
            mean_val = fmt.format(float(row[mean_col]))
            if std_col in df.columns:
                std_val = fmt.format(float(row[std_col]))
                out.append(f"{mean_val} ± {std_val}")
            else:
                out.append(mean_val)
        return out

    def _render_sidebar(self) -> tuple[str, dict[str, Any], float]:
        """Render navigation and warehouse configuration sidebar."""
        current = st.session_state["sim_params"]
        with st.sidebar:
            st.markdown(
                f'<div class="sidebar-brand">'
                f'<div class="sidebar-brand-title">SMART WAREHOUSE</div>'
                f'<div class="sidebar-brand-sub">Fleet Control &amp; Analytics</div>'
                f'<div class="sidebar-active-spec">'
                f'<span class="sidebar-active-dot"></span>'
                f'{current["width"]}×{current["height"]} · {current["num_robots"]}R · {current["algorithm"]}'
                f"</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown("### Navigation")
            page = st.radio(
                "Page",
                options=list(_PAGES),
                label_visibility="collapsed",
            )

            st.divider()
            st.markdown("### Warehouse Config")

            width = st.slider("Warehouse Width", min_value=8, max_value=30, value=int(current["width"]))
            height = st.slider("Warehouse Height", min_value=8, max_value=30, value=int(current["height"]))
            max_shelves = max(1, (width * height) // 3)
            default_shelves = min(int(current["num_shelves"]), max_shelves)
            num_shelves = st.slider(
                "Number of Shelves",
                min_value=1,
                max_value=max_shelves,
                value=default_shelves,
            )
            default_products = min(int(current["num_products"]), num_shelves)
            num_products = st.slider(
                "Number of Products",
                min_value=1,
                max_value=num_shelves,
                value=default_products,
            )
            max_robots = min(20, max(1, (width * height) - num_shelves - 2))
            default_robots = min(int(current["num_robots"]), max_robots)
            num_robots = st.slider(
                "Number of Robots",
                min_value=1,
                max_value=max_robots,
                value=default_robots,
            )

            st.divider()
            st.markdown("### Algorithm & Speed")
            algorithm = st.selectbox(
                "Pathfinding Algorithm",
                options=["A*", "BFS"],
                index=0 if current["algorithm"] == "A*" else 1,
            )
            strategy = st.selectbox(
                "Task Assignment Strategy",
                options=["Nearest Available", "First Available"],
                index=0 if current["strategy"] == "Nearest Available" else 1,
            )
            sim_speed = st.slider(
                "Simulation Speed (ticks/sec)",
                min_value=1.0,
                max_value=20.0,
                value=5.0,
                step=1.0,
            )
            random_seed = int(
                st.number_input(
                    "Random Seed",
                    min_value=0,
                    max_value=99999,
                    value=int(current["random_seed"]),
                )
            )

            pending_params = {
                "width": width,
                "height": height,
                "num_robots": num_robots,
                "num_shelves": num_shelves,
                "num_products": num_products,
                "algorithm": algorithm,
                "strategy": strategy,
                "random_seed": random_seed,
                "max_steps": int(current.get("max_steps", 500)),
            }

            if pending_params != current:
                st.markdown(
                    '<div class="pending-notice">'
                    "<strong>Pending Changes:</strong> Rebuild the warehouse to apply your updated settings."
                    "</div>",
                    unsafe_allow_html=True,
                )
                if st.button("Apply & Rebuild", width="stretch", type="primary"):
                    self._regenerate_simulation(pending_params)
                    st.rerun()

        return page, pending_params, sim_speed

    def _regenerate_simulation(self, params: dict[str, Any]) -> None:
        """Build a new warehouse and engine from `params` and update session state."""
        try:
            engine = self.build_engine(params)
            st.session_state["sim_params"] = dict(params)
            st.session_state["sim_engine"] = engine
            st.session_state["sim_status"] = "idle"
            st.session_state["sim_error"] = None
            self._clear_playback_buffer()
        except ValueError as exc:
            st.session_state["sim_error"] = str(exc)

    def _render_live_grid_and_stats(
        self, engine: SimulationEngine, sim_speed: float = 5.0
    ) -> None:
        """Render the zero-blink 60 FPS warehouse canvas, legend, and live KPIs."""
        status = str(st.session_state.get("sim_status", "idle"))
        frames = st.session_state.get("anim_frames")
        if status == "running" and isinstance(frames, list) and len(frames) > 0:
            render_frames = frames
        else:
            render_frames = [capture_frame(engine)]

        render_smooth_canvas(
            engine.warehouse,
            render_frames,
            status=status,
            sim_speed=sim_speed,
        )

    def _render_control_center(self, pending_params: dict[str, Any], sim_speed: float) -> None:
        """Render Page 1: Simulation Control Center."""
        engine: SimulationEngine = st.session_state["sim_engine"]
        status: str = st.session_state["sim_status"]
        active_params = st.session_state["sim_params"]

        header_col, badge_col = st.columns([4, 1], vertical_alignment="top")
        with header_col:
            st.markdown("## Simulation Control Center")
            _render_spec_chips(
                [
                    ("Grid", f"{engine.warehouse.width}×{engine.warehouse.height}"),
                    ("Shelves", str(len(engine.warehouse.shelves))),
                    ("Robots", str(len(engine.robots))),
                    ("Tasks", str(max(len(engine.warehouse.products), len(engine.tasks)))),
                    ("Path", str(active_params["algorithm"])),
                    ("Strategy", str(active_params["strategy"])),
                ]
            )
        with badge_col:
            st.markdown(
                f'<div class="status-wrap">'
                f'<span class="status-badge status-{status}">{status.upper()}</span></div>',
                unsafe_allow_html=True,
            )

        if st.session_state.get("sim_error"):
            st.error(f"Configuration error: {st.session_state['sim_error']}")

        if pending_params != active_params:
            st.info(
                "Sidebar parameters have changed. Click **Generate Warehouse** below to rebuild the grid with the updated configuration."
            )

        # Demonstration Mode Bar
        st.markdown(
            '<div class="demo-banner"><span class="demo-tag">DEMO</span>'
            "Predefined 15×15 Warehouse · 25 Shelves · 30 Collection Tasks · 3 Robots · A* · Nearest Available</div>",
            unsafe_allow_html=True,
        )
        d1, d2 = st.columns(2, gap="medium")
        load_demo_clicked = d1.button("Load Demo Scenario", width="stretch")
        quick_comp_clicked = d2.button("Quick Comparison (1 vs 3 vs 5 Robots)", width="stretch")

        if load_demo_clicked:
            st.session_state["sim_params"] = dict(self._DEMO_PARAMS)
            st.session_state["sim_engine"] = self.build_demo_engine(num_robots=3)
            st.session_state["sim_status"] = "idle"
            st.session_state["sim_error"] = None
            self._clear_playback_buffer()
            st.rerun()

        if quick_comp_clicked:
            with st.spinner("Running 1, 3, and 5 robot simulations on the demo scenario..."):
                st.session_state["demo_comparison"] = self.run_demo_comparison()

        # Action Controls (grouped into two balanced rows to prevent button text wrapping)
        st.markdown('<div class="control-group-label">Playback &amp; Setup Controls</div>', unsafe_allow_html=True)
        r1c1, r1c2, r1c3, r1c4 = st.columns(4, gap="small")
        start_clicked = r1c1.button(
            "Start Simulation",
            width="stretch",
            disabled=status in ("running", "completed"),
        )
        pause_clicked = r1c2.button(
            "Pause Simulation",
            width="stretch",
            disabled=status != "running",
        )
        resume_clicked = r1c3.button(
            "Resume Simulation",
            width="stretch",
            disabled=status != "paused",
        )
        reset_clicked = r1c4.button("Reset Simulation", width="stretch")

        r2c1, r2c2 = st.columns(2, gap="small")
        gen_clicked = r2c1.button("Generate Warehouse", width="stretch", type="primary")
        run_all_clicked = r2c2.button(
            "Run Until Completion",
            width="stretch",
            disabled=status == "completed",
        )

        if gen_clicked:
            self._regenerate_simulation(pending_params)
            st.rerun()
        elif reset_clicked:
            self._regenerate_simulation(st.session_state["sim_params"])
            st.rerun()
        elif start_clicked:
            if engine.current_step == 0 and not _is_simulation_complete(engine):
                engine.step()
            if _is_simulation_complete(engine):
                st.session_state["sim_status"] = "completed"
                self._clear_playback_buffer()
            else:
                st.session_state["sim_status"] = "running"
                self._start_playback_buffer(engine, sim_speed)
            st.rerun()
        elif pause_clicked:
            st.session_state["sim_status"] = "paused"
            self._clear_playback_buffer()
            st.rerun()
        elif resume_clicked:
            if _is_simulation_complete(engine):
                st.session_state["sim_status"] = "completed"
                self._clear_playback_buffer()
            else:
                st.session_state["sim_status"] = "running"
                self._start_playback_buffer(engine, sim_speed)
            st.rerun()
        elif run_all_clicked:
            progress = st.progress(0.0, text="Running simulation to completion...")
            max_steps = engine.config.max_steps
            while not _is_simulation_complete(engine):
                engine.step()
                if engine.current_step % 10 == 0:
                    progress.progress(
                        min(1.0, engine.current_step / max_steps),
                        text=f"Tick {engine.current_step} / {max_steps}",
                    )
            progress.empty()
            st.session_state["sim_status"] = "completed"
            self._clear_playback_buffer()
            st.rerun()

        if st.session_state["sim_status"] == "running" and not st.session_state.get("anim_frames"):
            self._start_playback_buffer(engine, sim_speed)

        self._render_live_grid_and_stats(engine, sim_speed=sim_speed)

        demo_df = st.session_state.get("demo_comparison")
        if isinstance(demo_df, pd.DataFrame) and not demo_df.empty:
            st.divider()
            st.markdown("### Quick Comparison Results (1 vs 3 vs 5 Robots)")
            st.caption("Computed from actual simulation runs on the 15×15 Demo Scenario (25 shelves, 30 tasks, A*, Nearest Available).")
            st.dataframe(
                demo_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Avg Delivery Time (ticks)": st.column_config.NumberColumn(format="%.2f"),
                    "Throughput (tasks/100 ticks)": st.column_config.NumberColumn(format="%.2f"),
                    "Utilization (%)": st.column_config.ProgressColumn(
                        min_value=0, max_value=100, format="%.1f%%"
                    ),
                },
            )

            qc1, qc2 = st.columns(2, gap="medium")
            with qc1:
                st.plotly_chart(
                    ChartBuilder.scenario_comparison_chart(
                        demo_df,
                        "Completion Time (ticks)",
                        "Completion Time by Fleet Size",
                        "Ticks",
                        "#1D4ED8",
                    ),
                    width="stretch",
                )
            with qc2:
                st.plotly_chart(
                    ChartBuilder.scenario_comparison_chart(
                        demo_df,
                        "Throughput (tasks/100 ticks)",
                        "Throughput by Fleet Size",
                        "Tasks / 100 Ticks",
                        "#15803D",
                    ),
                    width="stretch",
                )

    def _render_performance_analytics(self) -> None:
        """Render Page 2: Performance Analytics."""
        engine: SimulationEngine = st.session_state["sim_engine"]
        metrics = MetricsCalculator.compute(engine)
        robot_df = _build_robot_table(engine)

        st.markdown("## Performance Analytics")
        st.caption("Operational KPIs and time-series telemetry from the active simulation run.")

        _render_kpi_grid(
            [
                ("Completed Tasks", str(metrics.completed_tasks), f"of {max(len(engine.warehouse.products), len(engine.tasks))} total", "#15803D"),
                ("Avg Delivery Time", f"{metrics.average_delivery_time:.2f}", "ticks per task", "#111111"),
                ("Total Distance", f"{metrics.total_distance_travelled}", "cells moved", "#111111"),
                ("Throughput", f"{metrics.throughput_per_100_steps:.2f}", "tasks / 100 ticks", "#1D4ED8"),
                ("Robot Utilization", f"{metrics.robot_utilization:.1f}%", "fleet active ratio", "#FF4D00"),
                ("Simulation Duration", f"{metrics.total_simulation_time}", "elapsed ticks", "#111111"),
            ],
            columns=3,
        )

        st.markdown("### Operational Trends & Robot Breakdown")
        r1c1, r1c2 = st.columns(2, gap="medium")
        with r1c1:
            st.plotly_chart(
                ChartBuilder.tasks_completed_over_time(engine.history),
                width="stretch",
            )
        with r1c2:
            st.plotly_chart(
                ChartBuilder.average_delivery_time_chart(list(engine.tasks.values())),
                width="stretch",
            )

        r2c1, r2c2 = st.columns(2, gap="medium")
        with r2c1:
            st.plotly_chart(
                ChartBuilder.robot_utilization_chart(robot_df),
                width="stretch",
            )
        with r2c2:
            st.plotly_chart(
                ChartBuilder.distance_travelled_chart(robot_df),
                width="stretch",
            )

        r3c1, r3c2 = st.columns(2, gap="medium")
        with r3c1:
            st.plotly_chart(
                ChartBuilder.waiting_time_chart(robot_df),
                width="stretch",
            )
        with r3c2:
            st.plotly_chart(
                ChartBuilder.tasks_by_robot_chart(robot_df),
                width="stretch",
            )

    def _render_scenario_comparison(self) -> None:
        """Render Page 3: Scenario Comparison."""
        engine: SimulationEngine = st.session_state["sim_engine"]
        params = st.session_state["sim_params"]
        saved: list[SavedScenario] = st.session_state["saved_scenarios"]

        st.markdown("## Scenario Comparison")
        st.caption("Save simulation runs, compare configurations side-by-side, and quantify improvements.")

        with st.form("save_scenario_form", clear_on_submit=False):
            default_name = (
                f"Run {len(saved) + 1} "
                f"({len(engine.robots)}R, {params['algorithm']}, {params['strategy']})"
            )
            col_name, col_btn = st.columns([3, 1], vertical_alignment="bottom")
            scenario_name = col_name.text_input("Scenario Name", value=default_name)
            submitted = col_btn.form_submit_button("Save Current Scenario", width="stretch", type="primary")
            if submitted:
                clean_name = scenario_name.strip() or default_name
                if any(s.name == clean_name for s in saved):
                    st.warning(f"A scenario named '{clean_name}' already exists. Choose a unique name.")
                else:
                    metrics = MetricsCalculator.compute(engine)
                    saved.append(
                        SavedScenario(
                            name=clean_name,
                            num_robots=len(engine.robots),
                            total_products=len(engine.warehouse.products),
                            width=engine.warehouse.width,
                            height=engine.warehouse.height,
                            num_shelves=len(engine.warehouse.shelves),
                            algorithm=str(params["algorithm"]),
                            strategy=str(params["strategy"]),
                            random_seed=int(params["random_seed"]),
                            metrics=metrics,
                        )
                    )
                    st.success(f"Saved scenario '{clean_name}' ({metrics.completed_tasks} tasks completed).")

        if not saved:
            st.info(
                "No scenarios saved yet. Run a simulation in the Control Center and click "
                "**Save Current Scenario** above to begin comparing."
            )
            return

        sel_col, clear_col = st.columns([4, 1], vertical_alignment="bottom")
        selected_names = sel_col.multiselect(
            "Select Scenarios to Compare",
            options=[s.name for s in saved],
            default=[s.name for s in saved],
        )
        if clear_col.button("Clear Saved Scenarios", width="stretch"):
            st.session_state["saved_scenarios"] = []
            st.rerun()

        selected = [s for s in saved if s.name in selected_names]
        if not selected:
            st.warning("Select at least one scenario to display comparison tables and charts.")
            return

        comp_rows = [
            {
                "Scenario": s.name,
                "Robots": s.num_robots,
                "Products": s.total_products,
                "Completion Time (ticks)": s.metrics.total_simulation_time,
                "Avg Delivery (ticks)": round(s.metrics.average_delivery_time, 2),
                "Throughput (tasks/100t)": round(s.metrics.throughput_per_100_steps, 2),
                "Total Distance (cells)": s.metrics.total_distance_travelled,
                "Utilization (%)": round(s.metrics.robot_utilization, 2),
                "Waiting Time (ticks)": s.metrics.total_waiting_time,
            }
            for s in selected
        ]
        comp_df = pd.DataFrame(comp_rows)

        st.markdown("#### Comparison Table")
        st.dataframe(
            comp_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Avg Delivery (ticks)": st.column_config.NumberColumn(format="%.2f"),
                "Throughput (tasks/100t)": st.column_config.NumberColumn(format="%.2f"),
                "Utilization (%)": st.column_config.ProgressColumn(
                    min_value=0, max_value=100, format="%.1f%%"
                ),
            },
        )

        # Best-performing scenario highlights (uniform CSS grid)
        st.markdown("#### Best-Performing Scenario per Metric")
        metric_goals = [
            ("Completion Time (ticks)", "min", "ticks", "Completion Time"),
            ("Avg Delivery (ticks)", "min", "ticks", "Avg Delivery Time"),
            ("Throughput (tasks/100t)", "max", "tasks / 100 ticks", "Throughput"),
            ("Total Distance (cells)", "min", "cells", "Total Distance"),
            ("Utilization (%)", "max", "%", "Utilization"),
            ("Waiting Time (ticks)", "min", "ticks", "Waiting Time"),
        ]
        best_cards_html: list[str] = []
        for col_name, direction, unit, short_label in metric_goals:
            best_idx = comp_df[col_name].idxmin() if direction == "min" else comp_df[col_name].idxmax()
            best_row = comp_df.loc[best_idx]
            best_cards_html.append(
                f'<div class="best-card">'
                f'<div class="kpi-label">Best {short_label}</div>'
                f'<div class="best-name">{best_row["Scenario"]}</div>'
                f'<div class="best-metric">{best_row[col_name]} {unit}</div>'
                f'</div>'
            )
        st.markdown(f'<div class="best-grid">{"".join(best_cards_html)}</div>', unsafe_allow_html=True)

        # Percentage improvement calculations vs baseline
        if len(selected) >= 2:
            st.markdown("#### Percentage Improvement vs. Baseline")
            base_col, _ = st.columns([1.5, 2.5])
            baseline_name = base_col.selectbox(
                "Baseline Scenario",
                options=[s.name for s in selected],
                index=0,
            )
            base_row = comp_df[comp_df["Scenario"] == baseline_name].iloc[0]
            imp_rows: list[dict[str, Any]] = []
            for _, row in comp_df.iterrows():
                if row["Scenario"] == baseline_name:
                    continue
                imp_entry: dict[str, Any] = {"Scenario": row["Scenario"]}
                for col_name, direction, _, short_label in metric_goals:
                    base_val = float(base_row[col_name])
                    curr_val = float(row[col_name])
                    if base_val == 0:
                        imp_entry[f"{short_label} (%)"] = "N/A"
                    else:
                        pct = (
                            ((base_val - curr_val) / base_val) * 100.0
                            if direction == "min"
                            else ((curr_val - base_val) / base_val) * 100.0
                        )
                        imp_entry[f"{short_label} (%)"] = f"{pct:+.1f}%"
                imp_rows.append(imp_entry)
            st.dataframe(pd.DataFrame(imp_rows), width="stretch", hide_index=True)

        # Comparison charts
        st.markdown("#### Comparison Charts")
        ch1, ch2 = st.columns(2, gap="medium")
        with ch1:
            st.plotly_chart(
                ChartBuilder.scenario_comparison_chart(
                    comp_df, "Throughput (tasks/100t)", "Throughput Comparison", "Tasks / 100 Ticks", "#15803D"
                ),
                width="stretch",
            )
        with ch2:
            st.plotly_chart(
                ChartBuilder.scenario_comparison_chart(
                    comp_df, "Avg Delivery (ticks)", "Average Delivery Time", "Ticks", "#1D4ED8"
                ),
                width="stretch",
            )

        ch3, ch4 = st.columns(2, gap="medium")
        with ch3:
            st.plotly_chart(
                ChartBuilder.scenario_comparison_chart(
                    comp_df, "Utilization (%)", "Fleet Utilization (%)", "Utilization (%)", "#1D4ED8"
                ),
                width="stretch",
            )
        with ch4:
            st.plotly_chart(
                ChartBuilder.scenario_comparison_chart(
                    comp_df, "Waiting Time (ticks)", "Total Waiting Time", "Wait Steps (Ticks)", "#D97706"
                ),
                width="stretch",
            )

    def _render_robot_monitoring(self) -> None:
        """Render Page 4: Robot Monitoring."""
        engine: SimulationEngine = st.session_state["sim_engine"]
        robot_df = _build_robot_table(engine)

        st.markdown("## Robot Monitoring")
        st.caption("Live fleet telemetry table and individual robot performance inspection.")

        if not engine.robots:
            st.info("No robots initialized in the current simulation.")
            return

        display_df = robot_df.rename(
            columns={
                "robot_id": "Robot ID",
                "position": "Current Position",
                "status": "Status",
                "assigned_task": "Assigned Task",
                "tasks_completed": "Tasks Completed",
                "products_collected": "Products Collected",
                "distance_travelled": "Distance (cells)",
                "active_time": "Active (ticks)",
                "idle_time": "Idle (ticks)",
                "waiting_time": "Wait (ticks)",
                "utilization_pct": "Utilization (%)",
            }
        )[
            [
                "Robot ID",
                "Current Position",
                "Status",
                "Assigned Task",
                "Tasks Completed",
                "Products Collected",
                "Distance (cells)",
                "Active (ticks)",
                "Idle (ticks)",
                "Wait (ticks)",
                "Utilization (%)",
            ]
        ]
        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Utilization (%)": st.column_config.ProgressColumn(
                    min_value=0, max_value=100, format="%.1f%%"
                ),
            },
        )

        st.divider()
        st.markdown("### Individual Robot Inspection")
        sel_col, info_col = st.columns([1.2, 2.8], vertical_alignment="bottom")
        selected_id = sel_col.selectbox(
            "Select Robot ID",
            options=[r.robot_id for r in engine.robots],
        )
        robot = next(r for r in engine.robots if r.robot_id == selected_id)
        row = robot_df[robot_df["robot_id"] == selected_id].iloc[0]
        info_col.caption(
            f"Inspecting {selected_id} · Current position {robot.position} · "
            f"{robot.products_collected} products collected · {robot.wait_steps} wait ticks"
        )

        _render_kpi_grid(
            [
                ("Status", robot.status.value.upper(), f"Pos: {robot.position}", "#1D4ED8"),
                ("Assigned Task", robot.current_task_id or "None", "active assignment", "#111111"),
                ("Tasks Completed", str(robot.tasks_completed), f"{robot.products_collected} products", "#15803D"),
                ("Distance Travelled", str(robot.distance_travelled), f"Wait: {robot.wait_steps} ticks", "#111111"),
                ("Utilization", f"{row['utilization_pct']:.1f}%", f"Active: {row['active_time']} ticks", "#FF4D00"),
            ],
            columns=5,
        )

        tick_logs_df = StatisticsAnalyzer.tick_logs_dataframe(engine.tick_logs)
        st.plotly_chart(
            ChartBuilder.robot_timeline_chart(tick_logs_df, selected_id),
            width="stretch",
        )

        robot_tasks = [
            {
                "Task ID": t.task_id,
                "Product": t.product_id or "-",
                "Status": t.status.value,
                "Created Tick": t.created_step,
                "Completed Tick": t.completed_step,
                "Delivery Duration (ticks)": t.total_delivery_duration,
            }
            for t in engine.tasks.values()
            if t.assigned_robot_id == selected_id
        ]
        st.markdown(f"#### Tasks Assigned to {selected_id}")
        if robot_tasks:
            st.dataframe(
                pd.DataFrame(robot_tasks),
                width="stretch",
                hide_index=True,
                column_config={
                    "Created Tick": st.column_config.NumberColumn(format="%d"),
                    "Completed Tick": st.column_config.NumberColumn(format="%d"),
                    "Delivery Duration (ticks)": st.column_config.NumberColumn(format="%d"),
                },
            )
        else:
            st.info(f"{selected_id} has not been assigned any tasks yet.")

    def _render_experimental_results(self) -> None:
        """Render Page 5: Experimental Framework Results & Interpretation."""
        exp_dir = Path(__file__).resolve().parent.parent / "data" / "experiments"

        header_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
        with header_col:
            st.markdown("## Experimental Results & Findings")
            st.caption(
                "Primary Research Question: How does using multiple robots affect warehouse delivery performance?"
            )
        with btn_col:
            run_suite = st.button("Run / Re-Run Suite", width="stretch", type="primary")

        if run_suite:
            with st.spinner("Running Primary, Secondary, and Third experiments (5 seeds each)..."):
                ExperimentRunner().run_all_experiments(output_dir=exp_dir)
            st.success("Experimental suite completed and saved to data/experiments/.")

        primary_summary_path = exp_dir / "primary_summary.csv"
        required_files = (
            primary_summary_path,
            exp_dir / "primary_runs.csv",
            exp_dir / "secondary_pathfinding_summary.csv",
            exp_dir / "third_strategy_summary.csv",
            exp_dir / "interpretation.md",
            exp_dir / "experiment_config.json",
        )
        if not all(path.exists() for path in required_files):
            st.info(
                "No complete saved experimental results found yet. Click **Run / Re-Run Suite** above "
                "to execute all experiments and generate CSV reports."
            )
            return

        primary_summary = pd.read_csv(primary_summary_path)
        primary_runs = pd.read_csv(exp_dir / "primary_runs.csv")
        secondary_summary = pd.read_csv(exp_dir / "secondary_pathfinding_summary.csv")
        third_summary = pd.read_csv(exp_dir / "third_strategy_summary.csv")
        interpretation = (exp_dir / "interpretation.md").read_text(encoding="utf-8")
        config_data = json.loads((exp_dir / "experiment_config.json").read_text(encoding="utf-8"))

        st.markdown("### Interpretation Summary")
        st.markdown(
            f'<div class="interpretation-card">\n\n{interpretation}\n\n</div>',
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("### Primary Experiment: Fleet Size Scaling (1–5 Robots)")
        st.caption(
            f"Consistent 15×15 warehouse, {config_data['num_products']} products, "
            f"seeds {tuple(config_data['seeds'])}"
        )

        primary_display = pd.DataFrame(
            {
                "Scenario": primary_summary["scenario_id"],
                "Robots": primary_summary["num_robots"],
                "Runs": primary_summary["repetitions"],
                "Duration (ticks)": self._format_mean_std(primary_summary, "simulation_duration", 1),
                "Completed": self._format_mean_std(primary_summary, "completed_tasks", 1),
                "Avg Delivery (ticks)": self._format_mean_std(primary_summary, "average_delivery_time", 2),
                "Throughput (tasks/100t)": self._format_mean_std(primary_summary, "throughput", 2),
                "Utilization (%)": self._format_mean_std(primary_summary, "robot_utilization", 1),
                "Wait Time (ticks)": self._format_mean_std(primary_summary, "waiting_time", 1),
                "Distance (cells)": self._format_mean_std(primary_summary, "total_distance", 0),
            }
        )
        st.dataframe(primary_display, width="stretch", hide_index=True)

        p1, p2 = st.columns(2, gap="medium")
        with p1:
            st.plotly_chart(
                ChartBuilder.experiment_metric_vs_robots(
                    primary_summary,
                    "simulation_duration",
                    "Robots vs Total Completion Time",
                    "Completion Time (Ticks)",
                    "#1D4ED8",
                ),
                width="stretch",
            )
        with p2:
            st.plotly_chart(
                ChartBuilder.experiment_metric_vs_robots(
                    primary_summary,
                    "average_delivery_time",
                    "Robots vs Average Delivery Time",
                    "Average Delivery Time (Ticks)",
                    "#1D4ED8",
                ),
                width="stretch",
            )

        p3, p4 = st.columns(2, gap="medium")
        with p3:
            st.plotly_chart(
                ChartBuilder.experiment_metric_vs_robots(
                    primary_summary,
                    "throughput",
                    "Robots vs Throughput",
                    "Throughput (Tasks / 100 Ticks)",
                    "#15803D",
                ),
                width="stretch",
            )
        with p4:
            st.plotly_chart(
                ChartBuilder.experiment_metric_vs_robots(
                    primary_summary,
                    "robot_utilization",
                    "Robots vs Robot Utilization",
                    "Robot Utilization (%)",
                    "#1D4ED8",
                ),
                width="stretch",
            )

        p5, p6 = st.columns(2, gap="medium")
        with p5:
            st.plotly_chart(
                ChartBuilder.experiment_metric_vs_robots(
                    primary_summary,
                    "waiting_time",
                    "Robots vs Average Waiting Time",
                    "Waiting Time (Ticks)",
                    "#D97706",
                ),
                width="stretch",
            )
        with p6:
            st.plotly_chart(
                ChartBuilder.experiment_metric_vs_robots(
                    primary_summary,
                    "total_distance",
                    "Robots vs Total Distance Travelled",
                    "Total Distance (Cells)",
                    "#4A463E",
                ),
                width="stretch",
            )

        with st.expander("View Full Raw Primary Summary & Individual Runs (CSV)"):
            st.caption("Complete aggregated statistics (mean, min, max, std) and per-seed run logs.")
            st.dataframe(primary_summary, width="stretch", hide_index=True)
            st.dataframe(primary_runs, width="stretch", hide_index=True)

        st.divider()
        s_col, t_col = st.columns(2, gap="medium")
        with s_col:
            st.markdown("### Secondary Experiment: BFS vs A*")
            secondary_display = pd.DataFrame(
                {
                    "Algorithm": secondary_summary["algorithm"],
                    "Runs": secondary_summary["repetitions"],
                    "Exec Time (ms)": self._format_mean_std(secondary_summary, "execution_time_ms", 2),
                    "Nodes Explored": self._format_mean_std(secondary_summary, "nodes_explored", 2),
                    "Path Length": secondary_summary["path_length_mean"].round(2),
                    "Success (%)": secondary_summary["success_rate_mean"].round(1),
                }
            )
            st.dataframe(secondary_display, width="stretch", hide_index=True)
            st.plotly_chart(
                ChartBuilder.pathfinding_comparison_chart(secondary_summary),
                width="stretch",
            )
        with t_col:
            st.markdown("### Third Experiment: Task Allocation Strategies")
            third_display = pd.DataFrame(
                {
                    "Strategy": third_summary["strategy"],
                    "Runs": third_summary["repetitions"],
                    "Completion (ticks)": self._format_mean_std(third_summary, "total_completion_time", 1),
                    "Avg Delivery (ticks)": self._format_mean_std(third_summary, "average_delivery_time", 2),
                    "Distance (cells)": self._format_mean_std(third_summary, "total_distance", 0),
                    "Utilization (%)": third_summary["robot_utilization_mean"].round(1),
                }
            )
            st.dataframe(third_display, width="stretch", hide_index=True)
            st.plotly_chart(
                ChartBuilder.strategy_comparison_chart(third_summary),
                width="stretch",
            )

    def render(self) -> None:
        """Initialize and render the multi-page Streamlit dashboard."""
        st.set_page_config(
            page_title="Smart Warehouse Robot Simulator",
            layout="wide",
        )
        _inject_styles()
        self._init_session_state()

        page, pending_params, sim_speed = self._render_sidebar()
        self._sync_running_engine(sim_speed)

        if page == "Simulation Control Center":
            self._render_control_center(pending_params, sim_speed)
        elif page == "Performance Analytics":
            self._render_performance_analytics()
        elif page == "Scenario Comparison":
            self._render_scenario_comparison()
        elif page == "Robot Monitoring":
            self._render_robot_monitoring()
        elif page == "Experimental Results":
            self._render_experimental_results()
