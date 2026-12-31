"""Streamlit UI for TicketRaiser — AI-Powered IT Support Ticket Management System.

The primary landing workspace reproduces the exact visual composition, proportions,
warm-stone canvas, top pill tray, hand-drawn lime loop around "Ticket Workspace",
centered 2-line headline, and scattered rectangular white tables with surrounding
chairs (linked directly to real Neon PostgreSQL ticket records).

Below the canvas on the same scrollable page sits the selected ticket detail view
and the complete searchable, filterable ticket table. Secondary AI/admin views
(Overview Dashboard, Semantic Search, RAG Reply, Incident Radar, Create/View/Update)
remain fully accessible from the collapsible control rail.

Entry point for local runs and Streamlit Community Cloud: app/main.py
"""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import load_settings  # noqa: E402
from app.db import DatabaseConfigError, get_db_size_report  # noqa: E402
from app.radar import (  # noqa: E402
    DEMO_BATCH_TAG,
    cleanup_login_demo_tickets,
    detect_and_save_incidents,
    get_existing_demo_ticket_ids,
    seed_login_demo_tickets,
)
from app.rag import _is_placeholder, draft_rag_reply  # noqa: E402
from app.search import find_solve_before_submit_suggestions, search_tickets  # noqa: E402
from app.tickets import (  # noqa: E402
    NEXT_ALLOWED_STATUS,
    PRIORITIES,
    PRODUCT_AREAS,
    STATUS_ORDER,
    InvalidStatusTransitionError,
    TicketNotFoundError,
    create_ticket,
    get_ticket,
    get_ticket_stats,
    is_meaningful_resolution,
    list_workspace_canvas_tickets,
    parse_ticket_lookup_id,
    search_table_tickets,
    update_ticket,
)

st.set_page_config(
    page_title="TicketRaiser — Ticket Workspace",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NAV_SECTIONS = (
    "Ticket Workspace",
    "Overview Dashboard",
    "Create Ticket",
    "View Ticket",
    "Update Ticket",
    "Semantic Search",
    "RAG Reply",
    "Incident Radar",
)

# Exact spatial composition matching the reference screenshot:
# 6 slots arranged organically around the centered headline.
TABLE_SLOTS = [
    # (css_class, top, left, orientation, chair_count, default_selected)
    ("tw-slot-k1", "54%", "72%", "horiz", 4, False),   # bottom-right (like K-1)
    ("tw-slot-k2", "14%", "13%", "horiz", 4, False),   # top-left (like K-2)
    ("tw-slot-k3", "70%", "47.5%", "vert", 4, False),  # bottom-center vertical (like K-3)
    ("tw-slot-k4", "45%", "6%", "compact", 2, False),  # mid-left compact (like K-4)
    ("tw-slot-k6", "65%", "22%", "compact", 2, True),  # lower-left framed (like K-6)
    ("tw-slot-k5", "16%", "74%", "horiz", 4, False),   # top-right companion
]

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    /* Clean white outer stage matching reference screenshot framing */
    .stApp {
        background-color: #FFFFFF;
        color: #1A1E24;
        font-family: "Plus Jakarta Sans", "DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    /* Minimize Streamlit chrome padding so canvas sits cleanly like the screenshot */
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2.2rem !important;
    }
    .block-container {
        padding-top: 0.7rem !important;
        padding-bottom: 3rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        max-width: 1320px !important;
    }

    /* Matte charcoal collapsible control rail */
    section[data-testid="stSidebar"] {
        background-color: #1C1C1B;
        border-right: 1px solid #2D2D2A;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] {
        color: #D2D1CC !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        padding: 0.35rem 0.6rem;
        border-radius: 8px;
        margin-bottom: 0.15rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: #2B2B28;
    }
    section[data-testid="stSidebar"] code {
        background-color: #2A2A27 !important;
        color: #C6F135 !important;
        border: 1px solid #3A3A36;
        border-radius: 6px;
        padding: 0.1rem 0.35rem;
    }
    section[data-testid="stSidebar"] button {
        background-color: #2A2A27 !important;
        color: #F5F4F0 !important;
        border: 1px solid #3D3D39 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] button:hover {
        background-color: #C6F135 !important;
        color: #141413 !important;
        border-color: #C6F135 !important;
    }

    /* =====================================================================
       EXACT REFERENCE CANVAS (warm-stone rounded board with centered title,
       top pill switcher, lime scribble loop, and positioned white tables)
       ===================================================================== */
    .tw-stage {
        position: relative;
        width: 100%;
        min-height: 600px;
        background-color: #F0EFEC;
        border-radius: 26px;
        overflow: hidden;
        margin: 0.1rem auto 1rem auto;
        border: 1px solid #E4E3DE;
    }

    /* Faint decorative lime-yellow scribbles along the left edge */
    .tw-scribble-left {
        position: absolute;
        left: -18px;
        top: 105px;
        width: 82px;
        height: 150px;
        pointer-events: none;
        opacity: 0.55;
    }
    .tw-scribble-bottom {
        position: absolute;
        left: -12px;
        bottom: -24px;
        width: 96px;
        height: 110px;
        pointer-events: none;
        opacity: 0.55;
    }

    /* Top centered pill navigation tray: All Tickets | Open | In Progress */
    .tw-top-nav {
        position: absolute;
        top: 52px;
        left: 50%;
        transform: translateX(-50%);
        display: inline-flex;
        align-items: center;
        background: #E5E4DF;
        padding: 4px;
        border-radius: 7px;
        gap: 2px;
        z-index: 10;
    }
    .tw-nav-pill {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 5px;
        font-size: 11.5px;
        font-weight: 500;
        color: #666662 !important;
        text-decoration: none !important;
        white-space: nowrap;
        transition: all 0.15s ease;
    }
    .tw-nav-pill:hover {
        color: #1A1A19 !important;
    }
    .tw-nav-pill.active {
        background: #1B1B1A;
        color: #FFFFFF !important;
        font-weight: 600;
    }

    /* Centerpiece: hand-drawn lime loop around "Ticket Workspace" + 2-line headline */
    .tw-centerpiece {
        position: absolute;
        top: 30%;
        left: 50%;
        transform: translateX(-50%);
        text-align: center;
        z-index: 6;
        pointer-events: none;
        width: min(640px, 84%);
    }
    .tw-badge-wrap {
        position: relative;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 12px 26px;
        margin-bottom: 10px;
    }
    .tw-badge-svg {
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        pointer-events: none;
    }
    .tw-badge-text {
        position: relative;
        font-size: 13px;
        font-weight: 500;
        color: #1F2429;
        letter-spacing: -0.01em;
    }
    .tw-headline {
        font-family: "Plus Jakarta Sans", "DM Sans", sans-serif;
        font-size: clamp(2.1rem, 4.1vw, 3.25rem);
        font-weight: 500;
        line-height: 1.12;
        letter-spacing: -0.032em;
        color: #1A1F25;
        margin: 0;
    }

    /* Individual table anchor wrapper */
    .tw-table-link {
        position: absolute;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        text-decoration: none !important;
        z-index: 12;
        cursor: pointer;
        transition: transform 0.16s ease;
    }
    .tw-table-link:hover {
        transform: translateY(-2px);
        z-index: 25;
    }

    /* Selection bounding box frame (matches K-6 handle box in screenshot) */
    .tw-select-frame {
        position: relative;
        padding: 16px 20px;
        border: 1px solid transparent;
    }
    .tw-table-link.selected .tw-select-frame {
        border: 1px solid #3C3C39;
    }
    .tw-handle {
        display: none;
        position: absolute;
        width: 6px;
        height: 6px;
        background: #FFFFFF;
        border: 1px solid #3C3C39;
    }
    .tw-table-link.selected .tw-handle {
        display: block;
    }
    .tw-handle.tl { top: -3.5px; left: -3.5px; }
    .tw-handle.tr { top: -3.5px; right: -3.5px; }
    .tw-handle.bl { bottom: -3.5px; left: -3.5px; }
    .tw-handle.br { bottom: -3.5px; right: -3.5px; }

    /* Topic tooltip: strictly HIDDEN until hover! */
    .tw-hover-topic {
        position: absolute;
        bottom: calc(100% + 6px);
        left: 50%;
        transform: translateX(-50%) translateY(4px);
        background: #1B1B1A;
        color: #FFFFFF;
        padding: 6px 11px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 500;
        line-height: 1.3;
        white-space: nowrap;
        max-width: 240px;
        overflow: hidden;
        text-overflow: ellipsis;
        opacity: 0;
        visibility: hidden;
        pointer-events: none;
        transition: opacity 0.14s ease, transform 0.14s ease;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.14);
        z-index: 40;
    }
    .tw-table-link:hover .tw-hover-topic {
        opacity: 1;
        visibility: visible;
        transform: translateX(-50%) translateY(0);
    }

    /* Static subtle pill above the selected table matching "Give A Name To Table" */
    .tw-selected-tag {
        position: absolute;
        bottom: calc(100% + 8px);
        left: 50%;
        transform: translateX(-50%);
        background: #FFFFFF;
        border: 1px solid #DCDCD7;
        color: #26292E;
        padding: 3px 9px;
        border-radius: 5px;
        font-size: 10.5px;
        font-weight: 600;
        white-space: nowrap;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
        opacity: 0;
        pointer-events: none;
    }
    .tw-table-link.selected .tw-selected-tag {
        opacity: 1;
    }
    .tw-table-link.selected:hover .tw-selected-tag {
        opacity: 0;
    }

    /* White rectangular tabletop */
    .tw-table-assembly {
        position: relative;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .tw-table-top {
        position: relative;
        background: linear-gradient(180deg, #FFFFFF 0%, #FAF9F7 100%);
        border: 1px solid #E5E4DF;
        border-radius: 3px;
        box-shadow: 0 10px 24px rgba(32, 30, 26, 0.06), 0 2px 4px rgba(32, 30, 26, 0.03);
        display: flex;
        align-items: center;
        justify-content: center;
        z-index: 2;
    }
    .tw-table-top.horiz {
        width: 118px;
        height: 68px;
    }
    .tw-table-top.vert {
        width: 72px;
        height: 118px;
    }
    .tw-table-top.compact {
        width: 90px;
        height: 64px;
    }
    .tw-table-label {
        font-size: 11.5px;
        font-weight: 600;
        color: #5C5E62;
        letter-spacing: 0.01em;
        white-space: nowrap;
    }
    .tw-table-link.selected .tw-table-label {
        background: #F0F0EC;
        padding: 2px 7px;
        border-radius: 3px;
        color: #2B2D30;
    }

    /* Delicate top-down chairs positioned cleanly around each table.
       Visual fill reflects real Neon ticket response state:
       - active-created: subtle warm stone (customer submitted ticket)
       - active-reply:   soft lime tint (agent assigned / replied / resolved)
       - empty:          translucent white-gray ghost chair (waiting) */
    .tw-chair {
        position: absolute;
        z-index: 1;
        border: 1px solid #DCDCD6;
        background: rgba(255, 255, 255, 0.65);
        box-shadow: 0 3px 8px rgba(30, 28, 24, 0.04);
    }
    .tw-chair.active-created {
        background: #E7E6E0;
        border-color: #CFCFC8;
    }
    .tw-chair.active-reply {
        background: #E3F59A;
        border-color: #B4D734;
    }
    .tw-chair.active-resolved {
        background: #C6F135;
        border-color: #97BE19;
    }
    .tw-chair.empty {
        background: rgba(255, 255, 255, 0.45);
        border: 1px solid #E2E1DC;
    }

    /* Chair orientations */
    .tw-chair.top {
        width: 28px;
        height: 16px;
        border-radius: 8px 8px 4px 4px;
        top: -11px;
    }
    .tw-chair.bottom {
        width: 28px;
        height: 16px;
        border-radius: 4px 4px 8px 8px;
        bottom: -11px;
    }
    .tw-chair.left {
        width: 16px;
        height: 28px;
        border-radius: 8px 4px 4px 8px;
        left: -11px;
    }
    .tw-chair.right {
        width: 16px;
        height: 28px;
        border-radius: 4px 8px 8px 4px;
        right: -11px;
    }

    /* Subtle whisper-quiet legend pinned bottom-right inside canvas */
    .tw-legend {
        position: absolute;
        bottom: 14px;
        right: 20px;
        display: flex;
        align-items: center;
        gap: 12px;
        font-size: 10.5px;
        color: #777671;
        z-index: 8;
        flex-wrap: wrap;
    }
    .tw-legend-item {
        display: inline-flex;
        align-items: center;
        gap: 5px;
    }
    .tw-legend-dot {
        display: inline-block;
        width: 9px;
        height: 9px;
        border-radius: 3px;
        border: 1px solid #CFCEC8;
    }

    /* Empty canvas fallback note */
    .tw-empty-note {
        position: absolute;
        bottom: 24%;
        left: 50%;
        transform: translateX(-50%);
        font-size: 13px;
        color: #6B6A65;
        background: #FFFFFF;
        border: 1px solid #E0DFDA;
        padding: 8px 16px;
        border-radius: 8px;
    }

    /* Responsive fallback on narrow screens */
    @media (max-width: 820px) {
        .tw-stage {
            min-height: 760px;
        }
        .tw-slot-k1 { top: 68% !important; left: 56% !important; }
        .tw-slot-k2 { top: 18% !important; left: 6% !important; }
        .tw-slot-k3 { top: 82% !important; left: 40% !important; }
        .tw-slot-k4 { top: 52% !important; left: 4% !important; }
        .tw-slot-k6 { top: 68% !important; left: 6% !important; }
        .tw-slot-k5 { top: 18% !important; left: 56% !important; }
    }

    /* Clean secondary cards, pills & controls below the canvas */
    .tr-card {
        background: #FFFFFF;
        border: 1px solid #DAD9D6;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 0.85rem;
    }
    .tr-side-card {
        background: #252523;
        border: 1px solid #353532;
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
        margin-bottom: 0.8rem;
    }
    .tr-alert-card {
        background: #FFFFFF;
        border: 1px solid #434343;
        border-left: 5px solid #C6F135;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 0.85rem;
    }
    .tr-card-title {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #6E6D69;
        margin: 0 0 0.4rem 0;
    }
    .tr-side-card .tr-card-title { color: #9A9993; }
    .tr-card-value {
        font-size: 1.6rem;
        font-weight: 600;
        color: #1C1C1B;
        margin: 0;
        line-height: 1.15;
    }
    .tr-card-meta {
        font-size: 0.82rem;
        color: #6E6D69;
        margin: 0.3rem 0 0 0;
    }
    .tr-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.71rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        text-transform: uppercase;
        white-space: nowrap;
    }
    .tr-pill-open { background: #F1FBD0; color: #2E3D00; border: 1px solid #B7DF28; }
    .tr-pill-progress { background: #FEF3C7; color: #78350F; border: 1px solid #EAB308; }
    .tr-pill-resolved { background: #DCFCE7; color: #14532D; border: 1px solid #22C55E; }
    .tr-pill-closed { background: #E7E5E0; color: #434343; border: 1px solid #C6C4BE; }
    .tr-pill-ok { background: #C6F135; color: #141413 !important; border: 1px solid #B0DC1E; }
    .tr-pill-warn { background: #FEF3C7; color: #78350F !important; border: 1px solid #F59E0B; }
    .tr-pill-danger { background: #1C1C1B; color: #C6F135 !important; border: 1px solid #1C1C1B; }
    .tr-pill-neutral { background: #F4F3EF; color: #434343 !important; border: 1px solid #DAD9D6; }
    .tr-side-card .tr-pill-neutral { background: #333330; color: #E5E4DF !important; border: 1px solid #4A4A45; }

    div[data-testid="stMetric"] {
        background: #F7F6F3;
        border: 1px solid #E3E2DD;
        border-radius: 12px;
        padding: 0.85rem 1.05rem;
    }
    div[data-testid="stMetricLabel"] p {
        color: #6E6D69 !important;
        font-size: 0.72rem !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    div[data-testid="stMetricValue"] {
        color: #1C1C1B !important;
        font-weight: 600 !important;
    }

    button[kind="primary"] {
        border-radius: 8px !important;
        font-weight: 600 !important;
        background-color: #1B1B1A !important;
        color: #FFFFFF !important;
        border: 1px solid #1B1B1A !important;
    }
    button[kind="primary"]:hover {
        background-color: #C6F135 !important;
        color: #141413 !important;
        border-color: #A8D219 !important;
    }
    button[kind="secondary"] {
        border-radius: 8px !important;
        font-weight: 600 !important;
        border: 1px solid #D1D0CA !important;
        color: #1C1C1B !important;
        background-color: #FFFFFF !important;
    }
    button[kind="secondary"]:hover {
        border-color: #1B1B1A !important;
        background-color: #F4F3EF !important;
    }

    .tr-sidebar-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.38rem 0;
        border-bottom: 1px solid #32322F;
        font-size: 0.8rem;
        color: #D7D6D1;
    }
    .tr-sidebar-row strong { color: #FFFFFF !important; }
    .tr-sidebar-row:last-child { border-bottom: none; }
    .tr-brand {
        font-size: 1.4rem;
        font-weight: 700;
        color: #FFFFFF !important;
        letter-spacing: -0.025em;
        margin-bottom: 0.05rem;
    }
    .tr-brand-dot { color: #C6F135 !important; }
    .tr-brand-sub {
        font-size: 0.72rem;
        color: #9A9993 !important;
        margin-bottom: 1rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .tr-section-title {
        font-size: 1.32rem;
        font-weight: 600;
        color: #1C1C1B;
        letter-spacing: -0.02em;
        margin: 0.25rem 0 0.15rem 0;
    }
    .tr-section-sub {
        font-size: 0.86rem;
        color: #5C5B57;
        margin: 0 0 0.9rem 0;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #DAD9D6;
        border-radius: 10px;
        overflow: hidden;
    }
    hr { border-color: #E5E4DF !important; }
</style>
"""


def _invalidate_read_cache() -> None:
    """Clear Streamlit data cache immediately after any write so UI stays live."""
    st.cache_data.clear()


@st.cache_data(ttl=60, show_spinner=False)
def _cached_ticket_stats() -> dict[str, Any]:
    return get_ticket_stats()


@st.cache_data(ttl=45, show_spinner=False)
def _cached_canvas_tickets(status_filter: str | None, limit: int) -> list[dict[str, Any]]:
    return list_workspace_canvas_tickets(status_filter=status_filter, limit=limit)


@st.cache_data(ttl=45, show_spinner=False)
def _cached_table_tickets(
    query: str,
    status_filter: str | None,
    priority_filter: str | None,
    product_area_filter: str | None,
    source_filter: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    return search_table_tickets(
        query=query,
        status_filter=status_filter,
        priority_filter=priority_filter,
        product_area_filter=product_area_filter,
        source_filter=source_filter,
        limit=limit,
    )


@st.cache_data(ttl=120, show_spinner=False)
def _cached_db_size_report() -> dict[str, Any]:
    return get_db_size_report()


def _esc(val: object) -> str:
    return html.escape(str(val if val is not None else ""))


def _format_ts(ts) -> str:
    if ts is None:
        return "-"
    return ts.strftime("%Y-%m-%d %H:%M:%S UTC")


def _status_pill_html(status: str) -> str:
    cls_map = {
        "Open": "tr-pill-open",
        "In Progress": "tr-pill-progress",
        "Resolved": "tr-pill-resolved",
        "Closed": "tr-pill-closed",
    }
    return f'<span class="tr-pill {cls_map.get(status, "tr-pill-neutral")}">{_esc(status)}</span>'


def _section_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="tr-section-title">{_esc(title)}</div>'
        f'<div class="tr-section-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def _compute_chair_states(ticket: dict[str, Any], chair_count: int) -> list[tuple[str, str]]:
    """Map real Neon response information onto chair visual states.

    Returns list of (css_class, tooltip_label).
    """
    meta = ticket.get("metadata") or {}
    if not isinstance(meta, dict):
        meta = {}
    has_assignee = bool((ticket.get("assignee") or "").strip() and ticket.get("assignee") != "Unassigned")
    has_reply = bool(
        int(ticket.get("history_count") or 0) > 1
        or bool(str(meta.get("agent_first_reply") or "").strip())
        or ticket.get("status") in ("In Progress", "Resolved", "Closed")
    )
    has_resolution = is_meaningful_resolution(ticket.get("resolution_note"))

    seat_created = ("active-created", "Customer ticket created")
    seat_assigned = (
        ("active-reply", f"Assigned: {ticket.get('assignee')}")
        if has_assignee
        else ("empty", "Unassigned")
    )
    seat_reply = (
        ("active-reply", "Agent response / update logged")
        if has_reply
        else ("empty", "Awaiting agent response")
    )
    seat_resolved = (
        ("active-resolved", "Meaningful resolution recorded")
        if has_resolution
        else ("empty", "No verified resolution yet")
    )

    if chair_count == 2:
        return [seat_created, seat_resolved if has_resolution else seat_reply]
    return [seat_created, seat_assigned, seat_reply, seat_resolved]


def _build_chairs_html(orientation: str, states: list[tuple[str, str]]) -> str:
    if orientation == "horiz":
        positions = [
            ("top", "left: 18px;"),
            ("top", "right: 18px;"),
            ("bottom", "left: 18px;"),
            ("bottom", "right: 18px;"),
        ]
    elif orientation == "vert":
        positions = [
            ("left", "top: 18px;"),
            ("left", "bottom: 18px;"),
            ("right", "top: 18px;"),
            ("right", "bottom: 18px;"),
        ]
    else:  # compact (2 chairs left & right)
        positions = [
            ("left", "top: 50%; transform: translateY(-50%);"),
            ("right", "top: 50%; transform: translateY(-50%);"),
        ]

    parts = []
    for (side, pos_css), (state_cls, _label) in zip(positions, states):
        parts.append(f'<div class="tw-chair {side} {state_cls}" style="{pos_css}"></div>')
    return "".join(parts)


def _render_ticket_card(ticket: dict) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ticket ID", f"T-{ticket['ticket_id']}")
    c2.metric("Status", ticket["status"])
    c3.metric("Priority", ticket["priority"])
    c4.metric("Assignee", ticket["assignee"])

    ext_html = (
        f' &middot; External ID: <strong>{_esc(ticket["external_id"])}</strong>'
        if ticket.get("external_id")
        else ""
    )
    source_pill = (
        '<span class="tr-pill tr-pill-warn">Synthetic Demo</span>'
        if ticket.get("source") == "demo"
        else f'<span class="tr-pill tr-pill-neutral">{_esc(ticket.get("source", "app"))}</span>'
    )
    sl_pill = (
        '<span class="tr-pill tr-pill-ok">Indexed for RAG</span>'
        if ticket.get("has_verified_solution")
        else ""
    )

    st.markdown(
        f"""
        <div class="tr-card">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:0.6rem; flex-wrap:wrap;">
                <div style="font-size:1.12rem; font-weight:700; color:#1C1C1B;">{_esc(ticket['subject'])}</div>
                <div style="display:flex; gap:0.4rem; flex-wrap:wrap;">
                    {_status_pill_html(ticket['status'])}
                    {source_pill}
                    {sl_pill}
                </div>
            </div>
            <div class="tr-card-meta" style="margin-bottom:0.75rem;">
                Product Area: <strong>{_esc(ticket['product_area'])}</strong> &middot;
                Issue Type: <strong>{_esc(ticket.get('issue_type') or '-')}</strong>{ext_html}
            </div>
            <div class="tr-card-title">Description</div>
            <div style="color:#1F2937; font-size:0.94rem; line-height:1.55;">{_esc(ticket['description'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if ticket.get("resolution_note"):
        meaningful = is_meaningful_resolution(ticket["resolution_note"])
        border_col = "#16A34A" if meaningful else "#D97706"
        label = (
            "Resolution Note (Verified for Self-Learning)"
            if (ticket["status"] == "Resolved" and meaningful)
            else "Resolution Note (Not indexed as verified solution)"
        )
        st.markdown(
            f"""
            <div class="tr-card" style="border-left:4px solid {border_col};">
                <div class="tr-card-title" style="color:{border_col};">{_esc(label)}</div>
                <div style="color:#1F2937; font-size:0.94rem; line-height:1.55;">{_esc(ticket['resolution_note'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.caption(f"Created: {_format_ts(ticket.get('created_at'))}")
    m2.caption(f"Updated: {_format_ts(ticket.get('updated_at'))}")
    m3.caption(f"Resolved: {_format_ts(ticket.get('resolved_at'))}")
    m4.caption(
        f"Vector chunks: {ticket.get('embedding_chunks', 0)} "
        f"(synced: {_format_ts(ticket.get('embedding_updated_at'))})"
    )

    latest = ticket.get("latest_update")
    if latest:
        change_detail = f"{latest['field_changed']}"
        if latest.get("old_value") or latest.get("new_value"):
            change_detail += f": {latest.get('old_value') or 'None'} -> {latest.get('new_value') or 'None'}"
        if latest.get("note"):
            change_detail += f" — {latest['note']}"
        st.markdown(
            f"""
            <div class="tr-card">
                <div class="tr-card-title">Latest Update</div>
                <div style="font-size:0.9rem; color:#1C1C1B;">
                    <strong>{_esc(_format_ts(latest['changed_at']))}</strong>
                    by <code>{_esc(latest['changed_by'])}</code> &mdash; {_esc(change_detail)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.caption("No audit history entries logged for this imported ticket yet.")

    if ticket.get("metadata"):
        with st.expander("Additional Metadata"):
            st.json(ticket["metadata"])

    with st.expander("Full Audit History", expanded=bool(ticket.get("history"))):
        history = ticket.get("history") or []
        if not history:
            st.caption("No history rows recorded yet. Updates made here will appear with timestamps.")
        else:
            df_hist = pd.DataFrame(
                [
                    {
                        "Timestamp": _format_ts(h["changed_at"]),
                        "Field": h["field_changed"],
                        "Old Value": h["old_value"] or "-",
                        "New Value": h["new_value"] or "-",
                        "Note": h["note"] or "-",
                        "Changed By": h["changed_by"],
                    }
                    for h in history
                ]
            )
            st.dataframe(df_hist, use_container_width=True, hide_index=True)


def render_sidebar() -> str:
    cfg = load_settings()
    primary_key = cfg.gemini_api_key if cfg.llm_provider == "gemini" else cfg.groq_api_key
    fallback_key = cfg.groq_api_key if cfg.llm_fallback_provider == "groq" else cfg.gemini_api_key

    db_badge = (
        '<span class="tr-pill tr-pill-ok">Live</span>'
        if cfg.has_valid_database_url()
        else '<span class="tr-pill tr-pill-warn">Missing</span>'
    )
    prim_badge = (
        '<span class="tr-pill tr-pill-ok">Ready</span>'
        if not _is_placeholder(primary_key)
        else '<span class="tr-pill tr-pill-warn">Unset</span>'
    )
    fb_badge = (
        '<span class="tr-pill tr-pill-ok">Ready</span>'
        if not _is_placeholder(fallback_key)
        else '<span class="tr-pill tr-pill-neutral">Optional</span>'
    )

    st.sidebar.markdown(
        """
        <div class="tr-brand">TicketRaiser<span class="tr-brand-dot">.</span></div>
        <div class="tr-brand-sub">Control Rail</div>
        """,
        unsafe_allow_html=True,
    )

    selected_nav = st.sidebar.radio(
        "Workspace Views",
        NAV_SECTIONS,
        index=0,
        key="sidebar_nav_section",
    )

    st.sidebar.markdown(
        f"""
        <div class="tr-side-card" style="margin-top:0.8rem;">
            <div class="tr-card-title">System Status</div>
            <div class="tr-sidebar-row"><span>Neon PostgreSQL</span>{db_badge}</div>
            <div class="tr-sidebar-row"><span>Primary ({_esc(cfg.llm_provider)})</span>{prim_badge}</div>
            <div class="tr-sidebar-row"><span>Fallback ({_esc(cfg.llm_fallback_provider)})</span>{fb_badge}</div>
            <div class="tr-sidebar-row"><span>Embedding Dim</span><strong>{_esc(cfg.embedding_dim)}d</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.sidebar.button("Refresh Live Stats", use_container_width=True):
        _invalidate_read_cache()
        st.rerun()

    try:
        stats = _cached_ticket_stats()
        st.sidebar.markdown(
            f"""
            <div class="tr-side-card">
                <div class="tr-card-title">Live Snapshot</div>
                <div class="tr-sidebar-row"><span>Total Tickets</span><strong>{stats['total_tickets']:,}</strong></div>
                <div class="tr-sidebar-row"><span>Next ID</span><strong>T-{stats['next_ticket_id']:,}</strong></div>
                <div class="tr-sidebar-row"><span>KB Chunks</span><strong>{stats['total_kb_chunks']:,}</strong></div>
                <div class="tr-sidebar-row"><span>Self-Learned</span><strong>{stats['self_learned_vectors']:,}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    except DatabaseConfigError as exc:
        st.sidebar.error(str(exc))
    except Exception as exc:
        st.sidebar.warning(f"Stats unavailable: {exc}")

    return selected_nav


def view_ticket_workspace() -> None:
    """Exact visual recreation of the reference floor-plan screenshot wired to Neon."""
    qp = st.query_params
    active_filter = str(qp.get("filter", "All Tickets"))
    if active_filter not in ("All Tickets", "Open", "In Progress"):
        active_filter = "All Tickets"

    selected_tid_raw = qp.get("ticket_id", "")
    selected_tid: int | None = None
    if selected_tid_raw and str(selected_tid_raw).isdigit():
        selected_tid = int(selected_tid_raw)

    db_filter = None if active_filter == "All Tickets" else active_filter

    try:
        canvas_tickets = _cached_canvas_tickets(db_filter, len(TABLE_SLOTS))
    except DatabaseConfigError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Could not load workspace tickets from Neon: {exc}")
        return

    # Top pill navigation matching screenshot ("All Tickets | Open | In Progress")
    nav_links = []
    for label in ("All Tickets", "Open", "In Progress"):
        cls = "tw-nav-pill active" if label == active_filter else "tw-nav-pill"
        href = f"?filter={quote(label)}"
        nav_links.append(f'<a class="{cls}" href="{href}" target="_self">{_esc(label)}</a>')
    top_nav_html = f'<div class="tw-top-nav">{"".join(nav_links)}</div>'

    # Render each real Neon ticket as a positioned rectangular white table with chairs
    table_html_parts = []
    for idx, ticket in enumerate(canvas_tickets):
        css_cls, top, left, orientation, chair_count, default_sel = TABLE_SLOTS[idx]
        tid = int(ticket["ticket_id"])
        is_selected = (tid == selected_tid) if selected_tid is not None else default_sel
        sel_cls = " selected" if is_selected else ""

        chair_states = _compute_chair_states(ticket, chair_count)
        chairs_html = _build_chairs_html(orientation, chair_states)

        topic_preview = (ticket.get("subject") or "").strip()
        if len(topic_preview) > 54:
            topic_preview = topic_preview[:51].rstrip() + "..."

        selected_tag = (
            f'<div class="tw-selected-tag">Open T-{tid} Details</div>'
            if is_selected
            else ""
        )
        href = f"?filter={quote(active_filter)}&ticket_id={tid}"

        table_html_parts.append(
            f'<a class="tw-table-link {css_cls}{sel_cls}" href="{href}" target="_self" '
            f'style="top:{top}; left:{left};">'
            f'<div class="tw-select-frame">'
            f'<span class="tw-handle tl"></span><span class="tw-handle tr"></span>'
            f'<span class="tw-handle bl"></span><span class="tw-handle br"></span>'
            f'{selected_tag}'
            f'<div class="tw-hover-topic">{_esc(topic_preview)}</div>'
            f'<div class="tw-table-assembly">'
            f'{chairs_html}'
            f'<div class="tw-table-top {orientation}">'
            f'<span class="tw-table-label">T-{tid}</span>'
            f'</div>'
            f'</div>'
            f'</div>'
            f'</a>'
        )

    empty_note = (
        '<div class="tw-empty-note">No tickets found for this status filter in Neon.</div>'
        if not canvas_tickets
        else ""
    )

    stage_raw = f"""
<div class="tw-stage">
<svg class="tw-scribble-left" viewBox="0 0 90 160" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M-12 20 C 42 10, 68 58, 22 92 C -10 116, 48 136, 70 112" stroke="#D5EF5A" stroke-width="2" stroke-linecap="round"/></svg>
<svg class="tw-scribble-bottom" viewBox="0 0 110 110" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M-10 95 C 18 28, 72 44, 54 112" stroke="#D5EF5A" stroke-width="2" stroke-linecap="round"/></svg>
{top_nav_html}
<div class="tw-centerpiece">
<div class="tw-badge-wrap">
<svg class="tw-badge-svg" viewBox="0 0 160 52" fill="none" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="none"><path d="M12 29 C 16 9, 136 5, 148 23 C 156 36, 118 46, 70 46 C 24 46, 4 38, 12 22 C 20 8, 120 7, 144 26" stroke="#D5EF5A" stroke-width="1.9" stroke-linecap="round"/></svg>
<span class="tw-badge-text">Ticket Workspace</span>
</div>
<h1 class="tw-headline">Manage IT Support<br/>Tickets Effortlessly</h1>
</div>
{''.join(table_html_parts)}
{empty_note}
<div class="tw-legend">
<span class="tw-legend-item"><span class="tw-legend-dot" style="background:#E7E6E0;"></span>Created</span>
<span class="tw-legend-item"><span class="tw-legend-dot" style="background:#E3F59A; border-color:#B4D734;"></span>Agent Reply / Assigned</span>
<span class="tw-legend-item"><span class="tw-legend-dot" style="background:#C6F135; border-color:#97BE19;"></span>Resolved</span>
<span class="tw-legend-item"><span class="tw-legend-dot" style="background:rgba(255,255,255,0.55);"></span>Waiting</span>
</div>
</div>
"""
    st.markdown(stage_raw, unsafe_allow_html=True)

    # Compact quiet action strip right underneath the canvas (keeps canvas spotless)
    a_left, a_mid, a_right = st.columns([1.4, 3.6, 1.2])
    with a_left:
        if st.button("Add Ticket", type="primary", use_container_width=True, key="ws_toggle_add"):
            st.session_state["ws_show_add"] = not st.session_state.get("ws_show_add", False)
    with a_mid:
        st.caption(
            f"Showing {len(canvas_tickets)} live ticket(s) from Neon ({active_filter}). "
            "Hover a table to reveal its topic. Click any table to open full details. "
            "Open the top-left sidebar for RAG Reply, Semantic Search, Incident Radar, and Analytics."
        )
    with a_right:
        if selected_tid is not None:
            if st.button("Close Details", use_container_width=True, key="ws_close_details"):
                st.query_params.pop("ticket_id", None)
                st.rerun()

    # Inline Add Ticket drawer -> creates real Neon ticket and places it on the canvas!
    if st.session_state.get("ws_show_add", False):
        st.markdown('<div class="tr-card" style="border-left:4px solid #C6F135;">', unsafe_allow_html=True)
        tab_create(compact=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Clicked table detail panel (complete ticket details + quick update)
    if selected_tid is not None:
        ticket_obj = get_ticket(selected_tid)
        st.divider()
        if not ticket_obj:
            st.warning(f"Ticket T-{selected_tid} was not found in Neon.")
        else:
            _section_header(f"Ticket T-{selected_tid} Details", "Live record retrieved from Neon PostgreSQL.")
            _render_ticket_card(ticket_obj)
            with st.expander(f"Update T-{selected_tid} Status / Assignee / Resolution Note"):
                _render_inline_update_form(ticket_obj, key_prefix="ws_upd")

    # Vertically scrollable section directly below the canvas:
    # Complete searchable and filterable ticket table from Neon
    st.divider()
    _section_header(
        "All Tickets Directory",
        "Scrollable, searchable, and filterable live table powered by Neon PostgreSQL.",
    )

    f1, f2, f3, f4, f5 = st.columns([2.2, 1.0, 1.0, 1.2, 0.9])
    with f1:
        tbl_query = st.text_input(
            "Search",
            placeholder="Search ID, subject, description, or assignee...",
            key="ws_table_search",
            label_visibility="collapsed",
        )
    with f2:
        default_st_idx = 0
        if active_filter in STATUS_ORDER:
            default_st_idx = STATUS_ORDER.index(active_filter) + 1
        tbl_status = st.selectbox("Status", ["All", *STATUS_ORDER], index=default_st_idx, key="ws_tbl_status", label_visibility="collapsed")
    with f3:
        tbl_priority = st.selectbox("Priority", ["All", *PRIORITIES], index=0, key="ws_tbl_priority", label_visibility="collapsed")
    with f4:
        tbl_area = st.selectbox("Product Area", ["All", *PRODUCT_AREAS], index=0, key="ws_tbl_area", label_visibility="collapsed")
    with f5:
        tbl_source = st.selectbox("Source", ["All", "app", "kaggle", "demo"], index=0, key="ws_tbl_source", label_visibility="collapsed")

    rows = _cached_table_tickets(
        query=tbl_query,
        status_filter=None if tbl_status == "All" else tbl_status,
        priority_filter=None if tbl_priority == "All" else tbl_priority,
        product_area_filter=None if tbl_area == "All" else tbl_area,
        source_filter=None if tbl_source == "All" else tbl_source,
        limit=100,
    )

    if not rows:
        st.info("No tickets match your current search and filters.")
    else:
        st.caption(f"Showing {len(rows)} matching ticket(s) (latest 100).")
        df_rows = pd.DataFrame(
            [
                {
                    "Ticket": f"T-{r['ticket_id']}",
                    "Subject": r["subject"],
                    "Status": r["status"],
                    "Priority": r["priority"],
                    "Product Area": r["product_area"],
                    "Assignee": r["assignee"],
                    "Responses": int(r["history_count"] or 0),
                    "Source": r["source"],
                    "Updated": _format_ts(r["updated_at"]),
                }
                for r in rows
            ]
        )
        st.dataframe(df_rows, use_container_width=True, hide_index=True, height=380)

        p1, p2 = st.columns([3, 1])
        with p1:
            pick_label = st.selectbox(
                "Quick open ticket details",
                [f"T-{r['ticket_id']} — {r['subject'][:68]}" for r in rows],
                key="ws_quick_pick",
                label_visibility="collapsed",
            )
        with p2:
            if st.button("Open Selected Ticket", use_container_width=True, key="ws_open_pick"):
                picked_id = int(pick_label.split(" ")[0].replace("T-", ""))
                st.query_params["filter"] = active_filter
                st.query_params["ticket_id"] = str(picked_id)
                st.rerun()


def _render_inline_update_form(ticket: dict[str, Any], key_prefix: str = "upd") -> None:
    cur_status = ticket["status"]
    allowed_next = NEXT_ALLOWED_STATUS[cur_status]
    allow_test_invalid = st.checkbox(
        "Show all statuses (to test invalid-jump blocking)",
        value=False,
        key=f"{key_prefix}_show_all_{ticket['ticket_id']}",
    )
    status_options = list(STATUS_ORDER) if allow_test_invalid else [cur_status] + ([allowed_next] if allowed_next else [])

    with st.form(f"{key_prefix}_form_{ticket['ticket_id']}"):
        c1, c2, c3 = st.columns(3)
        with c1:
            new_status = st.selectbox("Status", status_options, index=0)
        with c2:
            new_assignee = st.text_input("Assignee", value=ticket["assignee"])
        with c3:
            prio_idx = PRIORITIES.index(ticket["priority"]) if ticket["priority"] in PRIORITIES else 1
            new_priority = st.selectbox("Priority", PRIORITIES, index=prio_idx)

        note = st.text_area(
            "Progress / Audit Note",
            placeholder="Describe investigation steps, handoff reason, or update...",
            height=80,
        )
        resolution_note = st.text_area(
            "Resolution Note (required when moving to Resolved — indexed for Self-Learning)",
            value=ticket.get("resolution_note") or "",
            placeholder="Describe the concrete fix (15+ characters, 3+ words)...",
            height=85,
        )
        changed_by = st.text_input("Updated By", value="support_agent")
        save = st.form_submit_button("Save Update and Refresh Vector", type="primary", use_container_width=True)

    if save:
        try:
            with st.spinner("Updating ticket, logging history, and refreshing embedding..."):
                updated = update_ticket(
                    int(ticket["ticket_id"]),
                    new_status=new_status,
                    new_assignee=new_assignee,
                    new_priority=new_priority,
                    note=note or None,
                    resolution_note=(
                        resolution_note
                        if resolution_note.strip() != (ticket.get("resolution_note") or "").strip()
                        else None
                    ),
                    changed_by=changed_by.strip() or "support_agent",
                )
            if updated.get("changes_logged", 0) == 0:
                st.info("No changes detected — ticket unchanged.")
            else:
                _invalidate_read_cache()
                rag_status = (
                    "Indexed into RAG & Solve Before Submit as a verified solution."
                    if updated.get("has_verified_solution")
                    else "Vector metadata refreshed."
                )
                st.success(
                    f"Updated T-{updated['ticket_id']} -> {updated['status']} "
                    f"({updated['changes_logged']} change(s) logged, "
                    f"{updated['embedding_chunks']} vector chunk(s) refreshed). {rag_status}"
                )
                st.rerun()
        except InvalidStatusTransitionError as exc:
            st.error(f"Transition blocked: {exc}")
        except (TicketNotFoundError, ValueError, DatabaseConfigError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Failed to update ticket: {exc}")


def tab_overview() -> None:
    _section_header(
        "Overview Dashboard",
        "Live metrics, distributions, filters, and storage breakdown pulled directly from Neon PostgreSQL.",
    )
    try:
        stats = _cached_ticket_stats()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Tickets", f"{stats['total_tickets']:,}")
        c2.metric("Highest Ticket ID", f"T-{stats['max_ticket_id']:,}")
        c3.metric("Next Created ID", f"T-{stats['next_ticket_id']:,}")
        c4.metric("Self-Learned Vectors", f"{stats['self_learned_vectors']:,}")

        st.markdown("#### Breakdown by Status")
        total = max(stats["total_tickets"], 1)
        cols = st.columns(len(STATUS_ORDER))
        for col, st_name in zip(cols, STATUS_ORDER):
            count = stats["by_status"].get(st_name, 0)
            pct = (count / total) * 100
            col.markdown(
                f"""
                <div class="tr-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span class="tr-card-title" style="margin:0;">{_esc(st_name)}</span>
                        {_status_pill_html(st_name)}
                    </div>
                    <div class="tr-card-value" style="margin-top:0.55rem;">{count:,}</div>
                    <div class="tr-card-meta">{pct:.1f}% of all tickets</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        chart_l, chart_r = st.columns(2)
        with chart_l:
            st.markdown("#### Priority Distribution")
            prio_data = [
                {"Priority": p, "Tickets": stats["by_priority"].get(p, 0)}
                for p in PRIORITIES
            ]
            st.bar_chart(pd.DataFrame(prio_data).set_index("Priority"), color="#1C1C1B")
        with chart_r:
            st.markdown("#### Product Area Distribution")
            if stats["by_area"]:
                area_df = pd.DataFrame(
                    [{"Product Area": k, "Tickets": v} for k, v in stats["by_area"].items()]
                ).set_index("Product Area")
                st.bar_chart(area_df, color="#9CC418")
            else:
                st.caption("No product area data available yet.")

        with st.expander("Neon Database Storage Report"):
            report = _cached_db_size_report()
            st.write(
                f"**Total DB Size:** {report['summary']['total_pretty']} "
                f"({report['summary']['total_bytes'] / (1024**2):.2f} MB / 1024 MB free limit)"
            )
            st.dataframe(pd.DataFrame(report["tables"]), use_container_width=True, hide_index=True)
    except DatabaseConfigError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Could not load overview: {exc}")


def tab_create(compact: bool = False) -> None:
    if not compact:
        _section_header(
            "Create New Ticket",
            "Check for existing fixes before submitting (Solve Before Submit), or create a new sequence-backed ticket indexed into pgvector.",
        )
    else:
        st.markdown("#### Add New Ticket")

    prefix = "ws_add" if compact else "create"
    col_left, col_right = st.columns([2, 1])
    with col_left:
        subject = st.text_input(
            "Subject *",
            placeholder="e.g., Unable to sign in with MFA verification code",
            key=f"{prefix}_subject_input",
        )
        description = st.text_area(
            "Description *",
            height=130,
            placeholder="Describe the issue, error message, and steps already tried...",
            key=f"{prefix}_desc_input",
        )
    with col_right:
        product_area = st.selectbox("Product Area *", PRODUCT_AREAS, index=0, key=f"{prefix}_area_input")
        priority = st.selectbox("Priority *", PRIORITIES, index=1, key=f"{prefix}_priority_input")
        assignee = st.text_input("Assignee (optional)", placeholder="Unassigned", key=f"{prefix}_assignee_input")
        created_by = st.text_input("Created By", value="support_agent", key=f"{prefix}_by_input")

    btn_check, btn_submit = st.columns([1, 1])
    with btn_check:
        check_solutions = st.button("Check Similar Solutions Before Submit", use_container_width=True, key=f"{prefix}_sbs_btn")
    with btn_submit:
        submit_ticket = st.button("Create Ticket", type="primary", use_container_width=True, key=f"{prefix}_submit_btn")

    if check_solutions:
        try:
            with st.spinner("Searching Neon vectors for similar resolved tickets and help docs..."):
                sbs = find_solve_before_submit_suggestions(subject, description)
            st.session_state[f"{prefix}_sbs_result"] = sbs
        except DatabaseConfigError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Could not check similar solutions: {exc}")

    sbs_res = st.session_state.get(f"{prefix}_sbs_result")
    if sbs_res:
        st.markdown(
            """
            <div class="tr-card" style="border-left:4px solid #C6F135;">
                <div class="tr-card-title" style="color:#434343;">Solve Before Submit Suggestions</div>
                <div style="font-size:0.85rem; color:#5C5B57;">
                    Suggestions are evidence-backed similarity hints, not guaranteed fixes.
                    You can still click <strong>Create Ticket</strong> if none solve the issue.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"{sbs_res['message']} (Top similarity: {sbs_res['max_similarity']:.3f})")
        s_t, s_d = st.columns(2)
        with s_t:
            st.markdown("**Similar Resolved Tickets**")
            if not sbs_res["tickets"]:
                st.caption("No resolved tickets exceeded the threshold.")
            for t in sbs_res["tickets"]:
                with st.expander(f"T-{t['ticket_id']} | sim={t['similarity']:.3f}"):
                    st.write(f"**Issue:** {t['description']}")
                    st.success(f"Resolution: {t.get('resolution_note') or '-'}")
        with s_d:
            st.markdown("**Relevant Help Document Sections**")
            if not sbs_res["docs"]:
                st.caption("No help document chunks exceeded the threshold.")
            for d in sbs_res["docs"]:
                with st.expander(f"{d['doc_name']} chunk #{d['chunk_index']} | sim={d['similarity']:.3f}"):
                    st.write(d["chunk_text"])

    if submit_ticket:
        dedupe_sig = f"{subject.strip().lower()}||{description.strip().lower()}||{product_area}||{priority}"
        if not subject.strip() or not description.strip():
            st.error("Both Subject and Description are required.")
        elif st.session_state.get("last_created_sig") == dedupe_sig:
            st.warning("This exact ticket was just submitted. Edit the text before submitting again.")
        else:
            try:
                with st.spinner("Saving ticket to Neon and generating FastEmbed vector..."):
                    ticket = create_ticket(
                        subject=subject,
                        description=description,
                        product_area=product_area,
                        priority=priority,
                        assignee=assignee or None,
                        changed_by=created_by.strip() or "support_agent",
                    )
                st.session_state["last_created_sig"] = dedupe_sig
                st.session_state["last_ticket_id"] = str(ticket["ticket_id"])
                st.session_state.pop(f"{prefix}_sbs_result", None)
                st.session_state["ws_show_add"] = False
                _invalidate_read_cache()
                st.success(
                    f"Created Ticket T-{ticket['ticket_id']} "
                    f"(status: {ticket['status']}, vectors upserted: {ticket['embedding_chunks']})."
                )
                if compact:
                    st.query_params["filter"] = "All Tickets"
                    st.query_params["ticket_id"] = str(ticket["ticket_id"])
                    st.rerun()
            except (ValueError, DatabaseConfigError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Could not create ticket: {exc}")


def tab_view() -> None:
    _section_header(
        "View Ticket by ID",
        "Look up any ticket by numeric ID (e.g., 10001) or dataset external ID (e.g., TCKT_000001).",
    )
    default_id = st.session_state.get("last_ticket_id", "")
    col_in, col_btn = st.columns([3, 1])
    with col_in:
        raw_id = st.text_input(
            "Ticket ID",
            value=default_id,
            key="view_ticket_id_input",
            placeholder="e.g., 10001 or TCKT_000001",
            label_visibility="collapsed",
        )
    with col_btn:
        lookup = st.button("Search Ticket", type="primary", use_container_width=True)

    if lookup or (raw_id and st.session_state.get("view_active_id") == raw_id):
        try:
            tid = parse_ticket_lookup_id(raw_id)
            ticket = get_ticket(tid)
            if not ticket:
                st.warning(f"No ticket found with ID T-{tid}.")
            else:
                st.session_state["view_active_id"] = str(tid)
                st.session_state["last_ticket_id"] = str(tid)
                _render_ticket_card(ticket)
        except (ValueError, DatabaseConfigError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Error loading ticket: {exc}")


def tab_update() -> None:
    _section_header(
        "Update Ticket & Self-Learning",
        "Strict lifecycle: <strong>Open &rarr; In Progress &rarr; Resolved &rarr; Closed</strong>. "
        "Tickets resolved with meaningful resolution notes are immediately indexed for Search, Solve Before Submit, and RAG.",
    )
    default_id = st.session_state.get("last_ticket_id", "")
    col_in, col_btn = st.columns([3, 1])
    with col_in:
        raw_id = st.text_input(
            "Ticket ID to Update",
            value=default_id,
            key="update_ticket_id_input",
            placeholder="e.g., 10001",
            label_visibility="collapsed",
        )
    with col_btn:
        load_clicked = st.button("Load Ticket", type="primary", use_container_width=True)

    if load_clicked:
        try:
            tid = parse_ticket_lookup_id(raw_id)
            st.session_state["update_loaded_id"] = tid
            st.session_state["last_ticket_id"] = str(tid)
        except ValueError as exc:
            st.error(str(exc))
            return

    loaded_id = st.session_state.get("update_loaded_id")
    if not loaded_id:
        st.info("Enter a ticket ID above and click Load Ticket.")
        return

    ticket = get_ticket(int(loaded_id))
    if not ticket:
        st.warning(f"Ticket T-{loaded_id} not found.")
        return

    sl_badge = (
        '<span class="tr-pill tr-pill-ok">RAG Verified Solution</span>'
        if ticket.get("has_verified_solution")
        else '<span class="tr-pill tr-pill-neutral">Not Yet Verified</span>'
    )
    st.markdown(
        f"""
        <div class="tr-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div style="font-size:1.05rem; font-weight:700; color:#1C1C1B;">
                    T-{ticket['ticket_id']} &mdash; {_esc(ticket['subject'])}
                </div>
                <div style="display:flex; gap:0.4rem;">{_status_pill_html(ticket['status'])} {sl_badge}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_inline_update_form(ticket, key_prefix="tab_upd")


def tab_search() -> None:
    _section_header(
        "Semantic Ticket Search",
        "Search tickets by meaning using FastEmbed (<code>all-MiniLM-L6-v2</code>) and Neon <code>pgvector</code>.",
    )
    col_q, col_k = st.columns([3, 1])
    with col_q:
        query = st.text_input(
            "Search query",
            placeholder="e.g., Find similar login issues or MFA verification code failing",
            key="semantic_search_query",
        )
    with col_k:
        top_k = st.slider("Results", min_value=3, max_value=20, value=8)

    f1, f2, f3 = st.columns(3)
    with f1:
        status_opt = st.selectbox("Status filter", ["All", *STATUS_ORDER], index=0, key="search_status_filter")
    with f2:
        area_opt = st.selectbox("Product area filter", ["All", *PRODUCT_AREAS], index=0, key="search_area_filter")
    with f3:
        st.write("")
        st.write("")
        only_resolved = st.checkbox("Only resolved with real fix", value=False)

    if st.button("Search Similar Tickets", type="primary"):
        if not query.strip():
            st.warning("Enter a search query first.")
            return
        try:
            with st.spinner("Embedding query and searching pgvector..."):
                hits = search_tickets(
                    query,
                    limit=top_k,
                    status_filter=None if status_opt == "All" else status_opt,
                    product_area_filter=None if area_opt == "All" else area_opt,
                    only_with_real_resolution=only_resolved,
                )
            if not hits:
                st.info("No matching tickets found for your query and filters.")
                return
            st.success(f"Found {len(hits)} similar ticket(s).")
            for h in hits:
                with st.expander(f"T-{h['ticket_id']} | Similarity: {h['similarity']:.3f} | {h['status']} | {h['subject']}"):
                    st.markdown(
                        f"**Product Area:** `{h['product_area']}` | **Priority:** `{h['priority']}` | "
                        f"**Assignee:** `{h['assignee']}` | **Source:** `{h['source']}`"
                    )
                    st.write(h["description"])
                    if h.get("resolution_note"):
                        st.success(f"Resolution: {h['resolution_note']}")
        except Exception as exc:
            st.error(f"Semantic search failed: {exc}")


def tab_rag() -> None:
    cfg = load_settings()
    _section_header(
        "RAG Reply Assistant",
        "Retrieves similar Resolved tickets (excluding non-fix/short closes) and overlapping Help Document chunks. Returns <strong>not found</strong> below threshold.",
    )
    issue_text = st.text_area(
        "Customer issue / ticket message",
        placeholder="e.g., User says their authenticator 6-digit MFA code keeps showing invalid after switching phones.",
        height=120,
        key="rag_issue_input",
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        threshold = st.slider("Similarity threshold", 0.10, 0.90, float(cfg.rag_similarity_threshold), 0.01)
    with c2:
        k_tickets = st.slider("Top Resolved Tickets", 1, 10, int(cfg.rag_top_k_tickets))
    with c3:
        k_docs = st.slider("Top Help Doc Chunks", 1, 6, int(cfg.rag_top_k_docs))

    if st.button("Draft Cited Reply", type="primary"):
        try:
            with st.spinner("Searching knowledge base and resolved tickets..."):
                result = draft_rag_reply(
                    issue_text,
                    threshold=threshold,
                    top_k_tickets=k_tickets,
                    top_k_docs=k_docs,
                )
            st.caption(
                f"Top similarity: {result.max_similarity:.3f} | Threshold: {result.threshold:.2f} | Status: {result.status}"
            )
            for w in result.warnings:
                st.warning(w)
            if result.status == "not_found":
                st.warning(result.reply)
            elif result.status == "llm_error":
                st.error(result.reply)
            else:
                st.markdown(
                    f"""
                    <div class="tr-pill-row" style="margin-bottom:0.6rem;">
                        <span class="tr-pill tr-pill-ok">Provider: {_esc(result.provider_used)}</span>
                        <span class="tr-pill tr-pill-neutral">Model: {_esc(result.model_used)}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(result.reply)
                with st.expander("Copy Reply Text"):
                    st.code(result.reply, language="markdown")

            if result.cited_tickets or result.cited_docs:
                st.divider()
                st.markdown("#### Retrieved Sources Used (Above Threshold)")
                col_t, col_d = st.columns(2)
                with col_t:
                    st.markdown("**Resolved Tickets**")
                    if not result.cited_tickets:
                        st.caption("None met the similarity threshold.")
                    for t in result.cited_tickets:
                        with st.expander(f"T-{t['ticket_id']} (sim={t['similarity']:.3f})"):
                            st.write(f"**Issue:** {t['description']}")
                            st.success(f"Resolution: {t.get('resolution_note') or '-'}")
                with col_d:
                    st.markdown("**Help Document Chunks**")
                    if not result.cited_docs:
                        st.caption("None met the similarity threshold.")
                    for d in result.cited_docs:
                        with st.expander(f"{d['doc_name']} chunk #{d['chunk_index']} (sim={d['similarity']:.3f})"):
                            st.write(d["chunk_text"])
        except Exception as exc:
            st.error(f"RAG reply failed: {exc}")


def tab_radar() -> None:
    cfg = load_settings()
    _section_header(
        "Incident Radar",
        "Groups semantically similar tickets arriving inside a configurable time window using real cosine similarity over 384-dim pgvector embeddings.",
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        window_mins = st.slider("Time window (minutes)", 15, 1440, int(cfg.radar_window_minutes), 15)
    with c2:
        min_tickets = st.slider("Minimum ticket count", 2, 10, int(cfg.radar_min_tickets))
    with c3:
        sim_threshold = st.slider("Similarity threshold", 0.40, 0.95, float(cfg.radar_similarity_threshold), 0.01)

    b1, b2, b3 = st.columns([1.2, 1.3, 1.3])
    with b1:
        scan_clicked = st.button("Scan for Incidents", type="primary", use_container_width=True)
    with b2:
        demo_clicked = st.button("Seed 5 Synthetic Login Tickets", use_container_width=True)
    with b3:
        cleanup_clicked = st.button("Remove Synthetic Demo Tickets", use_container_width=True)

    try:
        demo_ids = get_existing_demo_ticket_ids(DEMO_BATCH_TAG)
        if demo_ids:
            st.caption(
                f"Active synthetic demo batch (`{DEMO_BATCH_TAG}`): {len(demo_ids)} ticket(s) — "
                f"{', '.join(f'T-{i}' for i in demo_ids)}. Re-clicking seed will NOT insert duplicates."
            )
    except Exception:
        pass

    if demo_clicked:
        try:
            with st.spinner("Creating 5 synthetic login demo tickets in Neon (idempotent)..."):
                res = seed_login_demo_tickets()
            _invalidate_read_cache()
            st.success(res["message"]) if res["created"] else st.info(res["message"])
            st.rerun()
        except Exception as exc:
            st.error(f"Could not seed demo tickets: {exc}")

    if cleanup_clicked:
        try:
            with st.spinner("Removing synthetic demo batch only (real tickets untouched)..."):
                res = cleanup_login_demo_tickets()
            _invalidate_read_cache()
            st.success(res["message"])
            st.session_state.pop("radar_scan_result", None)
            st.rerun()
        except Exception as exc:
            st.error(f"Cleanup failed: {exc}")

    if scan_clicked:
        try:
            with st.spinner("Scanning recent ticket vectors and clustering by cosine similarity..."):
                scan = detect_and_save_incidents(
                    window_minutes=window_mins,
                    min_tickets=min_tickets,
                    similarity_threshold=sim_threshold,
                )
            st.session_state["radar_scan_result"] = scan
        except Exception as exc:
            st.error(f"Radar scan failed: {exc}")

    scan_res = st.session_state.get("radar_scan_result")
    if not scan_res:
        st.info("Click Scan for Incidents to cluster recent tickets, or seed 5 synthetic login tickets first.")
        return

    st.caption(
        f"Scanned {scan_res['scanned_tickets']} ticket(s) from last {scan_res['window_minutes']} min "
        f"| Min count: {scan_res['min_tickets']} | Similarity threshold: {scan_res['similarity_threshold']:.2f}"
    )
    incidents = scan_res["incidents"]
    if not incidents:
        st.success("No active incident spikes detected for the current thresholds.")
        return

    st.error(f"Incident Alert: Detected {len(incidents)} active cluster(s) of similar tickets.")
    for idx, inc in enumerate(incidents, start=1):
        demo_pill = (
            '<span class="tr-pill tr-pill-warn">Contains Synthetic Demo Tickets</span>'
            if inc["contains_demo"]
            else '<span class="tr-pill tr-pill-danger">Active Spike</span>'
        )
        st.markdown(
            f"""
            <div class="tr-alert-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <div style="font-size:1.05rem; font-weight:700; color:#1C1C1B;">Cluster #{idx}: {_esc(inc['title'])}</div>
                    {demo_pill}
                </div>
                <div style="font-size:0.84rem; color:#434343; margin-top:0.35rem;">
                    Affected Tickets: <strong>{inc['ticket_count']}</strong> &middot;
                    Top Product Area: <strong>{_esc(inc['product_area'])}</strong> &middot;
                    Avg Similarity: <strong>{inc['avg_similarity']:.3f}</strong> &middot;
                    Window: <strong>{_esc(_format_ts(inc['first_ticket_at']))}</strong> to
                    <strong>{_esc(_format_ts(inc['last_ticket_at']))}</strong>
                </div>
                <div style="font-size:0.88rem; color:#1C1C1B; margin-top:0.45rem;">
                    Representative description: {_esc(inc['summary'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(f"Inspect {inc['ticket_count']} ticket(s) in Cluster #{idx}"):
            df_inc = pd.DataFrame(
                [
                    {
                        "ID": f"T-{m['ticket_id']}",
                        "Subject": m["subject"],
                        "Status": m["status"],
                        "Priority": m["priority"],
                        "Product Area": m["product_area"],
                        "Source": m["source"],
                        "Centroid Sim": m["similarity_score"],
                        "Created At": _format_ts(m["created_at"]),
                    }
                    for m in inc["tickets"]
                ]
            )
            st.dataframe(df_inc, use_container_width=True, hide_index=True)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    selected_view = render_sidebar()

    if selected_view == "Ticket Workspace":
        view_ticket_workspace()
    elif selected_view == "Overview Dashboard":
        tab_overview()
    elif selected_view == "Create Ticket":
        tab_create(compact=False)
    elif selected_view == "View Ticket":
        tab_view()
    elif selected_view == "Update Ticket":
        tab_update()
    elif selected_view == "Semantic Search":
        tab_search()
    elif selected_view == "RAG Reply":
        tab_rag()
    elif selected_view == "Incident Radar":
        tab_radar()


if __name__ == "__main__":
    main()
