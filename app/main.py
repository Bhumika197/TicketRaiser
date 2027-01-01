"""Streamlit UI for TicketRaiser — AI-Powered IT Support Ticket Management System.

Views inside the main Ticket Workspace (zero-reload instant pill switching):
- All Tickets:  Exact Tabela floor-plan canvas (real Neon ticket tables + chairs)
                + scrollable searchable/filterable ticket directory below.
- Open:         Raise New Ticket (with Solve Before Submit), Open queue,
                live stats & charts, and older solved tickets archive.
- In Progress:  Tabela-themed progress timeline bars showing each active ticket's
                exact lifecycle stage (Open -> In Progress -> Resolved -> Closed).

Additional views in the collapsible charcoal control rail:
Overview Dashboard, Create Ticket, View Ticket, Update Ticket, Semantic Search,
RAG Reply, and Incident Radar.

Zero emojis. Uses pooled Neon connections + short-TTL Streamlit caching for speed.
"""

from __future__ import annotations

import html
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import altair as alt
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
from app.kb import list_kb_documents, upsert_kb_document  # noqa: E402
from app.ml_model import (  # noqa: E402
    get_ml_model_metrics,
    is_ml_model_available,
    predict_issue_type,
    search_tickets_tfidf,
)
from app.rag import _is_placeholder, draft_rag_reply  # noqa: E402
from app.search import find_solve_before_submit_suggestions, retrieve_rag_context, search_tickets  # noqa: E402
from app.tickets import (  # noqa: E402
    NEXT_ALLOWED_STATUS,
    PRIORITIES,
    PRODUCT_AREAS,
    STATUS_ORDER,
    InvalidStatusTransitionError,
    TicketNotFoundError,
    count_table_tickets,
    create_ticket,
    get_ticket,
    get_ticket_stats,
    is_meaningful_resolution,
    list_solved_tickets_archive,
    list_workspace_canvas_tickets,
    parse_ticket_lookup_id,
    record_ai_reply_history,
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
    "Knowledge Base",
    "Incident Radar",
    "Model Comparison",
)

# Exact spatial composition matching the reference screenshot (All Tickets canvas)
TABLE_SLOTS = [
    ("tw-slot-k1", "54%", "72%", "horiz", 4, False),   # bottom-right (K-1)
    ("tw-slot-k2", "14%", "13%", "horiz", 4, False),   # top-left (K-2)
    ("tw-slot-k3", "68%", "47.5%", "vert", 4, False),  # bottom-center vertical (K-3)
    ("tw-slot-k4", "45%", "6%", "compact", 2, False),  # mid-left compact (K-4)
    ("tw-slot-k6", "64%", "21.5%", "compact", 2, True),  # lower-left framed (K-6)
    ("tw-slot-k5", "16%", "74%", "horiz", 4, False),   # top-right companion
]

LOADING_TIPS = [
    ("IT Desk Wisdom", "Have you tried turning it off and on again? Yes — we still log the audit trail properly."),
    ("Self-Learning Tip", "Every ticket resolved with a real fix teaches RAG and Solve Before Submit immediately — zero retraining."),
    ("MFA Fact", "9 out of 10 'wrong 6-digit code' tickets are actually phone clock drift. Enable automatic network time!"),
    ("Anti-Hallucination", "When TicketRaiser finds no evidence above 0.45 similarity, it proudly says 'not found' instead of guessing."),
    ("Vector Trivia", "No PyTorch was harmed to build these embeddings — FastEmbed ONNX compresses tickets into 384 clean numbers."),
    ("Incident Radar", "When 3+ similar tickets land in the same hour, Radar clusters them by meaning before your inbox melts."),
]

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    /* Force clean LIGHT theme everywhere — overrides OS/browser dark mode */
    html, body, .stApp,
    div[data-testid="stAppViewContainer"],
    div[data-testid="stMain"] {
        color-scheme: light !important;
        background-color: #FFFFFF !important;
        color: #1A1E24 !important;
        font-family: "Plus Jakarta Sans", "DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2.1rem !important;
    }
    .block-container {
        padding-top: 0.65rem !important;
        padding-bottom: 3rem !important;
        padding-left: 1.4rem !important;
        padding-right: 1.4rem !important;
        max-width: 1320px !important;
    }

    [data-testid="stAppViewBlockContainer"] {
        transition: opacity 0.15s ease;
    }

    /* FORCE LIGHT INPUTS, TEXTAREAS, SELECTBOXES, LABELS, POPOVERS & EXPANDERS */
    div[data-testid="stWidgetLabel"] p,
    div[data-testid="stWidgetLabel"] label,
    label,
    label p,
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stCaptionContainer"] p {
        color: #2B2D30 !important;
    }
    input,
    textarea,
    div[data-baseweb="input"] input,
    div[data-baseweb="textarea"] textarea,
    div[data-baseweb="base-input"],
    div[data-baseweb="base-input"] > input,
    div[data-baseweb="base-input"] > textarea {
        background-color: #FFFFFF !important;
        color: #1A1F25 !important;
        -webkit-text-fill-color: #1A1F25 !important;
        caret-color: #1A1F25 !important;
    }
    input::placeholder,
    textarea::placeholder {
        color: #8C8B86 !important;
        -webkit-text-fill-color: #8C8B86 !important;
    }
    div[data-baseweb="input"],
    div[data-baseweb="textarea"] {
        background-color: #FFFFFF !important;
        border: 1px solid #D5D4CE !important;
        border-radius: 9px !important;
    }
    div[data-baseweb="input"]:focus-within,
    div[data-baseweb="textarea"]:focus-within {
        border-color: #7FA312 !important;
        box-shadow: 0 0 0 2px rgba(198, 241, 53, 0.35) !important;
    }
    div[data-baseweb="select"] > div,
    div[data-baseweb="select"] input {
        background-color: #FFFFFF !important;
        color: #1A1F25 !important;
        border-color: #D5D4CE !important;
        border-radius: 9px !important;
    }
    div[data-baseweb="select"] svg {
        fill: #434343 !important;
    }
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] > div,
    ul[role="listbox"],
    ul[role="listbox"] li {
        background-color: #FFFFFF !important;
        color: #1A1F25 !important;
        border-color: #E2E1DC !important;
    }
    ul[role="listbox"] li:hover,
    ul[role="listbox"] li[aria-selected="true"] {
        background-color: #F2F8DC !important;
        color: #1A1F25 !important;
    }
    div[data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E1DC !important;
        border-radius: 12px !important;
        overflow: hidden;
    }
    div[data-testid="stExpander"] summary,
    div[data-testid="stExpander"] details > summary {
        background-color: #FAF9F7 !important;
        color: #1A1F25 !important;
    }
    div[data-testid="stExpander"] summary p,
    div[data-testid="stExpander"] summary span,
    div[data-testid="stExpander"] summary svg {
        color: #1A1F25 !important;
        fill: #1A1F25 !important;
    }
    div[data-testid="stForm"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E1DC !important;
        border-radius: 14px !important;
        padding: 1.2rem 1.35rem !important;
    }
    div[data-testid="stCheckbox"] label p,
    div[data-testid="stSlider"] p,
    div[data-testid="stSlider"] label {
        color: #2B2D30 !important;
    }

    /* Clean light warm-stone collapsible sidebar (no black rail) */
    section[data-testid="stSidebar"] {
        background-color: #F4F3EF !important;
        border-right: 1px solid #E2E1DC !important;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] {
        color: #3A3936 !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        padding: 0.35rem 0.6rem;
        border-radius: 8px;
        margin-bottom: 0.15rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: #E8E7E1 !important;
    }
    section[data-testid="stSidebar"] code {
        background-color: #FFFFFF !important;
        color: #3C5200 !important;
        border: 1px solid #D5D4CE;
        border-radius: 6px;
        padding: 0.1rem 0.35rem;
    }
    section[data-testid="stSidebar"] button {
        background-color: #FFFFFF !important;
        color: #1A1F25 !important;
        border: 1px solid #D5D4CE !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] button:hover {
        background-color: #C6F135 !important;
        color: #141413 !important;
        border-color: #A4CC1C !important;
    }

    /* ================================================================
       ANIMATED LOADING CARD (warm stone + matte charcoal + lime pulse)
       ================================================================ */
    @keyframes tr-spin {
        to { transform: rotate(360deg); }
    }
    @keyframes tr-bar-slide {
        0% { transform: translateX(-100%); }
        100% { transform: translateX(260%); }
    }
    @keyframes tr-fade-up {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .tr-loader-stage {
        background: #F0EFEC;
        border: 1px solid #E4E3DE;
        border-radius: 26px;
        min-height: 460px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 3rem 2rem;
        text-align: center;
        animation: tr-fade-up 0.25s ease;
    }
    .tr-loader-ring {
        width: 54px;
        height: 54px;
        border-radius: 50%;
        border: 4px solid #DAD9D6;
        border-top-color: #1B1B1A;
        border-right-color: #C6F135;
        animation: tr-spin 0.85s linear infinite;
        margin-bottom: 1.25rem;
    }
    .tr-loader-title {
        font-size: 1.35rem;
        font-weight: 600;
        color: #1A1F25;
        letter-spacing: -0.02em;
        margin-bottom: 0.45rem;
    }
    .tr-loader-bar-wrap {
        width: min(320px, 80%);
        height: 6px;
        background: #E2E1DC;
        border-radius: 999px;
        overflow: hidden;
        margin: 0.75rem 0 1.25rem 0;
    }
    .tr-loader-bar {
        width: 38%;
        height: 100%;
        background: linear-gradient(90deg, #1B1B1A 0%, #C6F135 100%);
        border-radius: 999px;
        animation: tr-bar-slide 1.25s ease-in-out infinite;
    }
    .tr-loader-tip-card {
        background: #FFFFFF;
        border: 1px solid #DAD9D6;
        border-left: 4px solid #C6F135;
        border-radius: 12px;
        padding: 0.85rem 1.2rem;
        max-width: 480px;
        text-align: left;
    }
    .tr-loader-tip-label {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #6E6D69;
        margin-bottom: 0.25rem;
    }
    .tr-loader-tip-text {
        font-size: 0.87rem;
        color: #1F2429;
        line-height: 1.45;
    }

    /* ================================================================
       ZERO-RELOAD TOP PILL TRAY (styled like screenshot: centered tray)
       ================================================================ */
    div[data-testid="stHorizontalBlock"].tw-pill-bar,
    .tw-pill-outer div[data-testid="stHorizontalBlock"] {
        background: #E5E4DF;
        padding: 4px;
        border-radius: 8px;
        gap: 4px !important;
        max-width: 360px;
        margin: 0 auto 0.65rem auto;
    }
    .tw-pill-outer button {
        border: none !important;
        border-radius: 6px !important;
        padding: 0.36rem 0.7rem !important;
        font-size: 12px !important;
        font-weight: 600 !important;
        min-height: 32px !important;
        box-shadow: none !important;
    }
    .tw-pill-outer button[kind="secondary"] {
        background: transparent !important;
        color: #64635F !important;
    }
    .tw-pill-outer button[kind="secondary"]:hover {
        background: #DAD9D3 !important;
        color: #1B1B1A !important;
    }
    .tw-pill-outer button[kind="primary"] {
        background: #1B1B1A !important;
        color: #FFFFFF !important;
    }

    /* ================================================================
       ALL TICKETS FLOOR-PLAN CANVAS (exact screenshot reproduction)
       ================================================================ */
    .tw-stage {
        position: relative;
        width: 100%;
        min-height: 585px;
        background-color: #F0EFEC;
        border-radius: 26px;
        overflow: hidden;
        margin: 0 auto 1rem auto;
        border: 1px solid #E4E3DE;
    }
    .tw-scribble-left {
        position: absolute;
        left: -18px;
        top: 100px;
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
    .tw-centerpiece {
        position: absolute;
        top: 25%;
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
    .tw-table-link.selected .tw-handle { display: block; }
    .tw-handle.tl { top: -3.5px; left: -3.5px; }
    .tw-handle.tr { top: -3.5px; right: -3.5px; }
    .tw-handle.bl { bottom: -3.5px; left: -3.5px; }
    .tw-handle.br { bottom: -3.5px; right: -3.5px; }

    /* Topic strictly HIDDEN until hover — crisp light editorial tooltip */
    .tw-hover-topic {
        position: absolute;
        bottom: calc(100% + 6px);
        left: 50%;
        transform: translateX(-50%) translateY(4px);
        background: #FFFFFF;
        color: #1A1F25;
        border: 1px solid #CFCEC8;
        padding: 6px 11px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 600;
        line-height: 1.3;
        white-space: nowrap;
        max-width: 245px;
        overflow: hidden;
        text-overflow: ellipsis;
        opacity: 0;
        visibility: hidden;
        pointer-events: none;
        transition: opacity 0.14s ease, transform 0.14s ease;
        box-shadow: 0 6px 18px rgba(28, 28, 27, 0.10);
        z-index: 40;
    }
    .tw-table-link:hover .tw-hover-topic {
        opacity: 1;
        visibility: visible;
        transform: translateX(-50%) translateY(0);
    }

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
    .tw-table-link.selected .tw-selected-tag { opacity: 1; }
    .tw-table-link.selected:hover .tw-selected-tag { opacity: 0; }

    /* Fixed-size table assembly so top/bottom/left/right chairs align perfectly */
    .tw-table-assembly {
        position: relative;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .tw-table-assembly.horiz { width: 118px; height: 68px; }
    .tw-table-assembly.vert { width: 72px; height: 118px; }
    .tw-table-assembly.compact { width: 90px; height: 64px; }

    .tw-table-top {
        position: relative;
        width: 100%;
        height: 100%;
        background: linear-gradient(180deg, #FFFFFF 0%, #FAF9F7 100%);
        border: 1px solid #E5E4DF;
        border-radius: 3px;
        box-shadow: 0 10px 24px rgba(32, 30, 26, 0.06), 0 2px 4px rgba(32, 30, 26, 0.03);
        display: flex;
        align-items: center;
        justify-content: center;
        z-index: 2;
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

    /* Chairs reflecting REAL Neon response state (restrained editorial palette) */
    .tw-chair {
        position: absolute;
        z-index: 1;
        border: 1px solid #DCDCD6;
        background: rgba(255, 255, 255, 0.65);
        box-shadow: 0 3px 8px rgba(30, 28, 24, 0.04);
    }
    .tw-chair.active-created { background: #E7E6E0; border-color: #CFCFC8; }
    .tw-chair.active-human { background: #DDE7C5; border-color: #93AA56; }
    .tw-chair.active-ai { background: #DCE5F2; border-color: #6B84A8; }
    .tw-chair.active-resolved { background: #A9BE6B; border-color: #6B7F32; }
    .tw-chair.empty { background: rgba(255, 255, 255, 0.45); border: 1px solid #E2E1DC; }

    .tw-chair.top { width: 28px; height: 16px; border-radius: 8px 8px 4px 4px; top: -12px; }
    .tw-chair.bottom { width: 28px; height: 16px; border-radius: 4px 4px 8px 8px; bottom: -12px; }
    .tw-chair.left { width: 16px; height: 28px; border-radius: 8px 4px 4px 8px; left: -12px; }
    .tw-chair.right { width: 16px; height: 28px; border-radius: 4px 8px 8px 4px; right: -12px; }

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
    .tw-legend-item { display: inline-flex; align-items: center; gap: 5px; }
    .tw-legend-dot { display: inline-block; width: 9px; height: 9px; border-radius: 3px; border: 1px solid #CFCEC8; }

    /* ================================================================
       IN PROGRESS — CRISP PIXELATED SEGMENT PROGRESS BARS
       ================================================================ */
    .tp-hero {
        background: #F0EFEC;
        border: 1px solid #E4E3DE;
        border-radius: 22px;
        padding: 1.6rem 1.85rem;
        margin-bottom: 1rem;
    }
    .tp-card {
        background: #FFFFFF;
        border: 1px solid #E2E1DC;
        border-radius: 14px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 0.75rem;
    }
    .tp-header-row {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        flex-wrap: wrap;
        gap: 0.6rem;
        margin-bottom: 0.7rem;
    }
    .tp-title { font-size: 1.01rem; font-weight: 700; color: #1A1F25; margin: 0; }
    .tp-meta { font-size: 0.8rem; color: #6E6D69; margin-top: 0.2rem; }
    .tp-pixel-track {
        display: grid;
        grid-template-columns: repeat(24, 1fr);
        gap: 4px;
        padding: 6px;
        background: #F5F4F0;
        border: 1px solid #E2E1DC;
        border-radius: 8px;
        margin: 0.55rem 0 0.7rem 0;
    }
    .tp-pixel {
        height: 14px;
        border-radius: 2px;
        background: #E8E7E1;
        border: 1px solid #DDDCD5;
        image-rendering: pixelated;
    }
    .tp-pixel.on { background: #C6F135; border-color: #9CC21B; }
    .tp-pixel.on-soft { background: #DFF687; border-color: #B4D734; }
    .tp-pixel.head { background: #8EB712; border-color: #70930A; }
    .tp-steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.4rem; }
    .tp-step { display: flex; align-items: center; gap: 0.4rem; font-size: 0.75rem; font-weight: 600; color: #9A9993; }
    .tp-step.done { color: #3A3936; }
    .tp-step.current { color: #2D3D00; font-weight: 700; }
    .tp-dot { width: 9px; height: 9px; border-radius: 2px; background: #DDDCD5; border: 1px solid #C9C8C1; flex-shrink: 0; }
    .tp-step.done .tp-dot { background: #9CC21B; border-color: #7A9912; }
    .tp-step.current .tp-dot { background: #C6F135; border-color: #5C740C; }

    /* Shared editorial cards & pills (clean light theme) */
    .tr-card { background: #FFFFFF; border: 1px solid #E2E1DC; border-radius: 14px; padding: 1.1rem 1.3rem; margin-bottom: 0.85rem; }
    .tr-warm-panel { background: #F0EFEC; border: 1px solid #E4E3DE; border-radius: 22px; padding: 1.55rem 1.8rem; margin-bottom: 1rem; }
    .tr-side-card { background: #FFFFFF; border: 1px solid #E2E1DC; border-radius: 12px; padding: 0.85rem 0.95rem; margin-bottom: 0.8rem; }
    .tr-alert-card { background: #FFFFFF; border: 1px solid #D5D4CE; border-left: 5px solid #C6F135; border-radius: 14px; padding: 1.1rem 1.3rem; margin-bottom: 0.85rem; }
    .tr-card-title { font-size: 0.71rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #6E6D69; margin: 0 0 0.4rem 0; }
    .tr-side-card .tr-card-title { color: #6E6D69; }
    .tr-card-value { font-size: 1.6rem; font-weight: 600; color: #1C1C1B; margin: 0; line-height: 1.15; }
    .tr-card-meta { font-size: 0.82rem; color: #6E6D69; margin: 0.3rem 0 0 0; }
    .tr-pill { display: inline-block; padding: 0.2rem 0.65rem; border-radius: 999px; font-size: 0.71rem; font-weight: 700; letter-spacing: 0.02em; text-transform: uppercase; white-space: nowrap; }
    .tr-pill-open { background: #F1FBD0; color: #2E3D00; border: 1px solid #B7DF28; }
    .tr-pill-progress { background: #FEF3C7; color: #78350F; border: 1px solid #EAB308; }
    .tr-pill-resolved { background: #DCFCE7; color: #14532D; border: 1px solid #22C55E; }
    .tr-pill-closed { background: #E7E5E0; color: #434343; border: 1px solid #C6C4BE; }
    .tr-pill-ok { background: #C6F135; color: #141413 !important; border: 1px solid #A4CC1C; }
    .tr-pill-warn { background: #FEF3C7; color: #78350F !important; border: 1px solid #F59E0B; }
    .tr-pill-danger { background: #FEE2E2; color: #991B1B !important; border: 1px solid #FCA5A5; }
    .tr-pill-neutral { background: #F4F3EF; color: #434343 !important; border: 1px solid #DAD9D6; }
    .tr-side-card .tr-pill-neutral { background: #F4F3EF; color: #434343 !important; border: 1px solid #DAD9D6; }

    div[data-testid="stMetric"] { background: #FFFFFF !important; border: 1px solid #E2E1DC !important; border-radius: 12px; padding: 0.85rem 1.05rem; }
    div[data-testid="stMetricLabel"] p { color: #6E6D69 !important; font-size: 0.72rem !important; font-weight: 700 !important; text-transform: uppercase; letter-spacing: 0.06em; }
    div[data-testid="stMetricValue"] { color: #1C1C1B !important; font-weight: 600 !important; }

    button[kind="primary"] { border-radius: 8px !important; font-weight: 700 !important; background-color: #C6F135 !important; color: #141413 !important; border: 1px solid #A2C91B !important; }
    button[kind="primary"]:hover { background-color: #B4DF22 !important; color: #141413 !important; border-color: #8BAF14 !important; }
    button[kind="secondary"] { border-radius: 8px !important; font-weight: 600 !important; border: 1px solid #D1D0CA !important; color: #1C1C1B !important; background-color: #FFFFFF !important; }
    button[kind="secondary"]:hover { border-color: #8BAF14 !important; background-color: #F4F9E1 !important; }

    .tr-chart-card { background: #FFFFFF; border: 1px solid #E2E1DC; border-radius: 14px; padding: 0.9rem 1rem 0.45rem 1rem; margin-bottom: 0.85rem; }
    .tr-table-wrap { width: 100%; overflow-x: auto; overflow-y: auto; max-height: 440px; background: #FFFFFF; border: 1px solid #DFDED8; border-radius: 12px; }
    .tr-table { width: 100%; border-collapse: collapse; font-size: 0.84rem; color: #1A1F25; background: #FFFFFF; }
    .tr-table thead th { position: sticky; top: 0; z-index: 2; background: #F1F0EC; color: #434343; font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; text-align: left; padding: 0.72rem 0.85rem; border-bottom: 1px solid #DFDED8; white-space: nowrap; }
    .tr-table tbody tr { background: #FFFFFF; border-bottom: 1px solid #ECEBE7; transition: background 0.12s ease; }
    .tr-table tbody tr:nth-child(even) { background: #FAF9F7; }
    .tr-table tbody tr:hover { background: #F3F8DD; }
    .tr-table tbody td { padding: 0.65rem 0.85rem; color: #1F2429; vertical-align: middle; }
    .tr-table a.tr-tid-link { display: inline-block; font-weight: 700; color: #1A1F25 !important; text-decoration: none !important; background: #F1F0EC; border: 1px solid #DCDCD5; padding: 0.18rem 0.55rem; border-radius: 6px; white-space: nowrap; }
    .tr-table a.tr-tid-link:hover { background: #C6F135; border-color: #9CC21B; color: #141413 !important; }
    .tr-sidebar-row { display: flex; justify-content: space-between; align-items: center; padding: 0.38rem 0; border-bottom: 1px solid #EFECE6; font-size: 0.8rem; color: #3A3936; }
    .tr-sidebar-row strong { color: #1A1F25 !important; }
    .tr-sidebar-row:last-child { border-bottom: none; }
    .tr-brand { font-size: 1.4rem; font-weight: 700; color: #1A1F25 !important; letter-spacing: -0.025em; margin-bottom: 0.05rem; }
    .tr-brand-dot { color: #8AB30E !important; }
    .tr-brand-sub { font-size: 0.72rem; color: #6E6D69 !important; margin-bottom: 1rem; text-transform: uppercase; letter-spacing: 0.08em; }
    .tr-section-title { font-size: 1.32rem; font-weight: 600; color: #1C1C1B; letter-spacing: -0.02em; margin: 0.25rem 0 0.15rem 0; }
    .tr-section-sub { font-size: 0.86rem; color: #5C5B57; margin: 0 0 0.9rem 0; }
    div[data-testid="stDataFrame"] { border: 1px solid #E2E1DC; border-radius: 10px; overflow: hidden; }
    hr { border-color: #E5E4DF !important; }
</style>
"""


# ---------------------------------------------------------------------------
# Fast read caching (cleared automatically on every write!)
# ---------------------------------------------------------------------------
def _invalidate_read_cache() -> None:
    st.cache_data.clear()


@st.cache_data(ttl=60, show_spinner=False)
def _cached_ticket_stats() -> dict[str, Any]:
    return get_ticket_stats()


@st.cache_data(ttl=60, show_spinner=False)
def _cached_canvas_tickets(status_filter: str | None, limit: int) -> list[dict[str, Any]]:
    return list_workspace_canvas_tickets(status_filter=status_filter, limit=limit)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_table_count(
    query: str,
    status_filter: str | None,
    priority_filter: str | None,
    product_area_filter: str | None,
    source_filter: str | None,
) -> int:
    return count_table_tickets(
        query=query,
        status_filter=status_filter,
        priority_filter=priority_filter,
        product_area_filter=product_area_filter,
        source_filter=source_filter,
    )


@st.cache_data(ttl=60, show_spinner=False)
def _cached_table_tickets(
    query: str,
    status_filter: str | None,
    priority_filter: str | None,
    product_area_filter: str | None,
    source_filter: str | None,
    limit: int,
    offset: int = 0,
) -> list[dict[str, Any]]:
    return search_table_tickets(
        query=query,
        status_filter=status_filter,
        priority_filter=priority_filter,
        product_area_filter=product_area_filter,
        source_filter=source_filter,
        limit=limit,
        offset=offset,
    )


@st.cache_data(ttl=90, show_spinner=False)
def _cached_kb_documents() -> list[dict[str, Any]]:
    return list_kb_documents()


@st.cache_data(ttl=90, show_spinner=False)
def _cached_solved_archive(limit: int = 20) -> list[dict[str, Any]]:
    return list_solved_tickets_archive(limit=limit, only_meaningful=True)


@st.cache_data(ttl=120, show_spinner=False)
def _cached_db_size_report() -> dict[str, Any]:
    return get_db_size_report()


# ---------------------------------------------------------------------------
# UI Helpers
# ---------------------------------------------------------------------------
def _esc(val: object) -> str:
    return html.escape(str(val if val is not None else ""))


def _render_light_table_html(headers: list[str], body_rows_html: list[str], max_height: int = 440) -> None:
    """Render a crisp light warm-stone HTML table (immune to Streamlit dark-mode canvas!)."""
    ths = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    table_html = (
        f'<div class="tr-table-wrap" style="max-height:{max_height}px;">'
        f'<table class="tr-table"><thead><tr>{ths}</tr></thead>'
        f'<tbody>{"".join(body_rows_html)}</tbody></table></div>'
    )
    st.markdown(table_html, unsafe_allow_html=True)


def _format_ts(ts) -> str:
    if ts is None:
        return "-"
    return ts.strftime("%Y-%m-%d %H:%M:%S UTC")


def _format_age(ts) -> str:
    if ts is None:
        return "-"
    now = datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    delta = now - ts
    days = delta.days
    if days > 365:
        return f"{days // 365}y {days % 365}d ago"
    if days > 0:
        return f"{days}d ago"
    hours = delta.seconds // 3600
    if hours > 0:
        return f"{hours}h ago"
    mins = max(delta.seconds // 60, 1)
    return f"{mins}m ago"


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


def _loader_html(headline: str = "Loading live tickets from Neon...") -> str:
    label, tip = random.choice(LOADING_TIPS)
    return (
        f'<div class="tr-loader-stage">'
        f'<div class="tr-loader-ring"></div>'
        f'<div class="tr-loader-title">{_esc(headline)}</div>'
        f'<div class="tr-loader-bar-wrap"><div class="tr-loader-bar"></div></div>'
        f'<div class="tr-loader-tip-card">'
        f'<div class="tr-loader-tip-label">{_esc(label)}</div>'
        f'<div class="tr-loader-tip-text">{_esc(tip)}</div>'
        f'</div>'
        f'</div>'
    )


def _compute_chair_states(ticket: dict[str, Any], chair_count: int) -> list[tuple[str, str]]:
    """Map real Neon history (human vs AI vs resolved vs waiting) onto chair states."""
    meta = ticket.get("metadata") or {}
    if not isinstance(meta, dict):
        meta = {}
    has_assignee = bool((ticket.get("assignee") or "").strip() and ticket.get("assignee") != "Unassigned")
    has_ai_reply = int(ticket.get("ai_reply_count") or 0) > 0
    has_human_reply = bool(
        int(ticket.get("human_reply_count") or 0) > 0
        or has_assignee
        or bool(str(meta.get("agent_first_reply") or "").strip())
        or ticket.get("status") in ("In Progress", "Resolved", "Closed")
    )
    has_resolution = is_meaningful_resolution(ticket.get("resolution_note"))

    seat_created = ("active-created", "Customer ticket created")
    seat_human = (
        ("active-human", f"Human update / assignee: {ticket.get('assignee')}")
        if has_human_reply
        else ("empty", "Awaiting human response")
    )
    seat_ai = (
        ("active-ai", "AI draft reply recorded")
        if has_ai_reply
        else ("empty", "No AI response saved")
    )
    seat_resolved = (
        ("active-resolved", "Meaningful resolution recorded")
        if has_resolution
        else ("empty", "No verified resolution yet")
    )
    if chair_count == 2:
        if has_resolution:
            return [seat_created, seat_resolved]
        if has_ai_reply:
            return [seat_created, seat_ai]
        return [seat_created, seat_human]
    return [seat_created, seat_human, seat_ai, seat_resolved]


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
    else:
        positions = [
            ("left", "top: 50%; transform: translateY(-50%);"),
            ("right", "top: 50%; transform: translateY(-50%);"),
        ]
    return "".join(
        f'<div class="tw-chair {side} {state_cls}" style="{pos_css}"></div>'
        for (side, pos_css), (state_cls, _label) in zip(positions, states)
    )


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
        f'<div class="tr-card">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; gap:0.6rem; flex-wrap:wrap;">'
        f'<div style="font-size:1.12rem; font-weight:700; color:#1C1C1B;">{_esc(ticket["subject"])}</div>'
        f'<div style="display:flex; gap:0.4rem; flex-wrap:wrap;">{_status_pill_html(ticket["status"])}{source_pill}{sl_pill}</div>'
        f'</div>'
        f'<div class="tr-card-meta" style="margin-bottom:0.75rem;">'
        f'Product Area: <strong>{_esc(ticket["product_area"])}</strong> &middot; '
        f'Issue Type: <strong>{_esc(ticket.get("issue_type") or "-")}</strong>{ext_html}'
        f'</div>'
        f'<div class="tr-card-title">Description</div>'
        f'<div style="color:#1F2937; font-size:0.94rem; line-height:1.55;">{_esc(ticket["description"])}</div>'
        f'</div>',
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
            f'<div class="tr-card" style="border-left:4px solid {border_col};">'
            f'<div class="tr-card-title" style="color:{border_col};">{_esc(label)}</div>'
            f'<div style="color:#1F2937; font-size:0.94rem; line-height:1.55;">{_esc(ticket["resolution_note"])}</div>'
            f'</div>',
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
            f'<div class="tr-card"><div class="tr-card-title">Latest Update</div>'
            f'<div style="font-size:0.9rem; color:#1C1C1B;"><strong>{_esc(_format_ts(latest["changed_at"]))}</strong> '
            f'by <code>{_esc(latest["changed_by"])}</code> &mdash; {_esc(change_detail)}</div></div>',
            unsafe_allow_html=True,
        )

    if ticket.get("metadata"):
        with st.expander("Additional Metadata"):
            st.json(ticket["metadata"])

    with st.expander("Full Audit History", expanded=bool(ticket.get("history"))):
        history = ticket.get("history") or []
        if not history:
            st.caption("No history rows recorded yet. Updates made here will appear with timestamps.")
        else:
            hist_rows = [
                (
                    f"<tr>"
                    f"<td style='white-space:nowrap;'>{_esc(_format_ts(h['changed_at']))}</td>"
                    f"<td><strong>{_esc(h['field_changed'])}</strong></td>"
                    f"<td>{_esc(h['old_value'] or '-')}</td>"
                    f"<td>{_esc(h['new_value'] or '-')}</td>"
                    f"<td>{_esc(h['note'] or '-')}</td>"
                    f"<td>{_esc(h['changed_by'])}</td>"
                    f"</tr>"
                )
                for h in history
            ]
            _render_light_table_html(
                ["Timestamp", "Field", "Old Value", "New Value", "Note", "Changed By"],
                hist_rows,
                max_height=300,
            )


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
    ml_badge = (
        '<span class="tr-pill tr-pill-ok">Ready</span>'
        if is_ml_model_available()
        else '<span class="tr-pill tr-pill-warn">Missing</span>'
    )

    st.sidebar.markdown(
        '<div class="tr-brand">TicketRaiser<span class="tr-brand-dot">.</span></div>'
        '<div class="tr-brand-sub">Control Rail</div>',
        unsafe_allow_html=True,
    )
    selected_nav = st.sidebar.radio("Workspace Views", NAV_SECTIONS, index=0, key="sidebar_nav_section")

    st.sidebar.markdown(
        f'<div class="tr-side-card" style="margin-top:0.8rem;">'
        f'<div class="tr-card-title">System Status</div>'
        f'<div class="tr-sidebar-row"><span>Neon PostgreSQL</span>{db_badge}</div>'
        f'<div class="tr-sidebar-row"><span>Primary ({_esc(cfg.llm_provider)})</span>{prim_badge}</div>'
        f'<div class="tr-sidebar-row"><span>Fallback ({_esc(cfg.llm_fallback_provider)})</span>{fb_badge}</div>'
        f'<div class="tr-sidebar-row"><span>Embedding Dim</span><strong>{_esc(cfg.embedding_dim)}d</strong></div>'
        f'<div class="tr-sidebar-row"><span>Trained ML (100k)</span>{ml_badge}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if st.sidebar.button("Refresh Live Stats", use_container_width=True):
        _invalidate_read_cache()
        st.rerun()

    try:
        stats = _cached_ticket_stats()
        st.sidebar.markdown(
            f'<div class="tr-side-card">'
            f'<div class="tr-card-title">Live Snapshot</div>'
            f'<div class="tr-sidebar-row"><span>Total Tickets</span><strong>{stats["total_tickets"]:,}</strong></div>'
            f'<div class="tr-sidebar-row"><span>Next ID</span><strong>T-{stats["next_ticket_id"]:,}</strong></div>'
            f'<div class="tr-sidebar-row"><span>KB Chunks</span><strong>{stats["total_kb_chunks"]:,}</strong></div>'
            f'<div class="tr-sidebar-row"><span>Self-Learned</span><strong>{stats["self_learned_vectors"]:,}</strong></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    except DatabaseConfigError as exc:
        st.sidebar.error(str(exc))
    except Exception as exc:
        st.sidebar.warning(f"Stats unavailable: {exc}")

    return selected_nav


def _clear_selected_ticket() -> None:
    """Clear selected ticket from BOTH session state and URL query params."""
    st.session_state.pop("ws_selected_tid", None)
    try:
        st.query_params.pop("ticket_id", None)
    except Exception:
        pass


def _sanitize_url_params() -> None:
    """Consume valid ticket_id into session_state, drop invalid/stale params, keep URL clean."""
    qp = st.query_params
    raw_tid = str(qp.get("ticket_id", "")).strip()
    raw_filter = str(qp.get("filter", "")).strip()

    if raw_tid.isdigit():
        st.session_state["ws_selected_tid"] = int(raw_tid)
    if raw_filter in ("All Tickets", "Open", "In Progress") and "tw_active_view" not in st.session_state:
        st.session_state["tw_active_view"] = raw_filter

    # Strip query params so the address bar stays cleanly at https://ticketraiser.streamlit.app/
    if len(qp) > 0:
        try:
            st.query_params.clear()
        except Exception:
            pass


def _render_top_pill_switcher() -> str:
    """Instant zero-reload pill navigation bar (All Tickets | Open | In Progress)."""
    if "tw_active_view" not in st.session_state:
        st.session_state["tw_active_view"] = "All Tickets"

    active = st.session_state["tw_active_view"]
    _, center, _ = st.columns([2.2, 2.6, 2.2])
    with center:
        st.markdown('<div class="tw-pill-outer">', unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3)
        for col, label in ((b1, "All Tickets"), (b2, "Open"), (b3, "In Progress")):
            btn_type = "primary" if active == label else "secondary"
            if col.button(label, type=btn_type, use_container_width=True, key=f"tw_pill_{label}"):
                st.session_state["tw_active_view"] = label
                _clear_selected_ticket()
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
    return active


def _render_formal_charts(stats: dict[str, Any]) -> None:
    """Render clean, light-mode, formal Altair bar charts matching the Tabela palette."""
    chart_l, chart_r = st.columns(2)

    with chart_l:
        st.markdown('<div class="tr-chart-card"><div class="tr-card-title">Priority Distribution</div>', unsafe_allow_html=True)
        prio_df = pd.DataFrame(
            [{"Priority": p, "Tickets": int(stats["by_priority"].get(p, 0))} for p in PRIORITIES]
        )
        base = alt.Chart(prio_df).encode(
            x=alt.X("Priority:N", sort=list(PRIORITIES), title=None, axis=alt.Axis(labelAngle=0, labelColor="#434343", labelFontSize=12)),
            y=alt.Y("Tickets:Q", title=None, axis=alt.Axis(gridColor="#ECEBE7", labelColor="#6E6D69", labelFontSize=11, format=",d")),
        )
        bars = base.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=48).encode(
            color=alt.Color(
                "Priority:N",
                scale=alt.Scale(
                    domain=["Low", "Medium", "High", "Urgent"],
                    range=["#D7D6D0", "#B5B4AD", "#7F9B20", "#C6F135"],
                ),
                legend=None,
            ),
            tooltip=["Priority:N", alt.Tooltip("Tickets:Q", format=",d")],
        )
        labels = base.mark_text(dy=-8, fontSize=11.5, fontWeight="bold", color="#2B2D30").encode(
            text=alt.Text("Tickets:Q", format=",d")
        )
        chart = (
            (bars + labels)
            .properties(height=270, background="#FFFFFF")
            .configure_view(stroke=None, fill="#FFFFFF")
            .configure_axis(domainColor="#E2E1DC", tickColor="#E2E1DC")
        )
        st.altair_chart(chart, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with chart_r:
        st.markdown('<div class="tr-chart-card"><div class="tr-card-title">Product Area Distribution</div>', unsafe_allow_html=True)
        if stats["by_area"]:
            area_df = pd.DataFrame(
                [
                    {"Area": k.replace("_", " ").title(), "Tickets": int(v)}
                    for k, v in stats["by_area"].items()
                ]
            ).sort_values("Tickets", ascending=False)
            base_a = alt.Chart(area_df).encode(
                y=alt.Y("Area:N", sort="-x", title=None, axis=alt.Axis(labelColor="#434343", labelFontSize=11.5, labelLimit=180)),
                x=alt.X("Tickets:Q", title=None, axis=alt.Axis(gridColor="#ECEBE7", labelColor="#6E6D69", labelFontSize=11, format=",d")),
            )
            bars_a = base_a.mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, height=20, color="#9BC418").encode(
                tooltip=["Area:N", alt.Tooltip("Tickets:Q", format=",d")],
            )
            labels_a = base_a.mark_text(align="left", dx=5, fontSize=11, fontWeight="bold", color="#2B2D30").encode(
                text=alt.Text("Tickets:Q", format=",d")
            )
            chart_a = (
                (bars_a + labels_a)
                .properties(height=270, background="#FFFFFF")
                .configure_view(stroke=None, fill="#FFFFFF")
                .configure_axis(domainColor="#E2E1DC", tickColor="#E2E1DC")
            )
            st.altair_chart(chart_a, use_container_width=True)
        else:
            st.caption("No product area data available yet.")
        st.markdown("</div>", unsafe_allow_html=True)


def _pixel_progress_bar_html(pct: int, total_blocks: int = 24) -> str:
    """Render a crisp pixelated block progress bar in warm-stone + lime."""
    filled = max(1, min(total_blocks, round((pct / 100.0) * total_blocks)))
    blocks = []
    for i in range(total_blocks):
        if i < filled - 1:
            cls = "on-soft" if i % 2 == 0 else "on"
        elif i == filled - 1:
            cls = "head"
        else:
            cls = ""
        blocks.append(f'<div class="tp-pixel {cls}"></div>')
    return f'<div class="tp-pixel-track">{"".join(blocks)}</div>'


def _render_all_tickets_canvas() -> None:
    """Exact Tabela floor-plan canvas (ONLY for All Tickets view) + scrollable table.

    Clicking a table opens the dedicated Ticket Detail view right at the top
    (no giant canvas repeated above the details!).
    """
    # Sync & clean URL params so the address bar stays clean without losing clicked ticket state
    _sanitize_url_params()
    selected_tid: int | None = (
        int(st.session_state["ws_selected_tid"])
        if st.session_state.get("ws_selected_tid") is not None
        else None
    )

    if selected_tid is not None:
        nav_l, nav_r = st.columns([1.5, 4.5])
        with nav_l:
            if st.button("Back to All Tickets", type="primary", use_container_width=True, key="ws_back_btn"):
                _clear_selected_ticket()
                st.rerun()
        with nav_r:
            st.caption(f"Viewing live record T-{selected_tid} from Neon PostgreSQL.")

        loader = st.empty()
        loader.markdown(_loader_html(f"Opening Ticket T-{selected_tid}..."), unsafe_allow_html=True)
        try:
            ticket_obj = get_ticket(selected_tid)
        finally:
            loader.empty()

        if not ticket_obj:
            st.warning(f"Ticket T-{selected_tid} was not found in Neon.")
        else:
            _section_header(f"Ticket T-{selected_tid} Details", "Complete live ticket record, AI assistance, similar tickets, KB references, and audit history.")
            _render_ticket_card(ticket_obj)

            # Inline AI Assistant & Similar Solutions right inside Ticket Details
            st.divider()
            st.markdown("#### AI Assistant, Similar Resolved Tickets & KB References")
            ai_c1, ai_c2 = st.columns([1.2, 1.2])
            with ai_c1:
                find_sim_btn = st.button("Find Similar Tickets & KB Docs", use_container_width=True, key=f"td_sim_{selected_tid}")
            with ai_c2:
                draft_ai_btn = st.button("Draft AI Reply & Save to Ticket", type="primary", use_container_width=True, key=f"td_rag_{selected_tid}")

            query_text = f"{ticket_obj['subject']}\n{ticket_obj['description']}"
            if find_sim_btn:
                with st.spinner("Searching pgvector for similar resolved tickets and KB chunks..."):
                    ctx = retrieve_rag_context(
                        query_text,
                        top_k_tickets=4,
                        top_k_docs=3,
                        exclude_ticket_id=selected_tid,
                    )
                st.session_state[f"td_sim_ctx_{selected_tid}"] = ctx

            if draft_ai_btn:
                with st.spinner("Drafting grounded AI reply and saving to ticket history..."):
                    rag_res = draft_rag_reply(query_text)
                if rag_res.status == "ok":
                    record_ai_reply_history(
                        selected_tid,
                        reply_text=rag_res.reply,
                        provider=rag_res.provider_used,
                        model=rag_res.model_used,
                    )
                    _invalidate_read_cache()
                st.session_state[f"td_rag_res_{selected_tid}"] = rag_res

            rag_saved = st.session_state.get(f"td_rag_res_{selected_tid}")
            if rag_saved:
                if rag_saved.status == "ok":
                    st.success(f"AI reply saved to history ({rag_saved.provider_used} / {rag_saved.model_used}). The AI chair on the workspace canvas is now updated.")
                    st.markdown(rag_saved.reply)
                    with st.expander("Copy AI Reply"):
                        st.code(rag_saved.reply, language="markdown")
                elif rag_saved.status == "not_found":
                    st.warning(rag_saved.reply)
                else:
                    st.error(rag_saved.reply)

            sim_ctx = st.session_state.get(f"td_sim_ctx_{selected_tid}") or (
                {"tickets": rag_saved.cited_tickets, "docs": rag_saved.cited_docs}
                if rag_saved and (rag_saved.cited_tickets or rag_saved.cited_docs)
                else None
            )
            if sim_ctx:
                sc_t, sc_d = st.columns(2)
                with sc_t:
                    st.markdown("**Similar Resolved Tickets**")
                    if not sim_ctx["tickets"]:
                        st.caption("No matching resolved tickets found.")
                    for t in sim_ctx["tickets"]:
                        with st.expander(f"T-{t['ticket_id']} | sim={t['similarity']:.3f}"):
                            st.write(t["description"])
                            st.success(f"Resolution: {t.get('resolution_note') or '-'}")
                with sc_d:
                    st.markdown("**Knowledge Base References**")
                    if not sim_ctx["docs"]:
                        st.caption("No matching KB chunks found.")
                    for d in sim_ctx["docs"]:
                        with st.expander(f"{d['doc_name']} chunk #{d['chunk_index']} | sim={d['similarity']:.3f}"):
                            st.write(d["chunk_text"])

            st.divider()
            st.markdown("#### Update Status / Assignee / Resolution Note")
            _render_inline_update_form(ticket_obj, key_prefix="ws_upd")
        return

    loader = st.empty()
    if "canvas_loaded_once" not in st.session_state:
        loader.markdown(_loader_html("Setting up your Ticket Workspace..."), unsafe_allow_html=True)

    try:
        canvas_tickets = _cached_canvas_tickets(None, len(TABLE_SLOTS))
    except DatabaseConfigError as exc:
        loader.empty()
        st.error(str(exc))
        return
    except Exception as exc:
        loader.empty()
        st.error(f"Could not load workspace tickets from Neon: {exc}")
        return
    finally:
        loader.empty()
        st.session_state["canvas_loaded_once"] = True

    table_html_parts = []
    for idx, ticket in enumerate(canvas_tickets):
        css_cls, top, left, orientation, chair_count, default_sel = TABLE_SLOTS[idx]
        tid = int(ticket["ticket_id"])
        sel_cls = " selected" if default_sel else ""

        chair_states = _compute_chair_states(ticket, chair_count)
        chairs_html = _build_chairs_html(orientation, chair_states)

        topic_preview = (ticket.get("subject") or "").strip()
        if len(topic_preview) > 54:
            topic_preview = topic_preview[:51].rstrip() + "..."
        selected_tag = f'<div class="tw-selected-tag">Open T-{tid} Details</div>' if default_sel else ""
        href = f"?filter=All%20Tickets&ticket_id={tid}"

        table_html_parts.append(
            f'<a class="tw-table-link {css_cls}{sel_cls}" href="{href}" target="_self" '
            f'style="top:{top}; left:{left};">'
            f'<div class="tw-select-frame">'
            f'<span class="tw-handle tl"></span><span class="tw-handle tr"></span>'
            f'<span class="tw-handle bl"></span><span class="tw-handle br"></span>'
            f'{selected_tag}'
            f'<div class="tw-hover-topic">'
            f'<span style="display:inline-block; font-size:9.5px; font-weight:700; text-transform:uppercase; '
            f'letter-spacing:0.04em; background:#EBF0DA; color:#3F5113; padding:1px 6px; border-radius:4px; margin-right:6px;">'
            f'{_esc(ticket["status"])}</span>{_esc(topic_preview)}</div>'
            f'<div class="tw-table-assembly {orientation}">'
            f'{chairs_html}'
            f'<div class="tw-table-top"><span class="tw-table-label">T-{tid}</span></div>'
            f'</div></div></a>'
        )

    stage_raw = (
        '<div class="tw-stage">'
        '<svg class="tw-scribble-left" viewBox="0 0 90 160" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M-12 20 C 42 10, 68 58, 22 92 C -10 116, 48 136, 70 112" stroke="#D5EF5A" stroke-width="2" stroke-linecap="round"/></svg>'
        '<svg class="tw-scribble-bottom" viewBox="0 0 110 110" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M-10 95 C 18 28, 72 44, 54 112" stroke="#D5EF5A" stroke-width="2" stroke-linecap="round"/></svg>'
        '<div class="tw-centerpiece">'
        '<div class="tw-badge-wrap">'
        '<svg class="tw-badge-svg" viewBox="0 0 160 52" fill="none" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="none"><path d="M12 29 C 16 9, 136 5, 148 23 C 156 36, 118 46, 70 46 C 24 46, 4 38, 12 22 C 20 8, 120 7, 144 26" stroke="#D5EF5A" stroke-width="1.9" stroke-linecap="round"/></svg>'
        '<span class="tw-badge-text">Ticket Workspace</span>'
        '</div>'
        '<h1 class="tw-headline">Manage IT Support<br/>Tickets Effortlessly</h1>'
        '</div>'
        f'{"".join(table_html_parts)}'
        '<div class="tw-legend">'
        '<span class="tw-legend-item"><span class="tw-legend-dot" style="background:#E7E6E0;"></span>Created</span>'
        '<span class="tw-legend-item"><span class="tw-legend-dot" style="background:#DDE7C5; border-color:#93AA56;"></span>Human Reply</span>'
        '<span class="tw-legend-item"><span class="tw-legend-dot" style="background:#DCE5F2; border-color:#6B84A8;"></span>AI Response</span>'
        '<span class="tw-legend-item"><span class="tw-legend-dot" style="background:#A9BE6B; border-color:#6B7F32;"></span>Resolved</span>'
        '<span class="tw-legend-item"><span class="tw-legend-dot" style="background:rgba(255,255,255,0.55);"></span>Waiting</span>'
        '</div></div>'
    )
    st.markdown(stage_raw, unsafe_allow_html=True)

    a_left, a_mid = st.columns([1.4, 4.8])
    with a_left:
        if st.button("Add Ticket", type="primary", use_container_width=True, key="ws_toggle_add"):
            st.session_state["ws_show_add"] = not st.session_state.get("ws_show_add", False)
    with a_mid:
        st.caption(
            f"Showing {len(canvas_tickets)} live Neon ticket(s). Hover a table to reveal its topic. "
            "Click any table to open its dedicated detail page."
        )

    if st.session_state.get("ws_show_add", False):
        st.markdown('<div class="tr-card" style="border-left:4px solid #C6F135;">', unsafe_allow_html=True)
        tab_create(compact=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    _section_header(
        "All Tickets Directory",
        "Scrollable, searchable, and filterable live table powered by Neon PostgreSQL.",
    )
    f1, f2, f3, f4, f5 = st.columns([2.2, 1.0, 1.0, 1.2, 0.9])
    with f1:
        tbl_query = st.text_input("Search", placeholder="Search ID, subject, description, or assignee...", key="ws_table_search", label_visibility="collapsed")
    with f2:
        tbl_status = st.selectbox("Status", ["All", *STATUS_ORDER], index=0, key="ws_tbl_status", label_visibility="collapsed")
    with f3:
        tbl_priority = st.selectbox("Priority", ["All", *PRIORITIES], index=0, key="ws_tbl_priority", label_visibility="collapsed")
    with f4:
        tbl_area = st.selectbox("Product Area", ["All", *PRODUCT_AREAS], index=0, key="ws_tbl_area", label_visibility="collapsed")
    with f5:
        tbl_source = st.selectbox("Source", ["All", "app", "kaggle", "demo"], index=0, key="ws_tbl_source", label_visibility="collapsed")

    # Real SQL OFFSET Pagination (resets to page 1 whenever search/filters change)
    page_size = 25
    filter_sig = f"{tbl_query}|{tbl_status}|{tbl_priority}|{tbl_area}|{tbl_source}"
    if st.session_state.get("ws_dir_filter_sig") != filter_sig:
        st.session_state["ws_dir_filter_sig"] = filter_sig
        st.session_state["ws_dir_page"] = 1

    st_f = None if tbl_status == "All" else tbl_status
    pr_f = None if tbl_priority == "All" else tbl_priority
    ar_f = None if tbl_area == "All" else tbl_area
    so_f = None if tbl_source == "All" else tbl_source

    total_matches = _cached_table_count(tbl_query, st_f, pr_f, ar_f, so_f)
    total_pages = max(1, (total_matches + page_size - 1) // page_size)
    cur_page = max(1, min(int(st.session_state.get("ws_dir_page", 1)), total_pages))
    st.session_state["ws_dir_page"] = cur_page
    offset = (cur_page - 1) * page_size

    rows = _cached_table_tickets(
        query=tbl_query,
        status_filter=st_f,
        priority_filter=pr_f,
        product_area_filter=ar_f,
        source_filter=so_f,
        limit=page_size,
        offset=offset,
    )
    if not rows:
        st.info("No tickets match your current search and filters.")
    else:
        start_num = offset + 1
        end_num = offset + len(rows)
        st.caption(
            f"Showing {start_num:,}–{end_num:,} of {total_matches:,} matching ticket(s) "
            f"(Page {cur_page} of {total_pages}). Click any Ticket ID to open its full details."
        )
        dir_rows = []
        for r in rows:
            tid = int(r["ticket_id"])
            subj = (r["subject"] or "")
            subj_disp = subj[:68] + ("..." if len(subj) > 68 else "")
            dir_rows.append(
                f"<tr>"
                f"<td><a class='tr-tid-link' href='?filter=All%20Tickets&ticket_id={tid}' target='_self'>T-{tid}</a></td>"
                f"<td>{_esc(subj_disp)}</td>"
                f"<td>{_status_pill_html(r['status'])}</td>"
                f"<td>{_esc(r['priority'])}</td>"
                f"<td>{_esc(r['product_area'])}</td>"
                f"<td>{_esc(r['assignee'])}</td>"
                f"<td style='text-align:right;'>{int(r['history_count'] or 0)}</td>"
                f"<td style='white-space:nowrap;'>{_esc(_format_ts(r['created_at']))}</td>"
                f"<td style='white-space:nowrap;'>{_esc(_format_ts(r['updated_at']))}</td>"
                f"</tr>"
            )
        _render_light_table_html(
            ["Ticket", "Subject", "Status", "Priority", "Product Area", "Assignee", "Responses", "Created", "Updated"],
            dir_rows,
            max_height=460,
        )

        pg_l, pg_m, pg_r = st.columns([1.1, 2.8, 1.1])
        with pg_l:
            if st.button("Previous Page", disabled=(cur_page <= 1), use_container_width=True, key="ws_pg_prev"):
                st.session_state["ws_dir_page"] = cur_page - 1
                st.rerun()
        with pg_m:
            st.markdown(
                f"<div style='text-align:center; padding-top:0.45rem; font-size:0.84rem; color:#5C5B57;'>"
                f"Page <strong>{cur_page}</strong> of <strong>{total_pages}</strong> &middot; {total_matches:,} total ticket(s)</div>",
                unsafe_allow_html=True,
            )
        with pg_r:
            if st.button("Next Page", disabled=(cur_page >= total_pages), use_container_width=True, key="ws_pg_next"):
                st.session_state["ws_dir_page"] = cur_page + 1
                st.rerun()


def _render_open_view() -> None:
    """Open tab: Raise Ticket + Open Queue + Live Stats & Charts + Older Solved Archive."""
    loader = st.empty()
    loader.markdown(_loader_html("Loading Open queue, analytics, and solved archive..."), unsafe_allow_html=True)
    try:
        stats = _cached_ticket_stats()
        open_rows = _cached_table_tickets("", "Open", None, None, None, 20)
        solved_rows = _cached_solved_archive(18)
    except DatabaseConfigError as exc:
        loader.empty()
        st.error(str(exc))
        return
    except Exception as exc:
        loader.empty()
        st.error(f"Could not load Open view: {exc}")
        return
    finally:
        loader.empty()

    st.markdown(
        '<div class="tr-warm-panel">'
        '<div class="tr-card-title" style="color:#434343;">Open Desk &amp; Intake</div>'
        '<h2 style="margin:0; font-size:1.85rem; font-weight:600; color:#1A1F25; letter-spacing:-0.025em;">'
        'Raise Tickets &amp; Review Live Queue</h2>'
        '<p style="margin:0.35rem 0 0 0; font-size:0.9rem; color:#5C5B57;">'
        'Check similar solutions before submitting, triage open tickets, track stats, and browse older solved fixes.'
        '</p></div>',
        unsafe_allow_html=True,
    )

    # 1. Raise a new ticket right at the top
    with st.expander("Raise New Ticket (with Solve Before Submit)", expanded=True):
        tab_create(compact=True)

    # 2. Live KPI Stats & Charts (same Tabela charcoal + lime palette)
    st.divider()
    _section_header("Live Support Stats & Graphs", "Real-time counts pulled from Neon PostgreSQL.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Open", f"{stats['by_status'].get('Open', 0):,}")
    k2.metric("In Progress", f"{stats['by_status'].get('In Progress', 0):,}")
    k3.metric("Resolved", f"{stats['by_status'].get('Resolved', 0):,}")
    k4.metric("Closed", f"{stats['by_status'].get('Closed', 0):,}")

    _render_formal_charts(stats)

    # 3. Live Open Tickets Queue
    st.divider()
    _section_header(f"Current Open Queue ({len(open_rows)} latest)", "Start working on any open ticket with one click.")
    if not open_rows:
        st.info("No open tickets waiting right now.")
    else:
        for r in open_rows[:10]:
            c_info, c_act = st.columns([4.2, 1.3])
            with c_info:
                st.markdown(
                    f'<div class="tr-card" style="padding:0.9rem 1.15rem; margin-bottom:0.5rem;">'
                    f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem;">'
                    f'<strong style="color:#1A1F25;">T-{r["ticket_id"]} &mdash; {_esc(r["subject"])}</strong>'
                    f'<span class="tr-pill tr-pill-open">{_esc(r["priority"])}</span>'
                    f'</div>'
                    f'<div class="tr-card-meta">Area: <strong>{_esc(r["product_area"])}</strong> &middot; '
                    f'Assignee: <strong>{_esc(r["assignee"])}</strong> &middot; '
                    f'Opened {_esc(_format_age(r["created_at"]))}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with c_act:
                st.write("")
                if st.button("Start Progress", key=f"open_start_{r['ticket_id']}", use_container_width=True):
                    try:
                        update_ticket(int(r["ticket_id"]), new_status="In Progress", note="Moved to In Progress from Open queue.")
                        _invalidate_read_cache()
                        st.success(f"T-{r['ticket_id']} moved to In Progress.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

    # 4. Older Solved Tickets Archive
    st.divider()
    _section_header(
        "Older Solved Tickets Archive",
        "Previously resolved tickets with recorded resolution notes (ordered oldest first).",
    )
    if not solved_rows:
        st.info("No older solved tickets with meaningful resolutions found.")
    else:
        for s in solved_rows:
            resolved_dt = s.get("resolved_at") or s.get("updated_at")
            with st.expander(
                f"T-{s['ticket_id']} | {s['product_area']} | Solved {_format_age(resolved_dt)} | {s['subject'][:68]}"
            ):
                st.write(f"**Issue:** {s['description']}")
                st.markdown(
                    f'<div class="tr-card" style="border-left:4px solid #C6F135; margin-top:0.5rem;">'
                    f'<div class="tr-card-title">Recorded Resolution</div>'
                    f'<div style="color:#1C1C1B;">{_esc(s["resolution_note"])}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )


def _render_in_progress_timeline() -> None:
    """In Progress tab: Tabela-themed progress timeline bars for active tickets."""
    loader = st.empty()
    loader.markdown(_loader_html("Building progress timelines for active tickets..."), unsafe_allow_html=True)
    try:
        rows = _cached_table_tickets("", "In Progress", None, None, None, 40)
        stats = _cached_ticket_stats()
    except DatabaseConfigError as exc:
        loader.empty()
        st.error(str(exc))
        return
    except Exception as exc:
        loader.empty()
        st.error(f"Could not load In Progress tickets: {exc}")
        return
    finally:
        loader.empty()

    total_in_prog = stats["by_status"].get("In Progress", 0)
    st.markdown(
        f'<div class="tp-hero">'
        f'<div class="tr-card-title" style="color:#434343;">Active Workflow Timelines</div>'
        f'<h2 style="margin:0; font-size:1.85rem; font-weight:600; color:#1A1F25; letter-spacing:-0.025em;">'
        f'{total_in_prog:,} Tickets Currently In Progress</h2>'
        f'<p style="margin:0.35rem 0 0 0; font-size:0.9rem; color:#5C5B57;">'
        f'Track each active ticket along the strict 4-stage lifecycle: Open &rarr; In Progress &rarr; Resolved &rarr; Closed.'
        f'</p></div>',
        unsafe_allow_html=True,
    )

    f1, f2 = st.columns([2.2, 1.2])
    with f1:
        filter_q = st.text_input("Filter active tickets", placeholder="Search ID, subject, or assignee...", key="ip_search", label_visibility="collapsed")
    with f2:
        filter_prio = st.selectbox("Priority", ["All", *PRIORITIES], index=0, key="ip_prio", label_visibility="collapsed")

    filtered = [
        r for r in rows
        if (filter_prio == "All" or r["priority"] == filter_prio)
        and (
            not filter_q.strip()
            or filter_q.strip().lower() in f"t-{r['ticket_id']} {r['subject']} {r['assignee']} {r['product_area']}".lower()
        )
    ]

    if not filtered:
        st.info("No In Progress tickets match your filters.")
        return

    st.caption(f"Showing {len(filtered)} active ticket timeline(s).")
    for r in filtered[:25]:
        # Real progress percentage based on stage + response activity
        has_updates = int(r.get("history_count") or 0) > 1 or r["assignee"] != "Unassigned"
        pct = 55 if has_updates else 42
        steps_html = (
            '<div class="tp-steps">'
            '<div class="tp-step done"><span class="tp-dot"></span>Open</div>'
            '<div class="tp-step current"><span class="tp-dot"></span>In Progress</div>'
            '<div class="tp-step"><span class="tp-dot"></span>Resolved</div>'
            '<div class="tp-step"><span class="tp-dot"></span>Closed</div>'
            '</div>'
        )
        prio_pill_cls = "tr-pill-danger" if r["priority"] in ("Urgent", "High") else "tr-pill-neutral"
        st.markdown(
            f'<div class="tp-card">'
            f'<div class="tp-header-row">'
            f'<div><div class="tp-title">T-{r["ticket_id"]} &mdash; {_esc(r["subject"])}</div>'
            f'<div class="tp-meta">Area: <strong>{_esc(r["product_area"])}</strong> &middot; '
            f'Assignee: <strong>{_esc(r["assignee"])}</strong> &middot; '
            f'Updates logged: <strong>{int(r["history_count"] or 0)}</strong> &middot; '
            f'Updated {_esc(_format_age(r["updated_at"]))}</div></div>'
            f'<div style="display:flex; gap:0.4rem; align-items:center;">'
            f'<span class="tr-pill {prio_pill_cls}">{_esc(r["priority"])}</span>'
            f'<span class="tr-pill tr-pill-progress">{pct}%</span>'
            f'</div></div>'
            f'{_pixel_progress_bar_html(pct)}'
            f'{steps_html}</div>',
            unsafe_allow_html=True,
        )
        with st.expander(f"Manage T-{r['ticket_id']} (Add Note / Mark Resolved)"):
            full_t = get_ticket(int(r["ticket_id"]))
            if full_t:
                _render_inline_update_form(full_t, key_prefix=f"ip_upd_{r['ticket_id']}")


def view_ticket_workspace() -> None:
    """Main workspace with zero-reload pill switcher: All Tickets | Open | In Progress."""
    active_view = _render_top_pill_switcher()
    if active_view == "All Tickets":
        _render_all_tickets_canvas()
    elif active_view == "Open":
        _render_open_view()
    else:
        _render_in_progress_timeline()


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

        note = st.text_area("Progress / Audit Note", placeholder="Investigation steps, handoff reason, or update...", height=75)
        resolution_note = st.text_area(
            "Resolution Note (required when moving to Resolved — indexed for Self-Learning)",
            value=ticket.get("resolution_note") or "",
            placeholder="Describe the concrete fix (15+ characters, 3+ words)...",
            height=80,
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
                f'<div class="tr-card">'
                f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                f'<span class="tr-card-title" style="margin:0;">{_esc(st_name)}</span>'
                f'{_status_pill_html(st_name)}</div>'
                f'<div class="tr-card-value" style="margin-top:0.55rem;">{count:,}</div>'
                f'<div class="tr-card-meta">{pct:.1f}% of all tickets</div></div>',
                unsafe_allow_html=True,
            )

        _render_formal_charts(stats)

        with st.expander("Neon Database Storage Report"):
            report = _cached_db_size_report()
            st.write(
                f"**Total DB Size:** {report['summary']['total_pretty']} "
                f"({report['summary']['total_bytes'] / (1024**2):.2f} MB / 1024 MB free limit)"
            )
            tbl_rows = [
                (
                    f"<tr>"
                    f"<td><strong>{_esc(t['table_name'])}</strong></td>"
                    f"<td>{_esc(t['data_size'])}</td>"
                    f"<td>{_esc(t['index_size'])}</td>"
                    f"<td>{_esc(t['total_size'])}</td>"
                    f"</tr>"
                )
                for t in report["tables"]
            ]
            _render_light_table_html(["Table", "Data", "Indexes", "Total"], tbl_rows, max_height=340)
    except Exception as exc:
        st.error(f"Could not load overview: {exc}")


def tab_create(compact: bool = False) -> None:
    if not compact:
        _section_header(
            "Create New Ticket (Smart Check-First Gate)",
            "Searches the existing Neon dataset and help documents FIRST. If a solution already exists, answers from it before accepting a duplicate ticket; if not, creates the new ticket immediately.",
        )

    prefix = "ws_add" if compact else "create"
    col_left, col_right = st.columns([2, 1])
    with col_left:
        subject = st.text_input("Subject *", placeholder="e.g., Unable to sign in with MFA verification code", key=f"{prefix}_subject_input")
        description = st.text_area("Description *", height=120, placeholder="Describe the issue, error message, and steps already tried...", key=f"{prefix}_desc_input")
    with col_right:
        product_area = st.selectbox("Product Area *", PRODUCT_AREAS, index=0, key=f"{prefix}_area_input")
        priority = st.selectbox("Priority *", PRIORITIES, index=1, key=f"{prefix}_priority_input")
        assignee = st.text_input("Assignee (optional)", placeholder="Unassigned", key=f"{prefix}_assignee_input")
        created_by = st.text_input("Created By", value="support_agent", key=f"{prefix}_by_input")

    def _do_create_ticket() -> None:
        dedupe_sig = f"{subject.strip().lower()}||{description.strip().lower()}||{product_area}||{priority}"
        if st.session_state.get("last_created_sig") == dedupe_sig:
            st.warning("This exact ticket was just submitted. Edit the text before submitting again.")
            return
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
        st.session_state.pop(f"{prefix}_sbs_rag_reply", None)
        st.session_state["ws_show_add"] = False
        _invalidate_read_cache()
        st.success(
            f"Created Ticket T-{ticket['ticket_id']} "
            f"(status: {ticket['status']}, vectors upserted: {ticket['embedding_chunks']})."
        )

    btn_smart, btn_check = st.columns([1.4, 1.0])
    with btn_smart:
        smart_submit = st.button("Check Dataset & Submit Ticket", type="primary", use_container_width=True, key=f"{prefix}_smart_submit_btn")
    with btn_check:
        check_only = st.button("Preview Similar Solutions Only", use_container_width=True, key=f"{prefix}_sbs_btn")

    if smart_submit or check_only:
        if not subject.strip() or not description.strip():
            st.error("Both Subject and Description are required.")
        else:
            try:
                cfg = load_settings()
                with st.spinner("Checking existing dataset & KB vectors first..."):
                    sbs = find_solve_before_submit_suggestions(
                        subject,
                        description,
                        threshold=float(cfg.rag_similarity_threshold),
                    )
                has_match = bool(sbs["tickets"] or sbs["docs"])
                if has_match:
                    st.session_state[f"{prefix}_sbs_result"] = sbs
                    st.session_state.pop(f"{prefix}_sbs_rag_reply", None)
                    if smart_submit:
                        # Automatically draft a grounded answer from existing dataset / KB!
                        with st.spinner("Existing match found — drafting answer from dataset..."):
                            rag_res = draft_rag_reply(
                                f"{subject.strip()}\n{description.strip()}",
                                threshold=float(cfg.rag_similarity_threshold),
                            )
                        st.session_state[f"{prefix}_sbs_rag_reply"] = rag_res
                else:
                    st.session_state.pop(f"{prefix}_sbs_result", None)
                    st.session_state.pop(f"{prefix}_sbs_rag_reply", None)
                    if smart_submit:
                        st.info("No similar solution found in dataset — accepting and creating your new ticket!")
                        _do_create_ticket()
                    else:
                        st.info(sbs["message"])
            except Exception as exc:
                st.error(f"Could not check dataset: {exc}")

    sbs_res = st.session_state.get(f"{prefix}_sbs_result")
    if sbs_res:
        st.markdown(
            '<div class="tr-card" style="border-left:4px solid #C6F135;">'
            '<div class="tr-card-title" style="color:#434343;">Existing Solution Found in Dataset</div>'
            '<div style="font-size:0.86rem; color:#434343;">'
            'We found matching resolved tickets / help docs before creating a duplicate ticket. '
            'Review the answer below — only accept &amp; create a new ticket if this does not solve your issue.</div></div>',
            unsafe_allow_html=True,
        )
        rag_draft = st.session_state.get(f"{prefix}_sbs_rag_reply")
        if rag_draft and rag_draft.status == "ok":
            st.markdown(
                f'<div class="tr-pill-row" style="margin-bottom:0.45rem;">'
                f'<span class="tr-pill tr-pill-ok">Answered from Dataset ({_esc(rag_draft.provider_used)})</span>'
                f'<span class="tr-pill tr-pill-neutral">Top Similarity: {rag_draft.max_similarity:.3f}</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(rag_draft.reply)
        elif rag_draft and rag_draft.status == "llm_error":
            st.warning(rag_draft.reply)

        s_t, s_d = st.columns(2)
        with s_t:
            st.markdown("**Matching Resolved Tickets**")
            if not sbs_res["tickets"]:
                st.caption("None met the similarity threshold.")
            for t in sbs_res["tickets"]:
                with st.expander(f"T-{t['ticket_id']} | sim={t['similarity']:.3f}"):
                    st.write(f"**Issue:** {t['description']}")
                    st.success(f"Resolution: {t.get('resolution_note') or '-'}")
        with s_d:
            st.markdown("**Matching Help Document Chunks**")
            if not sbs_res["docs"]:
                st.caption("None met the similarity threshold.")
            for d in sbs_res["docs"]:
                with st.expander(f"{d['doc_name']} chunk #{d['chunk_index']} | sim={d['similarity']:.3f}"):
                    st.write(d["chunk_text"])

        c_solved, c_force = st.columns(2)
        with c_solved:
            if st.button("This Solved My Issue — Do Not Create Ticket", use_container_width=True, key=f"{prefix}_cancel_dup"):
                st.session_state.pop(f"{prefix}_sbs_result", None)
                st.session_state.pop(f"{prefix}_sbs_rag_reply", None)
                st.success("Great — duplicate ticket avoided!")
        with c_force:
            if st.button("Not Solved — Accept & Create New Ticket Anyway", type="primary", use_container_width=True, key=f"{prefix}_force_create"):
                if not subject.strip() or not description.strip():
                    st.error("Both Subject and Description are required.")
                else:
                    try:
                        _do_create_ticket()
                    except Exception as exc:
                        st.error(f"Could not create ticket: {exc}")


def tab_view() -> None:
    _section_header("View Ticket by ID", "Look up any ticket by numeric ID (e.g., 10001) or dataset external ID (e.g., TCKT_000001).")
    default_id = st.session_state.get("last_ticket_id", "")
    col_in, col_btn = st.columns([3, 1])
    with col_in:
        raw_id = st.text_input("Ticket ID", value=default_id, key="view_ticket_id_input", placeholder="e.g., 10001 or TCKT_000001", label_visibility="collapsed")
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
        except Exception as exc:
            st.error(f"Error loading ticket: {exc}")


def tab_update() -> None:
    _section_header(
        "Update Ticket & Self-Learning",
        "Strict lifecycle: <strong>Open &rarr; In Progress &rarr; Resolved &rarr; Closed</strong>. "
        "Meaningful resolution notes immediately power Search, Solve Before Submit, and RAG.",
    )
    default_id = st.session_state.get("last_ticket_id", "")
    col_in, col_btn = st.columns([3, 1])
    with col_in:
        raw_id = st.text_input("Ticket ID to Update", value=default_id, key="update_ticket_id_input", placeholder="e.g., 10001", label_visibility="collapsed")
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
    _render_inline_update_form(ticket, key_prefix="tab_upd")


def tab_search() -> None:
    _section_header(
        "Semantic Ticket Search",
        "Switch live between <strong>Pre-trained Neural Vectors</strong> (FastEmbed + Neon <code>pgvector</code>) "
        "and the <strong>Trained ML Model</strong> (TF-IDF + Logistic Regression trained on 100k Kaggle tickets).",
    )
    engine_options = ["Pre-trained Vector (FastEmbed + pgvector)"]
    if is_ml_model_available():
        engine_options.append("Trained ML (TF-IDF + LogReg on 100k)")
    selected_engine = st.radio(
        "Retrieval Engine",
        engine_options,
        horizontal=True,
        key="search_engine_switcher",
    )

    col_q, col_k = st.columns([3, 1])
    with col_q:
        query = st.text_input("Search query", placeholder="e.g., Find similar login issues or MFA verification code failing", key="semantic_search_query")
    with col_k:
        top_k = st.slider("Results", 3, 20, 8)

    if selected_engine.startswith("Pre-trained Vector"):
        f1, f2, f3 = st.columns(3)
        with f1:
            status_opt = st.selectbox("Status filter", ["All", *STATUS_ORDER], index=0, key="search_status_filter")
        with f2:
            area_opt = st.selectbox("Product area filter", ["All", *PRODUCT_AREAS], index=0, key="search_area_filter")
        with f3:
            st.write("")
            st.write("")
            only_resolved = st.checkbox("Only resolved with real fix", value=False)
    else:
        status_opt, area_opt, only_resolved = "All", "All", False

    if st.button("Search Similar Tickets", type="primary"):
        if not query.strip():
            st.warning("Enter a search query first.")
            return
        if selected_engine.startswith("Trained ML"):
            try:
                pred = predict_issue_type(query, top_k=3)
                hits = search_tickets_tfidf(query, limit=top_k)
                st.markdown(
                    f'<div class="tr-card"><div class="tr-card-title">Trained ML Prediction</div>'
                    f'<div style="font-size:1.15rem;font-weight:700;color:#141413;">'
                    f'{_esc(pred["label"])} '
                    f'<span class="tr-pill tr-pill-ok">{pred["confidence"] * 100:.1f}% confidence</span></div>'
                    f'<div style="font-size:0.84rem;color:#666560;margin-top:0.35rem;">'
                    f'Model: {_esc(pred["model_name"])}</div></div>',
                    unsafe_allow_html=True,
                )
                for p in pred["top_predictions"]:
                    pct = int(round(p["confidence"] * 100))
                    st.markdown(
                        f'<div style="margin:0.35rem 0;">'
                        f'<span style="font-size:0.85rem;font-weight:600;color:#1C1C1B;">{_esc(p["label"])}</span> '
                        f'<span style="font-size:0.82rem;color:#666560;">({pct}%)</span>'
                        f'{_pixel_progress_bar_html(pct, total_blocks=20)}</div>',
                        unsafe_allow_html=True,
                    )
                if not hits:
                    st.info("No matching TF-IDF resolved patterns found for that wording.")
                    return
                st.success(f"Found {len(hits)} matching resolved pattern(s) from the 100,000-row Kaggle training index.")
                for h in hits:
                    with st.expander(
                        f"T-{h['ticket_id']} | TF-IDF: {h['similarity']:.3f} | "
                        f"{h['issue_type']} ({h['support_count']:,} resolved) | {h['subject']}"
                    ):
                        st.markdown(
                            f"**Product Area:** `{h['product_area']}` | **Issue Type:** `{h['issue_type']}` | "
                            f"**Occurrences in 100k:** `{h['support_count']:,}`"
                        )
                        st.success(f"Most common resolution: {h['resolution_note']}")
            except Exception as exc:
                st.error(f"Trained ML search failed: {exc}")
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
                st.info("No matching tickets found for your filters.")
                return
            st.success(f"Found {len(hits)} similar ticket(s) via Neon pgvector.")
            for h in hits:
                with st.expander(f"T-{h['ticket_id']} | Similarity: {h['similarity']:.3f} | {h['status']} | {h['subject']}"):
                    st.markdown(f"**Product Area:** `{h['product_area']}` | **Priority:** `{h['priority']}` | **Assignee:** `{h['assignee']}` | **Source:** `{h['source']}`")
                    st.write(h["description"])
                    if h.get("resolution_note"):
                        st.success(f"Resolution: {h['resolution_note']}")
        except Exception as exc:
            st.error(f"Semantic search failed: {exc}")


def tab_rag() -> None:
    cfg = load_settings()
    _section_header("RAG Reply Assistant", "Retrieves similar Resolved tickets and overlapping Help Document chunks. Returns <strong>not found</strong> below threshold.")
    issue_text = st.text_area("Customer issue / ticket message", placeholder="e.g., User says their authenticator 6-digit MFA code keeps showing invalid after switching phones.", height=120, key="rag_issue_input")
    c1, c2, c3 = st.columns(3)
    with c1:
        threshold = st.slider("Similarity threshold", 0.10, 0.90, float(cfg.rag_similarity_threshold), 0.01)
    with c2:
        k_tickets = st.slider("Top Resolved Tickets", 1, 10, int(cfg.rag_top_k_tickets))
    with c3:
        k_docs = st.slider("Top Help Doc Chunks", 1, 6, int(cfg.rag_top_k_docs))

    if st.button("Draft Cited Reply", type="primary"):
        import time as _time
        now_s = _time.monotonic()
        last_call = float(st.session_state.get("rag_last_call_ts", 0.0))
        if now_s - last_call < 3.0:
            st.warning("Please wait a couple of seconds between AI requests to respect free-tier rate limits.")
            return
        st.session_state["rag_last_call_ts"] = now_s
        try:
            with st.spinner("Searching knowledge base and resolved tickets..."):
                result = draft_rag_reply(issue_text, threshold=threshold, top_k_tickets=k_tickets, top_k_docs=k_docs)
            st.caption(f"Top similarity: {result.max_similarity:.3f} | Threshold: {result.threshold:.2f} | Status: {result.status}")
            for w in result.warnings:
                st.warning(w)
            if result.status == "not_found":
                st.warning(result.reply)
            elif result.status == "llm_error":
                st.error(result.reply)
            else:
                st.markdown(
                    f'<div class="tr-pill-row" style="margin-bottom:0.6rem;">'
                    f'<span class="tr-pill tr-pill-ok">Provider: {_esc(result.provider_used)}</span>'
                    f'<span class="tr-pill tr-pill-neutral">Model: {_esc(result.model_used)}</span></div>',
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
                    for t in result.cited_tickets:
                        with st.expander(f"T-{t['ticket_id']} (sim={t['similarity']:.3f})"):
                            st.write(f"**Issue:** {t['description']}")
                            st.success(f"Resolution: {t.get('resolution_note') or '-'}")
                with col_d:
                    st.markdown("**Help Document Chunks**")
                    for d in result.cited_docs:
                        with st.expander(f"{d['doc_name']} chunk #{d['chunk_index']} (sim={d['similarity']:.3f})"):
                            st.write(d["chunk_text"])
        except Exception as exc:
            st.error(f"RAG reply failed: {exc}")


def tab_radar() -> None:
    cfg = load_settings()
    _section_header("Incident Radar", "Groups semantically similar tickets arriving inside a configurable time window using real cosine similarity over 384-dim pgvector embeddings.")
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
            st.caption(f"Active synthetic demo batch (`{DEMO_BATCH_TAG}`): {len(demo_ids)} ticket(s) — {', '.join(f'T-{i}' for i in demo_ids)}.")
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
                scan = detect_and_save_incidents(window_minutes=window_mins, min_tickets=min_tickets, similarity_threshold=sim_threshold)
            st.session_state["radar_scan_result"] = scan
        except Exception as exc:
            st.error(f"Radar scan failed: {exc}")

    scan_res = st.session_state.get("radar_scan_result")
    if not scan_res:
        st.info("Click Scan for Incidents to cluster recent tickets, or seed 5 synthetic login tickets first.")
        return

    st.caption(f"Scanned {scan_res['scanned_tickets']} ticket(s) from last {scan_res['window_minutes']} min | Min count: {scan_res['min_tickets']} | Similarity threshold: {scan_res['similarity_threshold']:.2f}")
    incidents = scan_res["incidents"]
    if not incidents:
        st.success("No active incident spikes detected for the current thresholds.")
        return

    st.error(f"Incident Alert: Detected {len(incidents)} active cluster(s) of similar tickets.")
    for idx, inc in enumerate(incidents, start=1):
        demo_pill = '<span class="tr-pill tr-pill-warn">Contains Synthetic Demo Tickets</span>' if inc["contains_demo"] else '<span class="tr-pill tr-pill-danger">Active Spike</span>'
        st.markdown(
            f'<div class="tr-alert-card">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">'
            f'<div style="font-size:1.05rem; font-weight:700; color:#1C1C1B;">Cluster #{idx}: {_esc(inc["title"])}</div>{demo_pill}</div>'
            f'<div style="font-size:0.84rem; color:#434343; margin-top:0.35rem;">'
            f'Affected Tickets: <strong>{inc["ticket_count"]}</strong> &middot; Top Product Area: <strong>{_esc(inc["product_area"])}</strong> &middot; '
            f'Avg Similarity: <strong>{inc["avg_similarity"]:.3f}</strong> &middot; '
            f'Window: <strong>{_esc(_format_ts(inc["first_ticket_at"]))}</strong> to <strong>{_esc(_format_ts(inc["last_ticket_at"]))}</strong></div>'
            f'<div style="font-size:0.88rem; color:#1C1C1B; margin-top:0.45rem;">Representative description: {_esc(inc["summary"])}</div></div>',
            unsafe_allow_html=True,
        )
        with st.expander(f"Inspect {inc['ticket_count']} ticket(s) in Cluster #{idx}"):
            inc_rows = [
                (
                    f"<tr>"
                    f"<td><strong>T-{int(m['ticket_id'])}</strong></td>"
                    f"<td>{_esc(m['subject'])}</td>"
                    f"<td>{_status_pill_html(m['status'])}</td>"
                    f"<td>{_esc(m['priority'])}</td>"
                    f"<td>{_esc(m['product_area'])}</td>"
                    f"<td>{_esc(m['source'])}</td>"
                    f"<td style='text-align:right;'>{m['similarity_score']}</td>"
                    f"<td style='white-space:nowrap;'>{_esc(_format_ts(m['created_at']))}</td>"
                    f"</tr>"
                )
                for m in inc["tickets"]
            ]
            _render_light_table_html(
                ["ID", "Subject", "Status", "Priority", "Product Area", "Source", "Centroid Sim", "Created At"],
                inc_rows,
                max_height=320,
            )


def tab_kb() -> None:
    """In-app Knowledge Base manager: browse, add, and update help docs (auto-chunked & embedded)."""
    _section_header(
        "Knowledge Base Manager",
        "Add or update help documents directly from the app. Each document is split into overlapping chunks, "
        "embedded with FastEmbed (384d), and immediately indexed for RAG and Solve Before Submit.",
    )

    with st.expander("Add or Update Help Document", expanded=True):
        with st.form("kb_upsert_form", clear_on_submit=False):
            c1, c2 = st.columns([1.4, 1.0])
            with c1:
                doc_name = st.text_input("Document Filename *", placeholder="e.g., vpn_setup_guide.md")
                doc_title = st.text_input("Title *", placeholder="e.g., Corporate VPN Setup and Troubleshooting")
            with c2:
                doc_area = st.selectbox("Product Area", PRODUCT_AREAS, index=0)
            doc_content = st.text_area(
                "Markdown Content *",
                height=180,
                placeholder="Write clear troubleshooting steps (40+ characters). Longer docs split automatically into overlapping 180-word chunks...",
            )
            save_kb = st.form_submit_button("Chunk, Embed & Save Document", type="primary", use_container_width=True)

        if save_kb:
            try:
                with st.spinner("Chunking, embedding with FastEmbed, and upserting into Neon kb_chunks..."):
                    res = upsert_kb_document(
                        doc_name=doc_name,
                        title=doc_title,
                        product_area=doc_area,
                        content=doc_content,
                    )
                _invalidate_read_cache()
                st.success(
                    f"Saved `{res['doc_name']}` ({res['words']} words -> {res['chunks']} embedded chunk(s)). "
                    "It is now searchable immediately in RAG Reply and Solve Before Submit."
                )
            except Exception as exc:
                st.error(f"Could not save knowledge document: {exc}")

    st.divider()
    st.markdown("#### Indexed Knowledge Base Documents")
    try:
        docs = _cached_kb_documents()
    except Exception as exc:
        st.error(f"Could not load KB documents: {exc}")
        return

    if not docs:
        st.info("No help documents indexed yet.")
        return

    kb_rows = [
        (
            f"<tr>"
            f"<td><strong>{_esc(d['doc_name'])}</strong></td>"
            f"<td>{_esc(d['title'])}</td>"
            f"<td>{_esc(d['product_area'] or '-')}</td>"
            f"<td style='text-align:right;'>{int(d['chunk_count'])}</td>"
            f"<td style='text-align:right;'>{len((d['content'] or '').split())}</td>"
            f"<td style='white-space:nowrap;'>{_esc(_format_ts(d['updated_at']))}</td>"
            f"</tr>"
        )
        for d in docs
    ]
    _render_light_table_html(["File", "Title", "Area", "Chunks", "Words", "Updated"], kb_rows, max_height=300)

    for d in docs:
        with st.expander(f"Preview: {d['doc_name']} ({int(d['chunk_count'])} chunk(s))"):
            st.markdown(d["content"])


def tab_model_compare() -> None:
    _section_header(
        "Model Comparison Lab",
        "Compare both approaches live on the exact same ticket query: "
        "<strong>Pre-trained Neural Embeddings</strong> vs. <strong>Trained TF-IDF + Logistic Regression</strong>.",
    )
    metrics = get_ml_model_metrics()
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            '<div class="tr-card">'
            '<div class="tr-card-title">Model 1 — Pre-trained Neural (Default)</div>'
            '<div style="font-size:1.05rem;font-weight:700;color:#141413;margin-bottom:0.4rem;">'
            'FastEmbed all-MiniLM-L6-v2 + Neon pgvector</div>'
            '<div style="font-size:0.86rem;color:#44433E;line-height:1.55;">'
            '384-dim dense vectors with HNSW cosine index.<br>'
            'Understands paraphrasing and brand-new phrasing.<br>'
            'Indexes live app tickets and KB docs immediately (no retraining).'
            '</div></div>',
            unsafe_allow_html=True,
        )
    with col_b:
        if metrics:
            strat_pct = metrics["stratified_80_20_accuracy"] * 100
            grp_pct = metrics["unseen_message_group_accuracy"] * 100
            st.markdown(
                f'<div class="tr-card">'
                f'<div class="tr-card-title">Model 2 — Trained on Kaggle 100k</div>'
                f'<div style="font-size:1.05rem;font-weight:700;color:#141413;margin-bottom:0.4rem;">'
                f'TF-IDF + Logistic Regression ({_esc(metrics.get("artifact_size_kb", "-"))} KB)</div>'
                f'<div style="font-size:0.86rem;color:#44433E;line-height:1.55;">'
                f'Trained rows: <strong>{metrics["training_rows"]:,}</strong> '
                f'({metrics["unique_messages"]:,} unique messages, {metrics["num_classes"]} classes).<br>'
                f'Stratified 80/20 accuracy: <strong>{strat_pct:.2f}%</strong> (template-match test).<br>'
                f'Unseen-message accuracy: <strong>{grp_pct:.2f}%</strong> (new-phrasing test).'
                f'</div></div>',
                unsafe_allow_html=True,
            )
            st.caption(metrics.get("note", ""))
        else:
            st.warning("Trained ML bundle not found. Run: `python scripts/train_model.py`")

    st.divider()
    sample_query = st.text_input(
        "Test both models on the same ticket message",
        value="My authenticator app 6-digit code fails after I switched to a new phone",
        key="compare_query_input",
    )
    if st.button("Run Side-by-Side Comparison", type="primary"):
        if not sample_query.strip():
            st.warning("Enter a test message first.")
            return
        left, right = st.columns(2)
        with left:
            st.markdown("#### Model 1: FastEmbed + pgvector")
            try:
                with st.spinner("Querying Neon pgvector..."):
                    vec_hits = search_tickets(sample_query, limit=3, only_with_real_resolution=True)
                if not vec_hits:
                    st.info("No matching vector tickets found.")
                for h in vec_hits:
                    st.markdown(
                        f"**T-{h['ticket_id']}** (`sim={h['similarity']:.3f}`) — {h['subject']}  \n"
                        f"Fix: {h.get('resolution_note') or '-'}"
                    )
            except Exception as exc:
                st.error(f"Vector search failed: {exc}")
        with right:
            st.markdown("#### Model 2: Trained TF-IDF + LogReg")
            if not is_ml_model_available():
                st.warning("Trained model unavailable.")
            else:
                try:
                    pred = predict_issue_type(sample_query, top_k=3)
                    st.markdown(
                        f"**Predicted `issue_type`:** `{pred['label']}` "
                        f"(`{pred['confidence'] * 100:.1f}%` confidence)"
                    )
                    ml_hits = search_tickets_tfidf(sample_query, limit=3)
                    if not ml_hits:
                        st.info("No lexical TF-IDF match above threshold (shows exact-word limit vs neural vectors!).")
                    for h in ml_hits:
                        st.markdown(
                            f"**T-{h['ticket_id']}** (`tfidf={h['similarity']:.3f}`, "
                            f"{h['support_count']:,}x) — {h['subject']}  \n"
                            f"Fix: {h['resolution_note']}"
                        )
                except Exception as exc:
                    st.error(f"Trained ML failed: {exc}")


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _sanitize_url_params()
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
    elif selected_view == "Knowledge Base":
        tab_kb()
    elif selected_view == "Incident Radar":
        tab_radar()
    elif selected_view == "Model Comparison":
        tab_model_compare()


if __name__ == "__main__":
    main()
