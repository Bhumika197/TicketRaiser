"""Streamlit UI for TicketRaiser — AI-Powered IT Support Ticket Management System.

Visual theme: inspired by Phenomenon Studio's Tabela Reservation Tracking System —
muted warm-stone canvas (#ECEBE7 / #DAD9D6), high-contrast matte charcoal rail
(#1C1C1B / #434343), crisp flat white cards, sharp saturated lime accents (#C6F135),
and clean geometric grotesque typography. Zero emojis.

Entry point for local runs and Streamlit Community Cloud: app/main.py
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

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
    list_recent_tickets,
    parse_ticket_lookup_id,
    update_ticket,
)

st.set_page_config(
    page_title="TicketRaiser — IT Support Desk",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    /* Tabela warm-stone canvas & typography */
    .stApp {
        background-color: #ECEBE7;
        color: #1C1C1B;
        font-family: "DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 2.5rem;
        max-width: 1260px;
    }

    /* High-contrast matte charcoal sidebar (Tabela control rail) */
    section[data-testid="stSidebar"] {
        background-color: #1C1C1B;
        border-right: 1px solid #2D2D2A;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] {
        color: #C7C6C0 !important;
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
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] button:hover {
        background-color: #C6F135 !important;
        color: #141413 !important;
        border-color: #C6F135 !important;
    }

    /* Top editorial header card with subtle lime underline accent */
    .tr-header {
        background: #FFFFFF;
        border: 1px solid #DAD9D6;
        border-radius: 16px;
        padding: 1.25rem 1.65rem;
        margin-bottom: 1.1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.85rem;
    }
    .tr-title {
        font-family: "Space Grotesk", "DM Sans", sans-serif;
        font-size: 1.85rem;
        font-weight: 500;
        color: #1C1C1B;
        letter-spacing: -0.03em;
        margin: 0;
        line-height: 1.15;
    }
    .tr-title-accent {
        display: inline-block;
        position: relative;
        font-weight: 700;
    }
    .tr-title-accent::after {
        content: "";
        display: block;
        height: 4px;
        width: 100%;
        background: #C6F135;
        border-radius: 999px;
        margin-top: -3px;
    }
    .tr-subtitle {
        font-size: 0.88rem;
        color: #5C5B57;
        margin: 0.35rem 0 0 0;
    }
    .tr-pill-row {
        display: flex;
        gap: 0.45rem;
        flex-wrap: wrap;
        align-items: center;
    }

    /* Architectural white cards with hairline stone borders */
    .tr-card {
        background: #FFFFFF;
        border: 1px solid #DAD9D6;
        border-radius: 14px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 0.85rem;
    }
    .tr-side-card {
        background: #252523;
        border: 1px solid #353532;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.8rem;
    }
    .tr-side-card .tr-card-title {
        color: #9A9993;
    }
    .tr-alert-card {
        background: #FFFFFF;
        border: 1px solid #434343;
        border-left: 5px solid #C6F135;
        border-radius: 14px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 0.85rem;
    }
    .tr-card-title {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #6E6D69;
        margin: 0 0 0.45rem 0;
    }
    .tr-card-value {
        font-family: "Space Grotesk", "DM Sans", sans-serif;
        font-size: 1.65rem;
        font-weight: 600;
        color: #1C1C1B;
        margin: 0;
        line-height: 1.15;
    }
    .tr-card-meta {
        font-size: 0.82rem;
        color: #6E6D69;
        margin: 0.35rem 0 0 0;
    }

    /* Tabela high-contrast semantic pills (zero emojis) */
    .tr-pill {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.72rem;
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

    /* KPI metric cards */
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #DAD9D6;
        border-radius: 14px;
        padding: 0.95rem 1.15rem;
    }
    div[data-testid="stMetricLabel"] p {
        color: #6E6D69 !important;
        font-size: 0.72rem !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.07em;
    }
    div[data-testid="stMetricValue"] {
        font-family: "Space Grotesk", "DM Sans", sans-serif !important;
        color: #1C1C1B !important;
        font-weight: 600 !important;
    }

    /* Segmented charcoal + lime navigation tabs */
    div[data-baseweb="tab-list"] {
        background: #1C1C1B;
        border: 1px solid #1C1C1B;
        border-radius: 12px;
        padding: 0.3rem;
        gap: 0.25rem;
        margin-bottom: 1.1rem;
        flex-wrap: wrap;
    }
    button[data-baseweb="tab"] {
        border-radius: 8px !important;
        padding: 0.48rem 0.95rem !important;
        font-weight: 600 !important;
        font-size: 0.83rem !important;
        color: #C7C6C0 !important;
        border-bottom: none !important;
        letter-spacing: 0.01em;
    }
    button[data-baseweb="tab"]:hover {
        color: #FFFFFF !important;
        background: #2C2C29 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: #C6F135 !important;
        color: #141413 !important;
        font-weight: 700 !important;
    }
    div[data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Forms & Expanders */
    div[data-testid="stForm"] {
        background: #FFFFFF;
        border: 1px solid #DAD9D6;
        border-radius: 14px;
        padding: 1.3rem 1.4rem;
    }
    div[data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid #DAD9D6;
        border-radius: 12px;
        margin-bottom: 0.5rem;
    }

    /* Primary & secondary buttons */
    button[kind="primary"] {
        border-radius: 10px !important;
        font-weight: 700 !important;
        background-color: #C6F135 !important;
        color: #141413 !important;
        border: 1px solid #A8D219 !important;
    }
    button[kind="primary"]:hover {
        background-color: #1C1C1B !important;
        color: #C6F135 !important;
        border-color: #1C1C1B !important;
    }
    button[kind="secondary"] {
        border-radius: 10px !important;
        font-weight: 600 !important;
        border: 1px solid #434343 !important;
        color: #1C1C1B !important;
        background-color: #FFFFFF !important;
    }
    button[kind="secondary"]:hover {
        background-color: #1C1C1B !important;
        color: #FFFFFF !important;
    }

    /* Sidebar rows & branding */
    .tr-sidebar-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.42rem 0;
        border-bottom: 1px solid #32322F;
        font-size: 0.81rem;
        color: #D7D6D1;
    }
    .tr-sidebar-row strong {
        color: #FFFFFF !important;
    }
    .tr-sidebar-row:last-child { border-bottom: none; }
    .tr-brand {
        font-family: "Space Grotesk", "DM Sans", sans-serif;
        font-size: 1.45rem;
        font-weight: 700;
        color: #FFFFFF !important;
        letter-spacing: -0.025em;
        margin-bottom: 0.1rem;
    }
    .tr-brand-dot {
        color: #C6F135 !important;
    }
    .tr-brand-sub {
        font-size: 0.78rem;
        color: #9A9993 !important;
        margin-bottom: 1.1rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    /* Editorial section headers */
    .tr-section-title {
        font-family: "Space Grotesk", "DM Sans", sans-serif;
        font-size: 1.38rem;
        font-weight: 500;
        color: #1C1C1B;
        letter-spacing: -0.02em;
        margin: 0.2rem 0 0.15rem 0;
    }
    .tr-section-sub {
        font-size: 0.87rem;
        color: #5C5B57;
        margin: 0 0 1rem 0;
    }

    /* Crisp table container */
    div[data-testid="stDataFrame"] {
        border: 1px solid #DAD9D6;
        border-radius: 12px;
        overflow: hidden;
    }

    /* Subtle divider */
    hr {
        border-color: #DAD9D6 !important;
    }
</style>
"""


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


def _render_top_banner() -> None:
    cfg = load_settings()
    db_pill = (
        '<span class="tr-pill tr-pill-ok">Neon DB: Connected</span>'
        if cfg.has_valid_database_url()
        else '<span class="tr-pill tr-pill-warn">Neon DB: Missing URL</span>'
    )
    primary_key = cfg.gemini_api_key if cfg.llm_provider == "gemini" else cfg.groq_api_key
    llm_pill = (
        f'<span class="tr-pill tr-pill-ok">LLM ({_esc(cfg.llm_provider.title())}): Ready</span>'
        if not _is_placeholder(primary_key)
        else f'<span class="tr-pill tr-pill-warn">LLM ({_esc(cfg.llm_provider.title())}): Key Missing</span>'
    )
    emb_pill = f'<span class="tr-pill tr-pill-neutral">Vectors: {_esc(cfg.embedding_dim)}d ONNX</span>'

    st.markdown(
        f"""
        <div class="tr-header">
            <div>
                <div class="tr-title"><span class="tr-title-accent">TicketRaiser</span> Operations</div>
                <div class="tr-subtitle">AI-Powered IT Support Tracking, Incident Radar, and Grounded RAG</div>
            </div>
            <div class="tr-pill-row">
                {db_pill}
                {llm_pill}
                {emb_pill}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_ticket_card(ticket: dict) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ticket ID", f"#{ticket['ticket_id']}")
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
                <div style="font-size:1.15rem; font-weight:700; color:#111827;">{_esc(ticket['subject'])}</div>
                <div style="display:flex; gap:0.4rem; flex-wrap:wrap;">
                    {_status_pill_html(ticket['status'])}
                    {source_pill}
                    {sl_pill}
                </div>
            </div>
            <div class="tr-card-meta" style="margin-bottom:0.8rem;">
                Product Area: <strong>{_esc(ticket['product_area'])}</strong> &middot;
                Issue Type: <strong>{_esc(ticket.get('issue_type') or '-')}</strong>{ext_html}
            </div>
            <div class="tr-card-title">Description</div>
            <div style="color:#1F2937; font-size:0.95rem; line-height:1.55;">{_esc(ticket['description'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if ticket.get("resolution_note"):
        meaningful = is_meaningful_resolution(ticket["resolution_note"])
        border_col = "#10B981" if meaningful else "#F59E0B"
        label = (
            "Resolution Note (Verified for Self-Learning)"
            if (ticket["status"] == "Resolved" and meaningful)
            else "Resolution Note (Not indexed as verified solution)"
        )
        st.markdown(
            f"""
            <div class="tr-card" style="border-left:4px solid {border_col};">
                <div class="tr-card-title" style="color:{border_col};">{_esc(label)}</div>
                <div style="color:#1F2937; font-size:0.95rem; line-height:1.55;">{_esc(ticket['resolution_note'])}</div>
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
                <div style="font-size:0.92rem; color:#111827;">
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


def render_sidebar() -> None:
    cfg = load_settings()
    primary_key = cfg.gemini_api_key if cfg.llm_provider == "gemini" else cfg.groq_api_key
    fallback_key = cfg.groq_api_key if cfg.llm_fallback_provider == "groq" else cfg.gemini_api_key

    db_badge = (
        '<span class="tr-pill tr-pill-ok">Connected</span>'
        if cfg.has_valid_database_url()
        else '<span class="tr-pill tr-pill-warn">Missing</span>'
    )
    prim_badge = (
        '<span class="tr-pill tr-pill-ok">Ready</span>'
        if not _is_placeholder(primary_key)
        else '<span class="tr-pill tr-pill-warn">Not Set</span>'
    )
    fb_badge = (
        '<span class="tr-pill tr-pill-ok">Ready</span>'
        if not _is_placeholder(fallback_key)
        else '<span class="tr-pill tr-pill-neutral">Optional</span>'
    )

    st.sidebar.markdown(
        f"""
        <div class="tr-brand">TicketRaiser<span class="tr-brand-dot">.</span></div>
        <div class="tr-brand-sub">Support Control Rail</div>
        <div class="tr-side-card">
            <div class="tr-card-title">System Status</div>
            <div class="tr-sidebar-row"><span>Neon PostgreSQL</span>{db_badge}</div>
            <div class="tr-sidebar-row"><span>Primary ({_esc(cfg.llm_provider)})</span>{prim_badge}</div>
            <div class="tr-sidebar-row"><span>Fallback ({_esc(cfg.llm_fallback_provider)})</span>{fb_badge}</div>
            <div class="tr-sidebar-row"><span>Embedding Dim</span><strong>{_esc(cfg.embedding_dim)}d</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.caption("Lifecycle: Open -> In Progress -> Resolved -> Closed")
    st.sidebar.caption(f"Model: `{cfg.embedding_model}`")

    if st.sidebar.button("Refresh Live Stats", use_container_width=True):
        st.rerun()

    try:
        stats = get_ticket_stats()
        st.sidebar.markdown(
            f"""
            <div class="tr-side-card" style="margin-top:0.75rem;">
                <div class="tr-card-title">Live Snapshot</div>
                <div class="tr-sidebar-row"><span>Total Tickets</span><strong>{stats['total_tickets']:,}</strong></div>
                <div class="tr-sidebar-row"><span>Next Ticket ID</span><strong>#{stats['next_ticket_id']:,}</strong></div>
                <div class="tr-sidebar-row"><span>Ticket Vectors</span><strong>{stats['total_ticket_vectors']:,}</strong></div>
                <div class="tr-sidebar-row"><span>KB Chunks</span><strong>{stats['total_kb_chunks']:,}</strong></div>
                <div class="tr-sidebar-row"><span>Self-Learned</span><strong>{stats['self_learned_vectors']:,}</strong></div>
                <div class="tr-sidebar-row"><span>Demo Tickets</span><strong>{stats['demo_tickets']:,}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    except DatabaseConfigError as exc:
        st.sidebar.error(str(exc))
    except Exception as exc:
        st.sidebar.warning(f"Stats unavailable: {exc}")


def tab_overview() -> None:
    _section_header(
        "Overview Dashboard",
        "Live metrics, distributions, filters, and storage breakdown pulled directly from Neon PostgreSQL.",
    )
    try:
        stats = get_ticket_stats()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Tickets", f"{stats['total_tickets']:,}")
        c2.metric("Highest Ticket ID", f"#{stats['max_ticket_id']:,}")
        c3.metric("Next Created ID", f"#{stats['next_ticket_id']:,}")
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

        st.divider()
        st.markdown("#### Recent Tickets")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            filter_status = st.selectbox("Status", ["All", *STATUS_ORDER], index=0, key="ov_status")
        with f2:
            filter_priority = st.selectbox("Priority", ["All", *PRIORITIES], index=0, key="ov_priority")
        with f3:
            area_options = ["All", *sorted(stats["by_area"].keys())] if stats["by_area"] else ["All", *PRODUCT_AREAS]
            filter_area = st.selectbox("Product Area", area_options, index=0, key="ov_area")
        with f4:
            filter_source = st.selectbox("Source", ["All", "app", "kaggle", "demo"], index=0, key="ov_source")

        recent = list_recent_tickets(
            limit=30,
            status_filter=None if filter_status == "All" else filter_status,
            priority_filter=None if filter_priority == "All" else filter_priority,
            product_area_filter=None if filter_area == "All" else filter_area,
            source_filter=None if filter_source == "All" else filter_source,
        )
        if recent:
            df = pd.DataFrame(
                [
                    {
                        "ID": r["ticket_id"],
                        "External ID": r["external_id"] or "-",
                        "Subject": r["subject"],
                        "Product Area": r["product_area"],
                        "Priority": r["priority"],
                        "Status": r["status"],
                        "Assignee": r["assignee"],
                        "Source": r["source"],
                        "Updated At": _format_ts(r["updated_at"]),
                    }
                    for r in recent
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No tickets match the selected filters.")

        with st.expander("Neon Database Storage Report"):
            report = get_db_size_report()
            st.write(
                f"**Total DB Size:** {report['summary']['total_pretty']} "
                f"({report['summary']['total_bytes'] / (1024**2):.2f} MB / 1024 MB free limit)"
            )
            st.dataframe(pd.DataFrame(report["tables"]), use_container_width=True, hide_index=True)
    except DatabaseConfigError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Could not load overview: {exc}")


def tab_create() -> None:
    _section_header(
        "Create New Ticket",
        "Check for existing fixes before submitting (Solve Before Submit), or create a new sequence-backed ticket indexed into pgvector.",
    )

    col_left, col_right = st.columns([2, 1])
    with col_left:
        subject = st.text_input(
            "Subject *",
            placeholder="e.g., Unable to sign in with MFA verification code",
            key="create_subject_input",
        )
        description = st.text_area(
            "Description *",
            height=140,
            placeholder="Describe the issue, error message, and steps already tried...",
            key="create_desc_input",
        )
    with col_right:
        product_area = st.selectbox("Product Area *", PRODUCT_AREAS, index=0, key="create_area_input")
        priority = st.selectbox("Priority *", PRIORITIES, index=1, key="create_priority_input")
        assignee = st.text_input("Assignee (optional)", placeholder="Unassigned", key="create_assignee_input")
        created_by = st.text_input("Created By", value="support_agent", key="create_by_input")

    # Triggered Solve Before Submit (never fires on every keystroke, never auto-creates a ticket)
    btn_check, btn_submit = st.columns([1, 1])
    with btn_check:
        check_solutions = st.button("Check Similar Solutions Before Submit", use_container_width=True)
    with btn_submit:
        submit_ticket = st.button("Create Ticket", type="primary", use_container_width=True)

    if check_solutions:
        try:
            with st.spinner("Searching Neon vectors for similar resolved tickets and help docs..."):
                sbs = find_solve_before_submit_suggestions(subject, description)
            st.session_state["sbs_result"] = sbs
        except DatabaseConfigError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Could not check similar solutions: {exc}")

    sbs_res = st.session_state.get("sbs_result")
    if sbs_res:
        st.markdown(
            """
            <div class="tr-card" style="border-left:4px solid #C6F135;">
                <div class="tr-card-title" style="color:#434343;">Solve Before Submit Suggestions</div>
                <div style="font-size:0.86rem; color:#5C5B57;">
                    Suggestions below are retrieved by semantic similarity as evidence-backed hints, not guaranteed fixes.
                    You can still click <strong>Create Ticket</strong> if none of these solve the issue.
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
                with st.expander(f"Ticket #{t['ticket_id']} | sim={t['similarity']:.3f}"):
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
            st.warning(
                "This exact ticket was just submitted. Change the text before submitting again "
                "to prevent accidental duplicates."
            )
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
                st.session_state.pop("sbs_result", None)
                st.success(
                    f"Created Ticket #{ticket['ticket_id']} "
                    f"(status: {ticket['status']}, vectors upserted: {ticket['embedding_chunks']})."
                )
                st.info("Switch to View Ticket or Update Ticket to inspect or advance this ticket.")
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
                st.warning(f"No ticket found with ID #{tid}.")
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
        "Tickets resolved with meaningful resolution notes are immediately indexed to improve Semantic Search, Solve Before Submit, and RAG replies.",
    )

    st.markdown(
        """
        <div class="tr-card" style="border-left:4px solid #10B981; padding:0.85rem 1.15rem;">
            <div class="tr-card-title" style="color:#047857; margin-bottom:0.2rem;">Self-Learning Knowledge Base</div>
            <div style="font-size:0.85rem; color:#374151;">
                When you move a ticket to <strong>Resolved</strong>, enter a concrete resolution note
                (at least 15 characters and 3 words — placeholders like "ok" or "fixed" are rejected).
                The vector record is updated in place (no duplicate vectors) while preserving full audit history.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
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

    try:
        ticket = get_ticket(int(loaded_id))
    except Exception as exc:
        st.error(f"Could not load ticket #{loaded_id}: {exc}")
        return

    if not ticket:
        st.warning(f"Ticket #{loaded_id} not found.")
        return

    cur_status = ticket["status"]
    allowed_next = NEXT_ALLOWED_STATUS[cur_status]
    sl_badge = (
        '<span class="tr-pill tr-pill-ok">RAG Verified Solution</span>'
        if ticket.get("has_verified_solution")
        else '<span class="tr-pill tr-pill-neutral">Not Yet Verified Solution</span>'
    )
    st.markdown(
        f"""
        <div class="tr-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div style="font-size:1.05rem; font-weight:700; color:#111827;">
                    #{ticket['ticket_id']} &mdash; {_esc(ticket['subject'])}
                </div>
                <div style="display:flex; gap:0.4rem;">{_status_pill_html(cur_status)} {sl_badge}</div>
            </div>
            <div class="tr-card-meta">
                Next Allowed: <strong>{_esc(allowed_next or 'None (terminal)')}</strong> &middot;
                Assignee: <strong>{_esc(ticket['assignee'])}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    allow_test_invalid = st.checkbox(
        "Show all statuses (to test invalid-jump blocking)",
        value=False,
        help="Backend validation always blocks invalid jumps even when shown in this dropdown.",
    )
    status_options = list(STATUS_ORDER) if allow_test_invalid else [cur_status] + ([allowed_next] if allowed_next else [])

    with st.form("update_ticket_form"):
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
            height=85,
        )
        resolution_note = st.text_area(
            "Resolution Note (required when moving to Resolved — indexed for Self-Learning)",
            value=ticket.get("resolution_note") or "",
            placeholder="Describe the concrete fix (e.g., Rotated expired SAML certificate in IdP and Admin Console SSO settings)...",
            height=95,
        )
        changed_by = st.text_input("Updated By", value="support_agent")
        save = st.form_submit_button("Save Update and Refresh Vector", type="primary", use_container_width=True)

    if save:
        try:
            with st.spinner("Updating ticket, logging history, and refreshing embedding..."):
                updated = update_ticket(
                    int(loaded_id),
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
                rag_status = (
                    "Indexed into RAG & Solve Before Submit as a verified solution."
                    if updated.get("has_verified_solution")
                    else "Vector metadata refreshed."
                )
                st.success(
                    f"Updated Ticket #{updated['ticket_id']} -> {updated['status']} "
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
                st.info("No matching tickets found for your query and filters. Try broadening your filters.")
                return

            st.success(f"Found {len(hits)} similar ticket(s).")
            for h in hits:
                with st.expander(
                    f"Ticket #{h['ticket_id']} | Similarity: {h['similarity']:.3f} | "
                    f"{h['status']} | {h['subject']}"
                ):
                    st.markdown(
                        f"**Product Area:** `{h['product_area']}` | **Priority:** `{h['priority']}` | "
                        f"**Assignee:** `{h['assignee']}` | **Source:** `{h['source']}`"
                    )
                    st.write(h["description"])
                    if h.get("resolution_note"):
                        st.success(f"Resolution: {h['resolution_note']}")
        except DatabaseConfigError as exc:
            st.error(str(exc))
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
        threshold = st.slider(
            "Similarity threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(cfg.rag_similarity_threshold),
            step=0.01,
        )
    with c2:
        k_tickets = st.slider("Top Resolved Tickets", min_value=1, max_value=10, value=int(cfg.rag_top_k_tickets))
    with c3:
        k_docs = st.slider("Top Help Doc Chunks", min_value=1, max_value=6, value=int(cfg.rag_top_k_docs))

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
                f"Top similarity: {result.max_similarity:.3f} | "
                f"Threshold: {result.threshold:.2f} | "
                f"Status: {result.status}"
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
                        with st.expander(f"Ticket #{t['ticket_id']} (sim={t['similarity']:.3f})"):
                            st.write(f"**Issue:** {t['description']}")
                            st.success(f"Resolution: {t.get('resolution_note') or '-'}")
                with col_d:
                    st.markdown("**Help Document Chunks**")
                    if not result.cited_docs:
                        st.caption("None met the similarity threshold.")
                    for d in result.cited_docs:
                        with st.expander(f"{d['doc_name']} chunk #{d['chunk_index']} (sim={d['similarity']:.3f})"):
                            st.write(d["chunk_text"])
        except DatabaseConfigError as exc:
            st.error(str(exc))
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
        window_mins = st.slider(
            "Time window (minutes)",
            min_value=15,
            max_value=1440,
            value=int(cfg.radar_window_minutes),
            step=15,
        )
    with c2:
        min_tickets = st.slider(
            "Minimum ticket count",
            min_value=2,
            max_value=10,
            value=int(cfg.radar_min_tickets),
        )
    with c3:
        sim_threshold = st.slider(
            "Similarity threshold",
            min_value=0.40,
            max_value=0.95,
            value=float(cfg.radar_similarity_threshold),
            step=0.01,
        )

    b1, b2, b3 = st.columns([1.2, 1.3, 1.3])
    with b1:
        scan_clicked = st.button("Scan for Incidents", type="primary", use_container_width=True)
    with b2:
        demo_clicked = st.button("Seed 5 Synthetic Login Tickets", use_container_width=True)
    with b3:
        cleanup_clicked = st.button("Remove Synthetic Demo Tickets", use_container_width=True)

    # Show current demo batch status honestly
    try:
        demo_ids = get_existing_demo_ticket_ids(DEMO_BATCH_TAG)
        if demo_ids:
            st.caption(
                f"Active synthetic demo batch (`{DEMO_BATCH_TAG}`): {len(demo_ids)} ticket(s) — "
                f"{', '.join(f'#{i}' for i in demo_ids)}. Re-clicking seed will NOT insert duplicates."
            )
    except Exception:
        pass

    if demo_clicked:
        try:
            with st.spinner("Creating 5 synthetic login demo tickets in Neon (idempotent)..."):
                res = seed_login_demo_tickets()
            if res["created"]:
                st.success(res["message"])
            else:
                st.info(res["message"])
            st.rerun()
        except Exception as exc:
            st.error(f"Could not seed demo tickets: {exc}")

    if cleanup_clicked:
        try:
            with st.spinner("Removing synthetic demo batch only (real tickets untouched)..."):
                res = cleanup_login_demo_tickets()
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
        except DatabaseConfigError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Radar scan failed: {exc}")

    scan_res = st.session_state.get("radar_scan_result")
    if not scan_res:
        st.info(
            "Click Scan for Incidents to cluster recent tickets. To test live, click "
            "Seed 5 Synthetic Login Tickets and then click Scan for Incidents."
        )
        return

    st.caption(
        f"Scanned {scan_res['scanned_tickets']} ticket(s) from the last {scan_res['window_minutes']} minute(s) "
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
                    <div style="font-size:1.08rem; font-weight:700; color:#1C1C1B;">
                        Cluster #{idx}: {_esc(inc['title'])}
                    </div>
                    {demo_pill}
                </div>
                <div style="font-size:0.85rem; color:#434343; margin-top:0.35rem;">
                    Affected Tickets: <strong>{inc['ticket_count']}</strong> &middot;
                    Top Product Area: <strong>{_esc(inc['product_area'])}</strong> &middot;
                    Avg Similarity: <strong>{inc['avg_similarity']:.3f}</strong> &middot;
                    Window: <strong>{_esc(_format_ts(inc['first_ticket_at']))}</strong> to
                    <strong>{_esc(_format_ts(inc['last_ticket_at']))}</strong>
                </div>
                <div style="font-size:0.9rem; color:#1C1C1B; margin-top:0.5rem;">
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
                        "ID": m["ticket_id"],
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
            for m in inc["tickets"]:
                st.caption(f"#{m['ticket_id']}: {m['description']}")


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    render_sidebar()
    _render_top_banner()

    t_overview, t_create, t_view, t_update, t_search, t_rag, t_radar = st.tabs(
        [
            "Overview",
            "Create Ticket",
            "View Ticket",
            "Update Ticket",
            "Semantic Search",
            "RAG Reply",
            "Incident Radar",
        ]
    )
    with t_overview:
        tab_overview()
    with t_create:
        tab_create()
    with t_view:
        tab_view()
    with t_update:
        tab_update()
    with t_search:
        tab_search()
    with t_rag:
        tab_rag()
    with t_radar:
        tab_radar()


if __name__ == "__main__":
    main()
