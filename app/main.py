"""Streamlit UI for TicketRaiser — AI-Powered IT Support Ticket Management System.

Visual style: clean light-mode card dashboard (no emojis) inspired by modern
enterprise SaaS dashboards with rounded white surface cards, slate typography,
royal blue accents, and soft semantic status pills.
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
from app.rag import _is_placeholder, draft_rag_reply  # noqa: E402
from app.search import search_tickets  # noqa: E402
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
    /* Global canvas & typography */
    .stApp {
        background-color: #F5F7FA;
        color: #111827;
        font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }

    /* Sidebar surface */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E6EBF1;
    }

    /* Top hero header card */
    .tr-header {
        background: #FFFFFF;
        border: 1px solid #E6EBF1;
        border-radius: 18px;
        padding: 1.25rem 1.6rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .tr-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #111827;
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.2;
    }
    .tr-subtitle {
        font-size: 0.88rem;
        color: #6B7280;
        margin: 0.25rem 0 0 0;
    }
    .tr-pill-row {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
        align-items: center;
    }

    /* Reusable white card */
    .tr-card {
        background: #FFFFFF;
        border: 1px solid #E6EBF1;
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.035);
    }
    .tr-card-title {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #6B7280;
        margin: 0 0 0.45rem 0;
    }
    .tr-card-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #111827;
        margin: 0;
        line-height: 1.2;
    }
    .tr-card-meta {
        font-size: 0.82rem;
        color: #6B7280;
        margin: 0.35rem 0 0 0;
    }

    /* Semantic pills (no emojis) */
    .tr-pill {
        display: inline-block;
        padding: 0.24rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.01em;
        white-space: nowrap;
    }
    .tr-pill-open { background: #EFF6FF; color: #1D4ED8; border: 1px solid #DBEAFE; }
    .tr-pill-progress { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
    .tr-pill-resolved { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
    .tr-pill-closed { background: #F1F5F9; color: #475569; border: 1px solid #E2E8F0; }
    .tr-pill-ok { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
    .tr-pill-warn { background: #FFF7ED; color: #C2410C; border: 1px solid #FED7AA; }
    .tr-pill-neutral { background: #F8FAFC; color: #334155; border: 1px solid #E2E8F0; }

    /* Streamlit KPI metrics as soft rounded cards */
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E6EBF1;
        border-radius: 16px;
        padding: 0.95rem 1.15rem;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.035);
    }
    div[data-testid="stMetricLabel"] p {
        color: #6B7280 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    div[data-testid="stMetricValue"] {
        color: #111827 !important;
        font-weight: 700 !important;
    }

    /* Tabs styled as clean segmented pill strip */
    div[data-baseweb="tab-list"] {
        background: #FFFFFF;
        border: 1px solid #E6EBF1;
        border-radius: 14px;
        padding: 0.3rem;
        gap: 0.25rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        margin-bottom: 1rem;
    }
    button[data-baseweb="tab"] {
        border-radius: 10px !important;
        padding: 0.48rem 1rem !important;
        font-weight: 600 !important;
        font-size: 0.87rem !important;
        color: #4B5563 !important;
        border-bottom: none !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: #2563EB !important;
        color: #FFFFFF !important;
    }
    div[data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Forms & Expanders as crisp rounded cards */
    div[data-testid="stForm"] {
        background: #FFFFFF;
        border: 1px solid #E6EBF1;
        border-radius: 18px;
        padding: 1.35rem 1.45rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.035);
    }
    div[data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid #E6EBF1;
        border-radius: 14px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.025);
        margin-bottom: 0.5rem;
    }

    /* Primary button refinement */
    button[kind="primary"] {
        border-radius: 12px !important;
        font-weight: 600 !important;
        background-color: #2563EB !important;
        border-color: #2563EB !important;
        box-shadow: 0 3px 10px rgba(37, 99, 235, 0.22);
    }
    button[kind="primary"]:hover {
        background-color: #1D4ED8 !important;
        border-color: #1D4ED8 !important;
    }
    button[kind="secondary"] {
        border-radius: 12px !important;
        font-weight: 600 !important;
        border-color: #D1D5DB !important;
        color: #1F2937 !important;
        background-color: #FFFFFF !important;
    }

    /* Inputs */
    input, textarea {
        border-radius: 10px !important;
    }

    /* Sidebar status list */
    .tr-sidebar-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.42rem 0;
        border-bottom: 1px solid #F1F5F9;
        font-size: 0.83rem;
        color: #374151;
    }
    .tr-sidebar-row:last-child {
        border-bottom: none;
    }
    .tr-brand {
        font-size: 1.3rem;
        font-weight: 700;
        color: #111827;
        letter-spacing: -0.02em;
        margin-bottom: 0.1rem;
    }
    .tr-brand-sub {
        font-size: 0.8rem;
        color: #6B7280;
        margin-bottom: 1rem;
    }

    /* Clean section titles */
    .tr-section-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #111827;
        letter-spacing: -0.015em;
        margin: 0.2rem 0 0.15rem 0;
    }
    .tr-section-sub {
        font-size: 0.88rem;
        color: #6B7280;
        margin: 0 0 1rem 0;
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
    cls = cls_map.get(status, "tr-pill-neutral")
    return f'<span class="tr-pill {cls}">{_esc(status)}</span>'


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
                <div class="tr-title">TicketRaiser</div>
                <div class="tr-subtitle">AI-Powered IT Support Management, Vector Search, and Grounded RAG</div>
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
    st.markdown(
        f"""
        <div class="tr-card">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:0.75rem; flex-wrap:wrap;">
                <div style="font-size:1.15rem; font-weight:700; color:#111827;">{_esc(ticket['subject'])}</div>
                {_status_pill_html(ticket['status'])}
            </div>
            <div class="tr-card-meta" style="margin-bottom:0.8rem;">
                Product Area: <strong>{_esc(ticket['product_area'])}</strong> &middot;
                Source: <strong>{_esc(ticket['source'])}</strong>{ext_html}
            </div>
            <div class="tr-card-title">Description</div>
            <div style="color:#1F2937; font-size:0.95rem; line-height:1.55;">{_esc(ticket['description'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if ticket.get("resolution_note"):
        st.markdown(
            f"""
            <div class="tr-card" style="border-left:4px solid #10B981;">
                <div class="tr-card-title" style="color:#047857;">Resolution Note</div>
                <div style="color:#1F2937; font-size:0.95rem; line-height:1.55;">{_esc(ticket['resolution_note'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    m1, m2, m3 = st.columns(3)
    m1.caption(f"Created: {_format_ts(ticket.get('created_at'))}")
    m2.caption(f"Updated: {_format_ts(ticket.get('updated_at'))}")
    m3.caption(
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
        else '<span class="tr-pill tr-pill-neutral">Not Set</span>'
    )

    st.sidebar.markdown(
        f"""
        <div class="tr-brand">TicketRaiser</div>
        <div class="tr-brand-sub">Support Operations Console</div>
        <div class="tr-card" style="padding:0.9rem 1rem;">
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
            <div class="tr-card" style="padding:0.95rem 1rem; margin-top:0.8rem;">
                <div class="tr-card-title">Live Snapshot</div>
                <div class="tr-sidebar-row"><span>Total Tickets</span><strong>{stats['total_tickets']:,}</strong></div>
                <div class="tr-sidebar-row"><span>Next Ticket ID</span><strong>#{stats['next_ticket_id']:,}</strong></div>
                <div class="tr-sidebar-row"><span>Ticket Vectors</span><strong>{stats['total_ticket_vectors']:,}</strong></div>
                <div class="tr-sidebar-row"><span>KB Chunks</span><strong>{stats['total_kb_chunks']:,}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    except DatabaseConfigError as exc:
        st.sidebar.error(str(exc))
    except Exception as exc:
        st.sidebar.warning(f"Stats unavailable: {exc}")


def tab_create() -> None:
    _section_header(
        "Create New Ticket",
        "Assigns the next unique ID from <code>ticket_id_seq</code>, logs creation history, and indexes a vector in pgvector.",
    )

    with st.form("create_ticket_form", clear_on_submit=True):
        col_left, col_right = st.columns([2, 1])
        with col_left:
            subject = st.text_input("Subject *", placeholder="e.g., Unable to sign in with MFA code")
            description = st.text_area(
                "Description *",
                height=150,
                placeholder="Describe the problem, error message, and steps tried...",
            )
        with col_right:
            product_area = st.selectbox("Product Area *", PRODUCT_AREAS, index=0)
            priority = st.selectbox("Priority *", PRIORITIES, index=1)
            assignee = st.text_input("Assignee (optional)", placeholder="Unassigned")
            created_by = st.text_input("Created By", value="support_agent")

        submitted = st.form_submit_button("Create Ticket", type="primary", use_container_width=True)

    if submitted:
        try:
            with st.spinner("Saving ticket and generating FastEmbed vector..."):
                ticket = create_ticket(
                    subject=subject,
                    description=description,
                    product_area=product_area,
                    priority=priority,
                    assignee=assignee or None,
                    changed_by=created_by.strip() or "support_agent",
                )
            st.success(
                f"Created Ticket #{ticket['ticket_id']} "
                f"(status: {ticket['status']}, vectors upserted: {ticket['embedding_chunks']})."
            )
            st.session_state["last_ticket_id"] = str(ticket["ticket_id"])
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
        "Update Ticket",
        "Strict lifecycle: <strong>Open &rarr; In Progress &rarr; Resolved &rarr; Closed</strong>. Every update is logged and refreshes the ticket vector.",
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
    st.markdown(
        f"""
        <div class="tr-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div style="font-size:1.05rem; font-weight:700; color:#111827;">
                    #{ticket['ticket_id']} &mdash; {_esc(ticket['subject'])}
                </div>
                {_status_pill_html(cur_status)}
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
            height=90,
        )
        resolution_note = st.text_area(
            "Resolution Note (used for Resolved / Self-Learning index)",
            value=ticket.get("resolution_note") or "",
            placeholder="Enter the exact fix that solved the issue...",
            height=90,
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
                st.success(
                    f"Updated Ticket #{updated['ticket_id']} -> {updated['status']} "
                    f"({updated['changes_logged']} change(s) logged, "
                    f"{updated['embedding_chunks']} vector chunk(s) refreshed)."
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
                st.info("No matching tickets found for your filters.")
                return

            st.success(f"Found {len(hits)} similar ticket(s).")
            for h in hits:
                with st.expander(
                    f"Ticket #{h['ticket_id']}  |  Similarity: {h['similarity']:.3f}  |  "
                    f"{h['status']}  |  {h['subject']}"
                ):
                    st.markdown(
                        f"**Product Area:** `{h['product_area']}`  |  **Priority:** `{h['priority']}`  |  "
                        f"**Assignee:** `{h['assignee']}`  |  **Source:** `{h['source']}`"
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
        "Retrieves similar Resolved tickets (excluding no-response closes) and overlapping Help Document chunks. Returns <strong>not found</strong> below threshold.",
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
                f"Top similarity: {result.max_similarity:.3f}  |  "
                f"Threshold: {result.threshold:.2f}  |  "
                f"Status: {result.status}"
            )

            for w in result.warnings:
                st.warning(w)

            if result.status == "not_found":
                st.warning(result.reply)
            elif result.status == "llm_error":
                st.error(result.reply)
            else:
                st.success(f"Drafted by {result.provider_used} ({result.model_used})")
                st.markdown(result.reply)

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


def tab_overview() -> None:
    _section_header(
        "Overview & Recent Tickets",
        "Live ticket volume, sequence state, status distribution, and Neon storage footprint.",
    )
    try:
        stats = get_ticket_stats()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Tickets", f"{stats['total_tickets']:,}")
        c2.metric("Highest Ticket ID", f"#{stats['max_ticket_id']:,}")
        c3.metric("Next Created ID", f"#{stats['next_ticket_id']:,}")
        c4.metric("Ticket Vectors", f"{stats['total_ticket_vectors']:,}")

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

        filter_choice = st.selectbox("Filter recent tickets by status", ["All", *STATUS_ORDER], index=0)
        recent = list_recent_tickets(limit=25, status_filter=None if filter_choice == "All" else filter_choice)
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


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    render_sidebar()
    _render_top_banner()

    t_overview, t_create, t_view, t_update, t_search, t_rag = st.tabs(
        [
            "Overview",
            "Create Ticket",
            "View Ticket",
            "Update Ticket",
            "Semantic Search",
            "RAG Reply",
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


if __name__ == "__main__":
    main()
