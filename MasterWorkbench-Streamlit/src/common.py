from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import streamlit as st


APP_ROOT = Path(__file__).resolve().parents[1]
MASTER_ROOT = APP_ROOT.parent


@dataclass(frozen=True)
class ProjectMaterial:
    name: str
    code: str
    path: Path
    description: str
    accent: str


PROJECTS = (
    ProjectMaterial(
        "ActiveLearn-MD",
        "AL",
        MASTER_ROOT / "ActiveLearn-MD",
        "Operational generic active-learning engine, campaigns and audit.",
        "#0284c7",
    ),
    ProjectMaterial(
        "MolParetoBO Studio",
        "PO",
        MASTER_ROOT / "MolParetoBO-Studio",
        "Pareto portfolio, active-learning history and full Streamlit engine.",
        "#ed7d31",
    ),
    ProjectMaterial(
        "Polys",
        "PS",
        MASTER_ROOT / "Polys_results.zip",
        "Operational contact-network, symbolic-state and trajectory analysis.",
        "#0f766e",
    ),
)


def render_style() -> None:
    st.markdown(
        """
        <style>
        html { font-size:16px; }
        .stApp { background:radial-gradient(circle at top left,rgba(14,165,233,.09),transparent 30rem),linear-gradient(180deg,#f8fafc 0%,#eef2f7 100%); }
        .block-container { max-width:1500px; padding-top:1.25rem; padding-bottom:2.5rem; }
        [data-testid="stSidebar"] { background:#0f172a; }
        [data-testid="stSidebar"] * { color:#e5e7eb; }
        [data-testid="stSidebar"] code { color:#fed7aa; }
        h1,h2,h3 { color:#111827; letter-spacing:0; }
        div[data-testid="stVerticalBlockBorderWrapper"] { border-color:#d7dde8; box-shadow:0 14px 34px rgba(15,23,42,.07); background:rgba(255,255,255,.96); }
        .stButton button,.stDownloadButton button,.stLinkButton a { border-radius:7px; border:1px solid #cbd5e1; background:#fff; color:#0f172a; }
        .stButton button[kind="primary"] { background:#0284c7; border-color:#0284c7; color:#fff; }
        .stButton button:hover,.stDownloadButton button:hover,.stLinkButton a:hover { border-color:#ed7d31; color:#9a3412; }
        .material-row { padding:.68rem .75rem; margin:.42rem 0; border:1px solid rgba(255,255,255,.14); border-radius:8px; background:rgba(255,255,255,.05); }
        .material-row strong { display:block; color:#fff; font-size:.9rem; }
        .material-row small { display:block; margin-top:.15rem; color:#cbd5e1; font-size:.78rem; line-height:1.35; }
        .material-status { display:inline-block; width:.55rem; height:.55rem; margin-right:.45rem; border-radius:50%; background:#22c55e; }
        .material-status.missing { background:#ef4444; }
        #primary-tabs-anchor { display:none; }
        div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] #primary-tabs-anchor)
        > div[data-testid="stTabs"] > div > [role="tablist"] { display:grid; grid-template-columns:repeat(3,minmax(150px,1fr)); gap:4px; padding:5px; margin-bottom:.8rem; border:1px solid #d8e0e5; border-radius:10px; background:#fff; box-shadow:0 5px 18px rgba(10,24,34,.08); }
        div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] #primary-tabs-anchor)
        > div[data-testid="stTabs"] > div > [role="tablist"] > [role="tab"] { min-height:45px; justify-content:center; border-radius:7px; padding:.5rem .65rem; color:#2f190e; font-size:.9rem; font-weight:700; }
        div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] #primary-tabs-anchor)
        > div[data-testid="stTabs"] > div > [role="tablist"] > [role="tab"]:hover { background:#f7eee6; }
        div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] #primary-tabs-anchor)
        > div[data-testid="stTabs"] > div > [role="tablist"] > [role="tab"][aria-selected="true"] { background:#ed7d31; color:#fff; font-weight:800; box-shadow:0 5px 13px rgba(233,125,44,.28); }
        div:is([class*="st-key-activelearn_nav_"],[class*="st-key-pareto_nav_"],[class*="st-key-poly_nav_"]) button { min-height:36px; border:1px solid #d8e0e5; border-radius:6px; padding:.3rem .38rem; background:#fff; color:#2f190e; font-size:.78rem; font-weight:700; line-height:1.12; box-shadow:0 3px 10px rgba(10,24,34,.06); }
        div:is([class*="st-key-activelearn_nav_"],[class*="st-key-pareto_nav_"],[class*="st-key-poly_nav_"]) button[kind="primary"] { background:#ed7d31; border-color:#ed7d31; color:#fff; font-weight:800; box-shadow:0 3px 9px rgba(233,125,44,.24); }
        div:is([class*="st-key-activelearn_nav_"],[class*="st-key-pareto_nav_"],[class*="st-key-poly_nav_"]) button:hover:not(:disabled) { background:#f7eee6; border-color:#ed7d31; color:#9a3412; }
        div:is([class*="st-key-activelearn_nav_"],[class*="st-key-pareto_nav_"],[class*="st-key-poly_nav_"]) button[kind="primary"]:hover:not(:disabled) { background:#d96720; color:#fff; }
        div:is([class*="st-key-activelearn_nav_"],[class*="st-key-pareto_nav_"],[class*="st-key-poly_nav_"]) button:disabled { opacity:.48; background:#d7dde5; border-color:#c3cad4; color:#64748b; cursor:not-allowed; box-shadow:none; }
        .embedded-tool-head { --tool-accent:#ed7d31; display:flex; align-items:center; gap:.9rem; margin:.45rem 0 1rem; padding:1rem 1.05rem; border:1px solid #d8e0e5; border-left:4px solid var(--tool-accent); border-radius:9px; background:#fff; box-shadow:0 7px 20px rgba(10,24,34,.06); }
        .embedded-tool-code { flex:0 0 42px; display:grid; place-items:center; width:42px; height:42px; border-radius:8px; background:var(--tool-accent); color:#fff; font-size:.82rem; font-weight:900; letter-spacing:.04em; }
        .embedded-tool-head small { display:block; color:var(--tool-accent); font-size:.76rem; font-weight:850; letter-spacing:.07em; text-transform:uppercase; }
        .embedded-tool-head h3 { margin:.08rem 0 .15rem; color:#25140b; font-size:1.16rem; }
        .embedded-tool-head p { margin:0; color:#5a6b76; font-size:.9rem; line-height:1.45; }
        .workflow-step { padding:.8rem .9rem; border-left:3px solid #ed7d31; background:#fff7ed; border-radius:0 8px 8px 0; margin:.5rem 0; }
        .workflow-step strong { display:block; color:#7c2d12; }
        .workflow-step span { color:#64748b; font-size:.88rem; }
        .path-chip { display:block; padding:.62rem .75rem; border:1px solid #dbe3ee; border-radius:7px; background:#f8fafc; color:#334155; font-family:ui-monospace,SFMono-Regular,Consolas,monospace; overflow-wrap:anywhere; }
        @media (max-width:900px) { div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] #primary-tabs-anchor) > div[data-testid="stTabs"] > div > [role="tablist"] { grid-template-columns:1fr; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_material_status(project: ProjectMaterial) -> None:
    exists = project.path.exists()
    status_class = "" if exists else " missing"
    status = "available" if exists else "missing"
    st.markdown(
        f"""
        <div class="material-row">
          <strong><span class="material-status{status_class}"></span>{project.name}</strong>
          <small>{status} · {project.description}</small>
        </div>
        """,
        unsafe_allow_html=True,
    )


def tool_intro(project: ProjectMaterial, category: str) -> None:
    st.markdown(
        f"""
        <section class="embedded-tool-head" style="--tool-accent:{project.accent}">
          <div class="embedded-tool-code">{project.code}</div>
          <div><small>{category}</small><h3>{project.name}</h3><p>{project.description}</p></div>
        </section>
        """,
        unsafe_allow_html=True,
    )

