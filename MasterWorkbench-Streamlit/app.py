from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

from src.activelearn_page import render_activelearn
from src.common import PROJECTS, render_material_status, render_style
from src.pareto_page import render_pareto
from src.polys_page import render_polys


APP_VERSION = "0.5.0"

st.set_page_config(
    page_title=f"MasterWorkbench v{APP_VERSION}",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

render_style()


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            f"## MasterWorkbench <sub style='font-size:.55em;color:#f59e0b'>v{APP_VERSION}</sub>",
            unsafe_allow_html=True,
        )
        st.caption("Active learning and molecular-analysis workspace")
        st.divider()
        st.markdown("### Material status")
        for project in PROJECTS:
            render_material_status(project)
        st.divider()
        st.markdown("### Operational status")
        st.caption(
            "ActiveLearn runs the experimental-design workflow. Pareto runs the notebook-aligned "
            "molecular optimization workflow. Polys runs contact-network and symbolic-state analysis."
        )
        st.divider()
        st.caption("Research outputs require scientific review and experimental validation.")


def render_hero() -> None:
    components.html(
        """
        <section class="hero-shell" aria-label="MasterWorkbench header">
          <div class="hero-copy">
            <small>Scientific project integration</small>
            <h1>MasterWorkbench <sub>v0.5.0</sub></h1>
            <p>One local workspace for active-learning design, Pareto-guided molecular optimization and Polys trajectory analysis.</p>
          </div>
          <div class="science-mark" aria-hidden="true">
            <svg viewBox="0 0 360 190" role="img">
              <g stroke="#ed7d31" stroke-width="2" opacity=".55">
                <line x1="38" y1="112" x2="102" y2="56"/><line x1="102" y1="56" x2="168" y2="92"/>
                <line x1="168" y1="92" x2="235" y2="43"/><line x1="168" y1="92" x2="228" y2="151"/>
                <line x1="228" y1="151" x2="311" y2="111"/><line x1="235" y1="43" x2="311" y2="111"/>
              </g>
              <g fill="#ffffff" stroke="#ed7d31" stroke-width="3">
                <circle cx="38" cy="112" r="13"/><circle cx="102" cy="56" r="16"/>
                <circle cx="168" cy="92" r="20"/><circle cx="235" cy="43" r="12"/>
                <circle cx="228" cy="151" r="15"/><circle cx="311" cy="111" r="18"/>
              </g>
              <g fill="#0f172a" font-family="Segoe UI, sans-serif" font-size="11" font-weight="700" text-anchor="middle">
                <text x="38" y="116">AL</text><text x="102" y="60">RF</text><text x="168" y="96">MW</text>
                <text x="235" y="47">P</text><text x="228" y="155">MD</text><text x="311" y="115">PS</text>
              </g>
            </svg>
          </div>
        </section>
        <style>
          * { box-sizing:border-box; }
          html,body { margin:0; background:transparent; font-family:"Segoe UI Variable",Aptos,Inter,Arial,sans-serif; }
          .hero-shell { position:relative; min-height:205px; overflow:hidden; display:grid;
            grid-template-columns:minmax(0,1fr) minmax(300px,38%); align-items:center;
            border:1px solid #d8e0e5; border-top:5px solid #ed7d31; border-radius:10px;
            padding:25px 28px; background:linear-gradient(125deg,rgba(255,255,255,.98),rgba(247,238,230,.78));
            box-shadow:0 11px 27px rgba(10,24,34,.09); }
          .hero-copy { position:relative; z-index:2; max-width:790px; }
          small { display:block; color:#d96720; text-transform:uppercase; font-size:.78rem; font-weight:850; letter-spacing:.09em; margin-bottom:8px; }
          h1 { margin:0; color:#0a1822; font-size:clamp(2rem,4.4vw,3.4rem); line-height:1; letter-spacing:-.045em; }
          h1 sub { color:#d96720; font-size:.25em; font-weight:800; letter-spacing:.02em; vertical-align:sub; }
          p { margin:13px 0 0; max-width:760px; color:#5a6b76; font-size:1rem; line-height:1.55; }
          .science-mark { height:185px; display:grid; place-items:center; }
          .science-mark svg { width:100%; height:100%; filter:drop-shadow(0 10px 24px rgba(217,103,32,.12)); }
          @media (max-width:760px) { .hero-shell { grid-template-columns:1fr; min-height:230px; padding:21px; }
            .science-mark { position:absolute; right:-45px; top:12px; width:48%; opacity:.38; }
            .hero-copy { padding-right:12%; } }
        </style>
        """,
        height=225,
        scrolling=False,
    )


render_sidebar()
render_hero()
st.markdown('<div id="primary-tabs-anchor"></div>', unsafe_allow_html=True)
activelearn_tab, pareto_tab, polys_tab = st.tabs(
    ["ActiveLearn", "Pareto", "Polys"]
)

with activelearn_tab:
    render_activelearn()

with pareto_tab:
    render_pareto()

with polys_tab:
    render_polys()

