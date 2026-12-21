import base64
from html import escape
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
MINT = "#a9f577"
TEAL = "#69daca"
MUTED = "#a9c5bb"

MARK = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" fill="none">
<path d="M9 34C15 29 21 21 30 7M16 27C7 27 5 22 5 17c7 0 11 4 11 10Zm4-5C14 18 13 13 16 7c5 3 7 9 4 15Zm4-5C24 10 30 5 36 4c-1 7-5 12-12 13Zm-3 7c4-6 11-7 16-5-3 6-10 8-16 5Z"
stroke="#b5fb83" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""


@st.cache_data(show_spinner=False)
def load_results():
    return json.loads((ROOT / "data/research_results.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _background(name):
    directory = next(path for path in ROOT.iterdir() if path.is_dir() and path.name.lower().replace("-", "").replace(" ", "") == "uireference")
    asset = next(path for path in directory.iterdir() if path.stem.lower() == name and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    with Image.open(asset) as image:
        image.thumbnail((1600, 1000))
        buffer = BytesIO()
        image.convert("RGB").save(buffer, "WEBP", quality=88)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def apply_theme(page):
    css = (ROOT / "assets/ricenet.css").read_text(encoding="utf-8")
    css = css.replace("__BOTANICAL_BACKGROUND__", _background("homepage_background"))
    if page in {"Home", "AI Scanner"}:
        studio = (ROOT / "assets/studio.css").read_text(encoding="utf-8")
        background = "scanner_background" if page == "AI Scanner" else "homepage_background"
        css += studio.replace("__STUDIO_BACKGROUND__", _background(background))
    st.html(f"<style>{css}</style>")


def navigation(pages):
    logo = base64.b64encode(MARK.encode()).decode("ascii")
    with st.container(key="ricenet_nav"):
        brand, *links, launch = st.columns([3.7, .8, 1.15, 1.25, .9, 1.62], vertical_alignment="center")
        brand.html(
            f'<div class="brand"><span><img alt="" src="data:image/svg+xml;base64,{logo}"></span>'
            '<strong>RiceNet</strong></div>'
        )
        for column, page in zip(links, pages):
            column.page_link(page, width="stretch")
        with launch:
            with st.container(key="nav_launch"):
                st.page_link(pages[1], label="Launch Scanner ↗", width="stretch")


def hero(label, title, description):
    st.html(
        f'<header class="ricenet-hero"><p class="eyebrow">{escape(label)}</p>'
        f'<h1>{title}</h1><p class="hero-copy">{escape(description)}</p></header>'
    )


def metrics(items):
    cards = [
        f'<div class="number-card"><span>{escape(label)}</span>'
        f'<strong>{escape(value)}</strong><small>{escape(detail)}</small></div>'
        for label, value, detail in items
    ]
    st.html(f'<div class="number-grid">{"".join(cards)}</div>')


def panel(title, description=None):
    st.subheader(title, anchor=False)
    if description:
        st.caption(description)


def provenance(filename, cells):
    st.caption(f"Source · {filename} · {cells}")


def plot(figure, *, height=330, key):
    figure.update_layout(
        height=height,
        margin=dict(l=6, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=MUTED, size=13),
        legend=dict(orientation="h", x=0, y=1.12, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#15382f", font_color="#f0fbf3"),
        xaxis=dict(gridcolor="rgba(158,214,194,.13)", zeroline=False, automargin=True),
        yaxis=dict(gridcolor="rgba(158,214,194,.13)", zeroline=False, automargin=True),
    )
    st.plotly_chart(
        figure,
        key=key,
        theme=None,
        width="stretch",
        config={"displayModeBar": False, "scrollZoom": False},
    )
