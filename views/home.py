from html import escape

import streamlit as st

from views.shared import hero


def render(data, scanner_page, research_page):
    classes = data["dataset"]["classes"]
    details = [
        (f"{sum(row['total'] for row in classes):,}", "Cleaned dataset images", "dataset"),
        (f"{data['test']['accuracy']:.2%}", "Held-out test accuracy", "accuracy"),
        (data["model"]["architecture"], "Optimized architecture", "model"),
        ("Grad-CAM", f"Explainable AI · {len(classes)} supported classes", "explain"),
    ]
    with st.container(key="home_stage"):
        copy, facts = st.columns([1.18, 1], gap="large", vertical_alignment="center")
        with copy:
            hero(
                "AI-powered agricultural intelligence",
                "Neural<br><em>Nature</em>",
                "Where nature meets neural intelligence. RiceNet combines optimized deep learning, "
                "computer vision and explainable AI for automated rice leaf disease classification.",
            )
            with st.container(key="home_actions"):
                research, scanner = st.columns([1, 1.17], gap="small")
                research.page_link(research_page, label="Explore Research", width="stretch")
                scanner.page_link(scanner_page, label="Launch Scanner ↗", width="stretch")
        with facts:
            cards = "".join(
                f'<article class="home-fact {kind}"><span class="fact-mark" aria-hidden="true"></span>'
                f'<div><strong>{escape(value)}</strong><small>{escape(label)}</small></div></article>'
                for value, label, kind in details
            )
            st.html(f'<div class="home-facts">{cards}</div>')
        st.html(
            '<div class="home-tags"><span>Deep Learning</span><span>Computer Vision</span>'
            '<span>Explainable AI</span><span>Agricultural Intelligence</span></div>'
        )
