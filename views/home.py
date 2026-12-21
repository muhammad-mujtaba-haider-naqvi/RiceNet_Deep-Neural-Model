from html import escape

import streamlit as st

from views.shared import hero


def render(data, scanner_page, research_page):
    classes = data["dataset"]["classes"]
    details = [
        (f"{sum(row['total'] for row in classes):,}", "Unique Images", "dataset"),
        (f"{data['test']['accuracy']:.2%}", "Test Accuracy", "accuracy"),
        (data["model"]["architecture"], "Optimized Model", "model"),
    ]
    with st.container(key="home_stage"):
        copy, facts = st.columns([1.18, 1], gap="large", vertical_alignment="center")
        with copy:
            hero(
                "AI-powered agricultural intelligence",
                "RiceNet",
                "Advanced deep learning for automated rice leaf disease classification, "
                "with transparent and explainable predictions.",
            )
            with st.container(key="home_actions"):
                research, scanner = st.columns([1, 1.17], gap="small")
                research.page_link(research_page, label="Explore Research", width="stretch")
                scanner.page_link(scanner_page, label="Launch AI Scanner ↗", width="stretch")
        with facts:
            cards = "".join(
                f'<article class="home-fact {kind}"><span class="fact-mark" aria-hidden="true"></span>'
                f'<div><strong>{escape(value)}</strong><small>{escape(label)}</small></div></article>'
                for value, label, kind in details
            )
            st.html(f'<div class="home-facts">{cards}</div>')
        with st.container(key="home_footer"):
            tags, detection = st.columns([1.1, 1])
            tags.html(
                '<div class="home-tags"><span>Deep Learning</span><span>Computer Vision</span>'
                '<span>Grad-CAM</span></div>'
            )
            detection.page_link(scanner_page, label="Intelligent Rice Leaf Disease Detection →", width="stretch")
