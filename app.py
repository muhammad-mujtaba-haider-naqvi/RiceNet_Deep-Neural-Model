import streamlit as st

from views import home, performance, research, scanner
from views.shared import apply_theme, load_results, navigation


st.set_page_config(page_title="RiceNet", layout="wide")
data = load_results()
scanner_page = st.Page(lambda: scanner.render(data), title="AI Scanner", url_path="scanner")
research_page = st.Page(lambda: research.render(data), title="Research", url_path="research")
pages = [
    st.Page(lambda: home.render(data, scanner_page, research_page), title="Home", default=True),
    scanner_page,
    st.Page(lambda: performance.render(data), title="Performance", url_path="performance"),
    research_page,
]
selected = st.navigation(pages, position="hidden")
apply_theme(selected.title)
navigation(pages)
selected.run()
