"""AksesKota Tangsel: sistem pendukung keputusan berbasis AI untuk pemerataan akses puskesmas.

Jalankan:  streamlit run app.py
"""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="AksesKota Tangsel", page_icon="🏥", layout="wide",
                   initial_sidebar_state="expanded")

from ui.state import settings  # noqa: E402
from ui.theme import inject_css  # noqa: E402

inject_css()

pages = [
    st.Page("views/home.py", title="Beranda", icon=":material/space_dashboard:", default=True),
    st.Page("views/gap_map.py", title="Peta Kesenjangan", icon=":material/map:", url_path="peta-kesenjangan"),
    st.Page("views/clusters.py", title="Klaster Wilayah", icon=":material/hub:", url_path="klaster-wilayah"),
    st.Page("views/simulation.py", title="Simulasi Lokasi", icon=":material/add_location_alt:",
            url_path="simulasi-lokasi"),
    st.Page("views/evaluation.py", title="Evaluasi Model", icon=":material/fact_check:", url_path="evaluasi-model"),
    st.Page("views/method.py", title="Metodologi", icon=":material/menu_book:", url_path="metodologi"),
]
nav = st.navigation(pages, position="sidebar")

st.logo(str(Path(__file__).parent / "ui" / "logo.svg"), size="large")
settings()
nav.run()
