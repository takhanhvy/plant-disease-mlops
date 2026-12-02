import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8080")

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")
st.title("🌿 Plant Disease Detector")
st.caption("Classification de maladies des feuilles (PlantVillage)")

with st.sidebar:
    api_key = st.text_input("Cle API", type="password")
    try:
        h = requests.get(f"{API_URL}/health", timeout=3).json()
        st.success(f"API OK - modele v{h['model_version']}" if h["model_loaded"]
                   else "API OK - aucun modele charge")
    except Exception:
        st.error(f"API injoignable ({API_URL})")

    if st.button("Voir mon usage", disabled=not api_key):
        r = requests.get(f"{API_URL}/usage", headers={"X-API-Key": api_key}, timeout=10)
        if r.ok:
            u = r.json()
            st.metric("Requetes", u["total_requests"])
            st.metric("Latence moyenne", f"{u['avg_latency_ms']} ms")
            st.dataframe(u["last_requests"])
        else:
            st.error(r.json().get("detail", r.text))

uploaded = st.file_uploader("Photo d'une feuille", type=["jpg", "jpeg", "png"])
if uploaded:
    st.image(uploaded, width=300)
    if st.button("Predire", type="primary", disabled=not api_key):
        files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
        r = requests.post(f"{API_URL}/predict", files=files,
                          headers={"X-API-Key": api_key}, timeout=30)
        if r.ok:
            res = r.json()
            st.success(f"**{res['predicted_class']}** ({res['confidence']:.1%})")
            st.bar_chart({p["class"]: p["probability"] for p in res["top_k"]})
            st.caption(f"Modele v{res['model_version']} - servi par {res['instance']}")
        else:
            st.error(f"{r.status_code} : {r.json().get('detail', r.text)}")
if not api_key:
    st.info("Renseigne ta cle API dans la barre laterale.")
