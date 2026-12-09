import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import poisson

st.set_page_config(page_title="Pronósticos Deportivos", page_icon="⚽")
st.title("⚽ Pronósticos Deportivos")
st.caption("Probabilidades calculadas con un modelo de Poisson. Es solo una estimación, no una garantía.")

LIGAS = {
    "Premier League (Inglaterra)": "E0",
    "La Liga (España)": "SP1",
    "Serie A (Italia)": "I1",
    "Bundesliga (Alemania)": "D1",
    "Ligue 1 (Francia)": "F1",
}

@st.cache_data(ttl=86400)
def cargar_datos(codigo):
    url = f"https://www.football-data.co.uk/mmz4281/2526/{codigo}.csv"
    df = pd.read_csv(url)
    return df[["HomeTeam", "AwayTeam", "FTHG", "FTAG"]].dropna()

def fuerza_equipos(df):
    prom_local = df["FTHG"].mean()
    prom_visita = df["FTAG"].mean()
    local = df.groupby("HomeTeam").agg(gf=("FTHG", "mean"), gc=("FTAG", "mean"))
    visita = df.groupby("AwayTeam").agg(gf=("FTAG", "mean"), gc=("FTHG", "mean"))
    return prom_local, prom_visita, local, visita

def predecir(df, equipo_local, equipo_visita, max_goles=8):
    prom_local, prom_visita, local, visita = fuerza_equipos(df)
    ataque_local = local.loc[equipo_local, "gf"] / prom_local
    defensa_local = local.loc[equipo_local, "gc"] / prom_visita
    ataque_visita = visita.loc[equipo_visita, "gf"] / prom_visita
    defensa_visita = visita.loc[equipo_visita, "gc"] / prom_local
    goles_local = ataque_local * defensa_visita * prom_local
    goles_visita = ataque_visita * defensa_local * prom_visita
    matriz = np.outer(
        poisson.pmf(range(max_goles + 1), goles_local),
        poisson.pmf(range(max_goles + 1), goles_visita),
    )
    gana_local = np.tril(matriz, -1).sum()
    empate = np.trace(matriz)
    gana_visita = np.triu(matriz, 1).sum()
    return gana_local, empate, gana_visita, goles_local, goles_visita

liga = st.selectbox("Liga", list(LIGAS.keys()))

try:
    datos = cargar_datos(LIGAS[liga])
    equipos = sorted(set(datos["HomeTeam"]) | set(datos["AwayTeam"]))
    col1, col2 = st.columns(2)
    local = col1.selectbox("Equipo local", equipos)
    visita = col2.selectbox("Equipo visitante", equipos, index=min(1, len(equipos) - 1))

    if st.button("Calcular probabilidades"):
        if local == visita:
            st.warning("Elige dos equipos distintos.")
        else:
            pl, pe, pv, gl, gv = predecir(datos, local, visita)
            st.subheader(f"{local} vs {visita}")
            c1, c2, c3 = st.columns(3)
            c1.metric(f"Gana {local}", f"{pl*100:.1f}%")
            c2.metric("Empate", f"{pe*100:.1f}%")
            c3.metric(f"Gana {visita}", f"{pv*100:.1f}%")
            st.write(f"Goles esperados: {local} {gl:.2f} - {gv:.2f} {visita}")
except Exception as e:
    st.error(f"No se pudieron cargar los datos: {e}")
