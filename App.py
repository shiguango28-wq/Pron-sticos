import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import poisson

st.set_page_config(page_title="Pronósticos Pro", page_icon="⚽", layout="centered")

# ---------- ESTILO ----------
st.markdown("""
<style>
.stApp {background: linear-gradient(160deg, #0b1d3a 0%, #12325c 60%, #0b1d3a 100%);}
h1, h2, h3, p, label, span, div {color: #f1f5f9;}
.titulo {text-align:center; font-size:2.2rem; font-weight:800; margin-bottom:0;}
.sub {text-align:center; color:#9fb3cf; margin-bottom:1.2rem;}
.tarjeta {background: rgba(255,255,255,0.07); border:1px solid rgba(255,255,255,0.12);
          border-radius:16px; padding:16px; text-align:center; margin-bottom:10px;}
.tarjeta .num {font-size:2rem; font-weight:800; color:#38e07b;}
.tarjeta .et {font-size:0.85rem; color:#9fb3cf;}
.barra-fondo {background:rgba(255,255,255,0.12); border-radius:10px; height:14px; margin:4px 0 12px 0;}
.barra {background:linear-gradient(90deg,#38e07b,#1fb8ff); height:14px; border-radius:10px;}
.fila {display:flex; justify-content:space-between; font-size:0.95rem;}
.aviso {font-size:0.8rem; color:#9fb3cf; text-align:center; margin-top:1.5rem;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="titulo">⚽ Pronósticos Pro</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">Probabilidades de resultado, goles, corners y tarjetas</div>', unsafe_allow_html=True)

LIGAS = {
    "Premier League (Inglaterra)": "E0",
    "La Liga (España)": "SP1",
    "Serie A (Italia)": "I1",
    "Bundesliga (Alemania)": "D1",
    "Ligue 1 (Francia)": "F1",
}

# ---------- DATOS ----------
@st.cache_data(ttl=86400)
def cargar_datos(codigo):
    url = f"https://www.football-data.co.uk/mmz4281/2526/{codigo}.csv"
    df = pd.read_csv(url)
    df["HT"] = df["HY"] + df["HR"]
    df["AT"] = df["AY"] + df["AR"]
    cols = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HC", "AC", "HT", "AT"]
    df = df[cols].dropna()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    return df.sort_values("Date").reset_index(drop=True)

def ponderar(df, ultimos):
    # Da más peso a los partidos recientes: cada partido pesa más cuanto más nuevo es
    n = len(df)
    peso = np.exp(np.linspace(-1.5, 0, n)) if ultimos else np.ones(n)
    df = df.copy()
    df["w"] = peso
    return df

def prom_pond(serie, w):
    return (serie * w).sum() / w.sum() if w.sum() > 0 else 0

def esperado(df, local, visita, col_l, col_v):
    pl = prom_pond(df[col_l], df["w"])
    pv = prom_pond(df[col_v], df["w"])
    dl = df[df["HomeTeam"] == local]
    dv = df[df["AwayTeam"] == visita]
    l_f = prom_pond(dl[col_l], dl["w"])
    l_c = prom_pond(dl[col_v], dl["w"])
    v_f = prom_pond(dv[col_v], dv["w"])
    v_c = prom_pond(dv[col_l], dv["w"])
    esp_l = (l_f / pl) * (v_c / pl) * pl
    esp_v = (v_f / pv) * (l_c / pv) * pv
    return esp_l, esp_v

def matriz(esp_l, esp_v, n=10):
    return np.outer(poisson.pmf(range(n + 1), esp_l), poisson.pmf(range(n + 1), esp_v))

def mas_de(total, linea):
    return 1 - poisson.cdf(int(np.floor(linea)), total)

def barra(texto, p):
    st.markdown(
        f'<div class="fila"><span>{texto}</span><b>{p*100:.1f}%</b></div>'
        f'<div class="barra-fondo"><div class="barra" style="width:{p*100:.0f}%"></div></div>',
        unsafe_allow_html=True)

def tarjeta(num, et):
    return f'<div class="tarjeta"><div class="num">{num}</div><div class="et">{et}</div></div>'

def forma(df, equipo, n=5):
    # Últimos n partidos del equipo: V, E o D
    j = df[(df["HomeTeam"] == equipo) | (df["AwayTeam"] == equipo)].tail(n)
    out = []
    for _, r in j.iterrows():
        if r["HomeTeam"] == equipo:
            out.append("V" if r["FTR"] == "H" else ("E" if r["FTR"] == "D" else "D"))
        else:
            out.append("V" if r["FTR"] == "A" else ("E" if r["FTR"] == "D" else "D"))
    return " ".join(out) if out else "-"

# ---------- INTERFAZ ----------
liga = st.selectbox("🏆 Liga", list(LIGAS.keys()))

try:
    datos = cargar_datos(LIGAS[liga])
    equipos = sorted(set(datos["HomeTeam"]) | set(datos["AwayTeam"]))
    c1, c2 = st.columns(2)
    local = c1.selectbox("🏠 Local", equipos)
    visita = c2.selectbox("✈️ Visitante", equipos, index=min(1, len(equipos) - 1))
    reciente = st.toggle("🔥 Dar más peso a la forma reciente", value=True)

    if st.button("Calcular pronóstico", use_container_width=True, type="primary"):
        if local == visita:
            st.warning("Elige dos equipos distintos.")
        else:
            d = ponderar(datos, reciente)
            gl, gv = esperado(d, local, visita, "FTHG", "FTAG")
            M = matriz(gl, gv)
            p_local = np.tril(M, -1).sum()
            p_emp = np.trace(M)
            p_vis = np.triu(M, 1).sum()

            st.markdown(f"### {local} vs {visita}")
            st.caption(f"Forma {local}: {forma(datos, local)}   |   Forma {visita}: {forma(datos, visita)}   (V=ganó, E=empató, D=perdió)")

            t1, t2, t3, t4 = st.tabs(["🏁 Resultado", "🥅 Goles", "🚩 Corners", "🟨 Tarjetas"])

            with t1:
                a, b, c = st.columns(3)
                a.markdown(tarjeta(f"{p_local*100:.0f}%", f"Gana {local}"), unsafe_allow_html=True)
                b.markdown(tarjeta(f"{p_emp*100:.0f}%", "Empate"), unsafe_allow_html=True)
                c.markdown(tarjeta(f"{p_vis*100:.0f}%", f"Gana {visita}"), unsafe_allow_html=True)
                st.markdown("**Doble oportunidad**")
                barra(f"{local} o empate", p_local + p_emp)
                barra(f"{visita} o empate", p_vis + p_emp)
                barra(f"{local} o {visita} (sin empate)", p_local + p_vis)

            with t2:
                st.markdown(f"Goles esperados: **{local} {gl:.2f} - {gv:.2f} {visita}**")
                ambos = (1 - poisson.pmf(0, gl)) * (1 - poisson.pmf(0, gv))
                barra("Ambos equipos anotan", ambos)
                for linea in [1.5, 2.5, 3.5]:
                    barra(f"Más de {linea} goles", mas_de(gl + gv, linea))
                st.markdown("**Marcadores más probables**")
                idx = np.dstack(np.unravel_index(np.argsort(-M.ravel()), M.shape))[0][:3]
                cols = st.columns(3)
                for col, (i, j) in zip(cols, idx):
                    col.markdown(tarjeta(f"{i} - {j}", f"{M[i, j]*100:.1f}%"), unsafe_allow_html=True)

            with t3:
                cl, cv = esperado(d, local, visita, "HC", "AC")
                st.markdown(f"Corners esperados: **{cl + cv:.1f}** ({local} {cl:.1f} - {cv:.1f} {visita})")
                for linea in [8.5, 9.5, 10.5, 11.5]:
                    barra(f"Más de {linea} corners", mas_de(cl + cv, linea))

            with t4:
                tl, tv = esperado(d, local, visita, "HT", "AT")
                st.markdown(f"Tarjetas esperadas: **{tl + tv:.1f}** ({local} {tl:.1f} - {tv:.1f} {visita})")
                for linea in [2.5, 3.5, 4.5, 5.5]:
                    barra(f"Más de {linea} tarjetas", mas_de(tl + tv, linea))

            st.markdown('<div class="aviso">Son estimaciones estadísticas, no garantías. Juega con responsabilidad.</div>', unsafe_allow_html=True)
except Exception as e:
    st.error(f"No se pudieron cargar los datos: {e}")
