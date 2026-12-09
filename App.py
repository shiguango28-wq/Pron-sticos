import streamlit as st
import pandas as pd
import numpy as np
import requests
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
st.markdown('<div class="sub">Probabilidades de resultado, goles, corners, tarjetas y bajas</div>', unsafe_allow_html=True)

# codigo CSV football-data.co.uk, id liga API-Football
LIGAS = {
    "Premier League (Inglaterra)": ("E0", 39),
    "La Liga (España)": ("SP1", 140),
    "Serie A (Italia)": ("I1", 135),
    "Bundesliga (Alemania)": ("D1", 78),
    "Ligue 1 (Francia)": ("F1", 61),
}
TEMPORADA_API = 2025  # temporada 2025/26

# ---------- DATOS HISTORICOS ----------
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

# ---------- BAJAS (API-FOOTBALL) ----------
@st.cache_data(ttl=21600)  # 6 horas, para ahorrar peticiones
def buscar_equipo_id(nombre, liga_id, clave):
    r = requests.get(
        "https://v3.football.api-sports.io/teams",
        headers={"x-apisports-key": clave},
        params={"league": liga_id, "season": TEMPORADA_API},
        timeout=15,
    )
    equipos = r.json().get("response", [])
    nombre_l = nombre.lower()
    for e in equipos:
        n = e["team"]["name"].lower()
        if nombre_l in n or n in nombre_l or nombre_l.split()[0] in n:
            return e["team"]["id"]
    return None

@st.cache_data(ttl=21600)
def cargar_bajas(equipo_id, liga_id, clave):
    r = requests.get(
        "https://v3.football.api-sports.io/injuries",
        headers={"x-apisports-key": clave},
        params={"team": equipo_id, "league": liga_id, "season": TEMPORADA_API},
        timeout=15,
    )
    datos = r.json().get("response", [])
    vistos, bajas = set(), []
    for d in datos:
        nombre = d["player"]["name"]
        if nombre in vistos:
            continue
        vistos.add(nombre)
        bajas.append((nombre, d["player"].get("reason", ""), d["player"].get("type", "")))
    return bajas[:10]

def mostrar_bajas(equipo, liga_id):
    clave = st.secrets.get("API_FOOTBALL_KEY", "")
    if not clave:
        st.info("Agrega API_FOOTBALL_KEY en los Secrets de Streamlit para ver las bajas.")
        return
    try:
        eid = buscar_equipo_id(equipo, liga_id, clave)
        if eid is None:
            st.caption(f"{equipo}: no encontré el equipo en API-Football.")
            return
        bajas = cargar_bajas(eid, liga_id, clave)
        st.markdown(f"**{equipo}**")
        if not bajas:
            st.caption("Sin bajas reportadas.")
        for nombre, motivo, tipo in bajas:
            st.caption(f"🚑 {nombre} - {motivo} ({tipo})")
    except Exception as e:
        st.caption(f"No se pudieron cargar las bajas de {equipo}: {e}")

# ---------- CALCULOS ----------
def ponderar(df, ultimos):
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
    j = df[(df["HomeTeam"] == equipo) | (df["AwayTeam"] == equipo)].tail(n)
    out = []
    for _, r in j.iterrows():
        if r["HomeTeam"] == equipo:
            out.append("V" if r["FTR"] == "H" else ("E" if r["FTR"] == "D" else "D"))
        else:
            out.append("V" if r["FTR"] == "A" else ("E" if r["FTR"] == "D" else "D"))
    return " ".join(out) if out else "-"

def forma_local(df, equipo, n=5):
    j = df[df["HomeTeam"] == equipo].tail(n)
    return " ".join("V" if r == "H" else ("E" if r == "D" else "D") for r in j["FTR"]) or "-"

def forma_visita(df, equipo, n=5):
    j = df[df["AwayTeam"] == equipo].tail(n)
    return " ".join("V" if r == "A" else ("E" if r == "D" else "D") for r in j["FTR"]) or "-"

def stats_casa(df, equipo):
    j = df[df["HomeTeam"] == equipo]
    n = len(j)
    if n == 0:
        return None
    return {
        "partidos": n,
        "victorias": (j["FTR"] == "H").mean(),
        "empates": (j["FTR"] == "D").mean(),
        "derrotas": (j["FTR"] == "A").mean(),
        "gf": j["FTHG"].mean(),
        "gc": j["FTAG"].mean(),
        "corners": j["HC"].mean(),
        "tarjetas": j["HT"].mean(),
    }

def stats_fuera(df, equipo):
    j = df[df["AwayTeam"] == equipo]
    n = len(j)
    if n == 0:
        return None
    return {
        "partidos": n,
        "victorias": (j["FTR"] == "A").mean(),
        "empates": (j["FTR"] == "D").mean(),
        "derrotas": (j["FTR"] == "H").mean(),
        "gf": j["FTAG"].mean(),
        "gc": j["FTHG"].mean(),
        "corners": j["AC"].mean(),
        "tarjetas": j["AT"].mean(),
    }

def mostrar_stats(titulo, s):
    st.markdown(f"**{titulo}**")
    if s is None:
        st.caption("Sin datos todavía.")
        return
    barra(f"Victorias ({s['partidos']} partidos)", s["victorias"])
    barra("Empates", s["empates"])
    barra("Derrotas", s["derrotas"])
    st.caption(f"Goles a favor {s['gf']:.2f} | en contra {s['gc']:.2f} | corners {s['corners']:.1f} | tarjetas {s['tarjetas']:.1f}")

# ---------- INTERFAZ ----------
liga = st.selectbox("🏆 Liga", list(LIGAS.keys()))
codigo_csv, liga_id = LIGAS[liga]

try:
    datos = cargar_datos(codigo_csv)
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
            st.caption(f"{local} en casa: {forma_local(datos, local)}   |   {visita} de visita: {forma_visita(datos, visita)}")

            t1, t2, t3, t4, t5, t6 = st.tabs(["🏁 Resultado", "🥅 Goles", "🚩 Corners", "🟨 Tarjetas", "📊 Local/Visita", "🚑 Bajas"])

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
                for linea in [0.5, 1.5, 2.5, 3.5, 4.5]:
                    barra(f"Más de {linea} goles", mas_de(gl + gv, linea))
                barra(f"{local} marca 1 o más", 1 - poisson.pmf(0, gl))
                barra(f"{visita} marca 1 o más", 1 - poisson.pmf(0, gv))
                barra(f"{local} marca 2 o más", mas_de(gl, 1.5))
                barra(f"{visita} marca 2 o más", mas_de(gv, 1.5))
                st.markdown("**Marcadores más probables**")
                idx = np.dstack(np.unravel_index(np.argsort(-M.ravel()), M.shape))[0][:6]
                cols = st.columns(3)
                for k, (i, j) in enumerate(idx):
                    cols[k % 3].markdown(tarjeta(f"{i} - {j}", f"{M[i, j]*100:.1f}%"), unsafe_allow_html=True)

            with t3:
                cl, cv = esperado(d, local, visita, "HC", "AC")
                st.markdown(f"Corners esperados: **{cl + cv:.1f}** ({local} {cl:.1f} - {cv:.1f} {visita})")
                for linea in [7.5, 8.5, 9.5, 10.5, 11.5, 12.5]:
                    barra(f"Más de {linea} corners", mas_de(cl + cv, linea))
                barra(f"{local} más de 4.5 corners", mas_de(cl, 4.5))
                barra(f"{visita} más de 3.5 corners", mas_de(cv, 3.5))

            with t4:
                tl, tv = esperado(d, local, visita, "HT", "AT")
                st.markdown(f"Tarjetas esperadas: **{tl + tv:.1f}** ({local} {tl:.1f} - {tv:.1f} {visita})")
                for linea in [2.5, 3.5, 4.5, 5.5, 6.5]:
                    barra(f"Más de {linea} tarjetas", mas_de(tl + tv, linea))

            with t5:
                mostrar_stats(f"{local} jugando en casa", stats_casa(datos, local))
                mostrar_stats(f"{visita} jugando de visita", stats_fuera(datos, visita))

            with t6:
                st.caption("Bajas y lesiones reportadas por API-Football (se actualizan cada 6 horas).")
                mostrar_bajas(local, liga_id)
                mostrar_bajas(visita, liga_id)

            st.markdown('<div class="aviso">Son estimaciones estadísticas, no garantías. Juega con responsabilidad.</div>', unsafe_allow_html=True)
except Exception as e:
    st.error(f"No se pudieron cargar los datos: {e}")
