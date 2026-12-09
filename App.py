import streamlit as st
import pandas as pd
import numpy as np
import requests
from scipy.stats import poisson

st.set_page_config(page_title="Pronósticos Pro", page_icon="⚽", layout="centered")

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
st.markdown('<div class="sub">Resultado, goles, corners, tarjetas y bajas</div>', unsafe_allow_html=True)

TEMPORADA_API = 2025

# Cada liga: (fuente, codigo, id API-Football)
# fuente: "csv_eu" = football-data.co.uk europeas, "csv_am" = ligas de America,
# "fdorg" = football-data.org, "apif" = API-Football
LIGAS = {
    "Premier League (Inglaterra)": ("csv_eu", "E0", 39),
    "Championship (Inglaterra 2)": ("csv_eu", "E1", 40),
    "La Liga (España)": ("csv_eu", "SP1", 140),
    "La Liga 2 (España 2)": ("csv_eu", "SP2", 141),
    "Serie A (Italia)": ("csv_eu", "I1", 135),
    "Serie B (Italia 2)": ("csv_eu", "I2", 136),
    "Bundesliga (Alemania)": ("csv_eu", "D1", 78),
    "2. Bundesliga (Alemania 2)": ("csv_eu", "D2", 79),
    "Ligue 1 (Francia)": ("csv_eu", "F1", 61),
    "Ligue 2 (Francia 2)": ("csv_eu", "F2", 62),
    "Eredivisie (Holanda)": ("csv_eu", "N1", 88),
    "Jupiler Pro League (Bélgica)": ("csv_eu", "B1", 144),
    "Primeira Liga (Portugal)": ("csv_eu", "P1", 94),
    "Super Lig (Turquía)": ("csv_eu", "T1", 203),
    "Super League (Grecia)": ("csv_eu", "G1", 197),
    "Premiership (Escocia)": ("csv_eu", "SC0", 179),
    "Liga Argentina": ("csv_am", "ARG", 128),
    "Brasileirao (Brasil)": ("csv_am", "BRA", 71),
    "Liga MX (México)": ("csv_am", "MEX", 262),
    "MLS (Estados Unidos)": ("csv_am", "USA", 253),
    "Champions League": ("fdorg", "CL", 2),
    "Copa Libertadores": ("fdorg", "CLI", 13),
    "Brasileirao Serie A (football-data.org)": ("fdorg", "BSA", 71),
    "Eredivisie (football-data.org)": ("fdorg", "DED", 88),
    "Primeira Liga (football-data.org)": ("fdorg", "PPL", 94),
    "Championship (football-data.org)": ("fdorg", "ELC", 40),
}

def limpiar(df):
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
    for c in ["HC", "AC", "HT", "AT"]:
        if c not in df.columns:
            df[c] = np.nan
    return df.sort_values("Date").reset_index(drop=True)

@st.cache_data(ttl=86400)
def cargar_csv_eu(codigo):
    url = f"https://www.football-data.co.uk/mmz4281/2526/{codigo}.csv"
    df = pd.read_csv(url)
    for c in ["HY", "HR", "AY", "AR"]:
        if c not in df.columns:
            df[c] = np.nan
    df["HT"] = df["HY"] + df["HR"]
    df["AT"] = df["AY"] + df["AR"]
    return limpiar(df)

@st.cache_data(ttl=86400)
def cargar_csv_am(codigo):
    url = f"https://www.football-data.co.uk/new/{codigo}.csv"
    df = pd.read_csv(url)
    df = df.rename(columns={"Home": "HomeTeam", "Away": "AwayTeam", "HG": "FTHG", "AG": "FTAG", "Res": "FTR"})
    return limpiar(df)

def _pasar_partidos(partidos, local_k, visita_k, gl_k, gv_k):
    filas = []
    if not partidos:
        raise ValueError("La fuente no devolvio partidos para esta liga.")
    for p in partidos:
        gl, gv = gl_k(p), gv_k(p)
        if gl is None or gv is None:
            continue
        filas.append({
            "Date": p["fecha"], "HomeTeam": local_k(p), "AwayTeam": visita_k(p),
            "FTHG": gl, "FTAG": gv,
            "FTR": "H" if gl > gv else ("A" if gv > gl else "D"),
            "HC": np.nan, "AC": np.nan, "HT": np.nan, "AT": np.nan,
        })
    return limpiar(pd.DataFrame(filas))

@st.cache_data(ttl=21600)
def cargar_fdorg(codigo):
    clave = st.secrets.get("FOOTBALL_DATA_KEY", "")
    if not clave:
        raise ValueError("Falta FOOTBALL_DATA_KEY en los Secrets.")
    r = requests.get(
        f"https://api.football-data.org/v4/competitions/{codigo}/matches",
        headers={"X-Auth-Token": clave}, params={"status": "FINISHED"}, timeout=20)
    r.raise_for_status()
    partidos = [
        {"fecha": m["utcDate"], "m": m} for m in r.json().get("matches", [])
    ]
    return _pasar_partidos(
        partidos,
        lambda p: p["m"]["homeTeam"]["name"], lambda p: p["m"]["awayTeam"]["name"],
        lambda p: p["m"]["score"]["fullTime"]["home"], lambda p: p["m"]["score"]["fullTime"]["away"])

def _valor_stat(lista, tipo):
    for s in lista:
        if s.get("type") == tipo:
            v = s.get("value")
            return float(v) if isinstance(v, (int, float)) else np.nan
    return np.nan

@st.cache_data(ttl=21600)
def _stats_fixture(fixture_id, clave):
    # 1 peticion por partido; se guarda en cache 6 horas
    r = requests.get(
        "https://v3.football.api-sports.io/fixtures/statistics",
        headers={"x-apisports-key": clave},
        params={"fixture": fixture_id}, timeout=20)
    resp = r.json().get("response", [])
    if len(resp) < 2:
        return (np.nan, np.nan, np.nan, np.nan)
    est = [e["statistics"] for e in resp]
    hc = _valor_stat(est[0], "Corner Kicks")
    ac = _valor_stat(est[1], "Corner Kicks")
    ht = _valor_stat(est[0], "Yellow Cards") + np.nan_to_num(_valor_stat(est[0], "Red Cards"))
    at = _valor_stat(est[1], "Yellow Cards") + np.nan_to_num(_valor_stat(est[1], "Red Cards"))
    return (hc, ac, ht, at)

@st.cache_data(ttl=21600)
def cargar_apif(liga_id):
    clave = st.secrets.get("API_FOOTBALL_KEY", "")
    if not clave:
        raise ValueError("Falta API_FOOTBALL_KEY en los Secrets.")
    r = requests.get(
        "https://v3.football.api-sports.io/fixtures",
        headers={"x-apisports-key": clave},
        params={"league": liga_id, "season": TEMPORADA_API, "status": "FT"}, timeout=20)
    r.raise_for_status()
    partidos = [{"fecha": f["fixture"]["date"], "m": f} for f in r.json().get("response", [])]
    df = _pasar_partidos(
        partidos,
        lambda p: p["m"]["teams"]["home"]["name"], lambda p: p["m"]["teams"]["away"]["name"],
        lambda p: p["m"]["goals"]["home"], lambda p: p["m"]["goals"]["away"])
    # Corners y tarjetas: solo de los ultimos 20 partidos para cuidar las 100 peticiones diarias
    ids = {(p["m"]["teams"]["home"]["name"], p["m"]["teams"]["away"]["name"], p["fecha"]): p["m"]["fixture"]["id"] for p in partidos}
    ultimos = df.tail(20).index
    for i in ultimos:
        f = df.loc[i]
        fid = None
        for (h, a, fecha), v in ids.items():
            if h == f["HomeTeam"] and a == f["AwayTeam"]:
                fid = v
        if fid is None:
            continue
        try:
            df.loc[i, ["HC", "AC", "HT", "AT"]] = _stats_fixture(fid, clave)
        except Exception:
            pass
    return df

def cargar_liga(fuente, codigo, liga_id):
    if fuente == "csv_eu":
        return cargar_csv_eu(codigo)
    if fuente == "csv_am":
        return cargar_csv_am(codigo)
    if fuente == "fdorg":
        return cargar_fdorg(codigo)
    return cargar_apif(liga_id)

# ---------- BAJAS ----------
@st.cache_data(ttl=21600)
def buscar_equipo_id(nombre, liga_id, clave):
    r = requests.get(
        "https://v3.football.api-sports.io/teams",
        headers={"x-apisports-key": clave},
        params={"league": liga_id, "season": TEMPORADA_API}, timeout=15)
    nombre_l = nombre.lower()
    for e in r.json().get("response", []):
        n = e["team"]["name"].lower()
        if nombre_l in n or n in nombre_l or nombre_l.split()[0] in n:
            return e["team"]["id"]
    return None

@st.cache_data(ttl=21600)
def cargar_bajas(equipo_id, liga_id, clave):
    r = requests.get(
        "https://v3.football.api-sports.io/injuries",
        headers={"x-apisports-key": clave},
        params={"team": equipo_id, "league": liga_id, "season": TEMPORADA_API}, timeout=15)
    vistos, bajas = set(), []
    for d in r.json().get("response", []):
        nombre = d["player"]["name"]
        if nombre in vistos:
            continue
        vistos.add(nombre)
        bajas.append((nombre, d["player"].get("reason", ""), d["player"].get("type", "")))
    return bajas[:10]

def mostrar_bajas(equipo, liga_id):
    clave = st.secrets.get("API_FOOTBALL_KEY", "")
    if not clave:
        st.info("Agrega API_FOOTBALL_KEY en los Secrets para ver las bajas.")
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
    m = serie.notna()
    w = w[m]
    return (serie[m] * w).sum() / w.sum() if w.sum() > 0 else 0

def esperado(df, local, visita, col_l, col_v):
    pl = prom_pond(df[col_l], df["w"])
    pv = prom_pond(df[col_v], df["w"])
    if pl == 0 or pv == 0:
        return 0, 0
    dl = df[df["HomeTeam"] == local]
    dv = df[df["AwayTeam"] == visita]
    l_f = prom_pond(dl[col_l], dl["w"])
    l_c = prom_pond(dl[col_v], dl["w"])
    v_f = prom_pond(dv[col_v], dv["w"])
    v_c = prom_pond(dv[col_l], dv["w"])
    return (l_f / pl) * (v_c / pl) * pl, (v_f / pv) * (l_c / pv) * pv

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

def letra(r, es_local):
    if r == "D":
        return "E"
    return "V" if (r == "H") == es_local else "D"

def forma(df, equipo, n=5):
    j = df[(df["HomeTeam"] == equipo) | (df["AwayTeam"] == equipo)].tail(n)
    return " ".join(letra(r["FTR"], r["HomeTeam"] == equipo) for _, r in j.iterrows()) or "-"

def forma_local(df, equipo, n=5):
    j = df[df["HomeTeam"] == equipo].tail(n)
    return " ".join(letra(r, True) for r in j["FTR"]) or "-"

def forma_visita(df, equipo, n=5):
    j = df[df["AwayTeam"] == equipo].tail(n)
    return " ".join(letra(r, False) for r in j["FTR"]) or "-"

def stats(df, equipo, casa):
    if casa:
        j, g, c, ca, ta = df[df["HomeTeam"] == equipo], "FTHG", "FTAG", "HC", "HT"
        v, d = "H", "A"
    else:
        j, g, c, ca, ta = df[df["AwayTeam"] == equipo], "FTAG", "FTHG", "AC", "AT"
        v, d = "A", "H"
    if len(j) == 0:
        return None
    return {"partidos": len(j), "victorias": (j["FTR"] == v).mean(), "empates": (j["FTR"] == "D").mean(),
            "derrotas": (j["FTR"] == d).mean(), "gf": j[g].mean(), "gc": j[c].mean(),
            "corners": j[ca].mean(), "tarjetas": j[ta].mean()}

def mostrar_stats(titulo, s):
    st.markdown(f"**{titulo}**")
    if s is None:
        st.caption("Sin datos todavía.")
        return
    barra(f"Victorias ({s['partidos']} partidos)", s["victorias"])
    barra("Empates", s["empates"])
    barra("Derrotas", s["derrotas"])
    extra = ""
    if not np.isnan(s["corners"]):
        extra += f" | corners {s['corners']:.1f}"
    if not np.isnan(s["tarjetas"]):
        extra += f" | tarjetas {s['tarjetas']:.1f}"
    st.caption(f"Goles a favor {s['gf']:.2f} | en contra {s['gc']:.2f}{extra}")

# ---------- INTERFAZ ----------
liga = st.selectbox("🏆 Liga", list(LIGAS.keys()))
fuente, codigo, liga_id = LIGAS[liga]

try:
    datos = cargar_liga(fuente, codigo, liga_id)
    if datos.empty:
        st.warning("Esta liga no tiene partidos terminados todavía.")
        st.stop()
    equipos = sorted(set(datos["HomeTeam"]) | set(datos["AwayTeam"]))
    c1, c2 = st.columns(2)
    local = c1.selectbox("🏠 Local", equipos)
    visita = c2.selectbox("✈️ Visitante", equipos, index=min(1, len(equipos) - 1))
    reciente = st.toggle("🔥 Dar más peso a la forma reciente", value=True)
    tiene_corners = datos["HC"].notna().any()
    tiene_tarjetas = datos["HT"].notna().any()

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
                barra("Ambos equipos anotan", (1 - poisson.pmf(0, gl)) * (1 - poisson.pmf(0, gv)))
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
                if not tiene_corners:
                    st.info("Esta liga no trae datos de corners en la fuente gratuita.")
                else:
                    cl, cv = esperado(d, local, visita, "HC", "AC")
                    st.markdown(f"Corners esperados: **{cl + cv:.1f}** ({local} {cl:.1f} - {cv:.1f} {visita})")
                    for linea in [7.5, 8.5, 9.5, 10.5, 11.5, 12.5]:
                        barra(f"Más de {linea} corners", mas_de(cl + cv, linea))

            with t4:
                if not tiene_tarjetas:
                    st.info("Esta liga no trae datos de tarjetas en la fuente gratuita.")
                else:
                    tl, tv = esperado(d, local, visita, "HT", "AT")
                    st.markdown(f"Tarjetas esperadas: **{tl + tv:.1f}** ({local} {tl:.1f} - {tv:.1f} {visita})")
                    for linea in [2.5, 3.5, 4.5, 5.5, 6.5]:
                        barra(f"Más de {linea} tarjetas", mas_de(tl + tv, linea))

            with t5:
                mostrar_stats(f"{local} jugando en casa", stats(datos, local, True))
                mostrar_stats(f"{visita} jugando de visita", stats(datos, visita, False))

            with t6:
                st.caption("Bajas y lesiones de API-Football (se actualizan cada 6 horas).")
                mostrar_bajas(local, liga_id)
                mostrar_bajas(visita, liga_id)

            st.markdown('<div class="aviso">Son estimaciones estadísticas, no garantías. Juega con responsabilidad.</div>', unsafe_allow_html=True)
except Exception as e:
    st.error(f"No se pudieron cargar los datos de esta liga: {e}")
