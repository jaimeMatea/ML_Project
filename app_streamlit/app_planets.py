from pathlib import Path
import io
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ------------------------- CONFIG ----------------------------

st.set_page_config(
    page_title="Exoplanet Lab | Machine Learning",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = Path(__file__).parent / "modelo_exoplanetas_svm_knn.pkl"

FEATURES = [
    "pl_rade", "pl_bmasse", "pl_dens", "pl_orbeccen",
    "st_teff", "st_lum", "st_rad", "st_mass",
    "st_age", "st_met", "st_logg", "sy_dist"
]

FEATURE_LABELS = {
    "pl_rade": "Radio del planeta",
    "pl_bmasse": "Masa del planeta",
    "pl_dens": "Densidad del planeta",
    "pl_orbeccen": "Excentricidad orbital",
    "st_teff": "Temperatura estelar",
    "st_lum": "Luminosidad estelar",
    "st_rad": "Radio estelar",
    "st_mass": "Masa estelar",
    "st_age": "Edad estelar",
    "st_met": "Metalicidad estelar",
    "st_logg": "Gravedad superficial estelar",
    "sy_dist": "Distancia del sistema"
}

# Resultados del proyecto (test)
METRICS = pd.DataFrame([
    ["Árbol de decisión · KNN", 65.82, 62.09, 74.53, 67.75, 74.04],
    ["Árbol de decisión · Iterative", 68.36, 65.21, 73.51, 69.11, 76.75],
    ["Random Forest · KNN", 74.49, 74.51, 71.48, 72.96, 81.86],
    ["Random Forest · Iterative", 74.16, 73.25, 73.01, 73.13, 82.26],
    ["Regresión logística · KNN", 63.70, 60.84, 69.10, 64.71, 68.22],
    ["Regresión logística · Iterative", 63.21, 60.48, 68.08, 64.06, 67.94],
    ["SVM · KNN", 72.94, 70.54, 75.21, 72.80, 79.73],
    ["SVM · Iterative", 72.85, 70.96, 73.85, 72.38, 79.16],
    ["Gradient Boosting · KNN", 74.16, 73.74, 71.99, 72.85, 81.59],
    ["Gradient Boosting · Iterative", 76.12, 76.01, 73.68, 74.83, 83.22],
    ["Voting Hard", 75.96, 75.04, 75.04, 75.04, np.nan],
    ["Voting Soft", 76.04, 75.34, 74.70, 75.02, 83.37],
], columns=["Modelo", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])

IMPORTANCE_GB = pd.DataFrame({
    "Variable": [
        "pl_rade", "sy_dist", "st_lum", "pl_orbeccen",
        "pl_bmasse", "st_met", "st_age", "pl_dens",
        "st_rad", "st_teff", "st_logg", "st_mass"
    ],
    "Importancia": [
        0.183531, 0.055178, 0.029881, 0.010017,
        0.027504, 0.022581, 0.005263, 0.029372,
        0.013752, 0.001358, 0.009677, -0.026146
    ]
})
IMPORTANCE_RF = pd.DataFrame({
    "Variable": [
        "pl_rade", "pl_dens", "st_lum", "sy_dist",
        "pl_orbeccen", "st_mass", "st_met", "pl_bmasse",
        "st_rad", "st_teff", "st_logg", "st_age"
    ],
    "Importancia": [
        0.089983, 0.056537, 0.032088, 0.024618,
        0.019694, 0.014431, 0.014261, 0.008829,
        0.003396, 0.002886, -0.003226, -0.005942
    ]
})

# -------------------------- ESTILO ----------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #080d18;
    --panel: #111a2b;
    --panel2: #152238;
    --text: #edf4ff;
    --muted: #9aacc5;
    --cyan: #54e1e6;
    --purple: #a78bfa;
    --line: rgba(148, 170, 205, .18);
}
html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
.stApp {
    background:
      radial-gradient(ellipse at 80% 0%, rgba(84,225,230,.11), transparent 32%),
      radial-gradient(ellipse at 10% 25%, rgba(167,139,250,.10), transparent 28%),
      var(--bg);
    color: var(--text);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1627, #09111e);
    border-right: 1px solid var(--line);
}
[data-testid="stHeader"] { background: rgba(8,13,24,.75); }
h1, h2, h3 { letter-spacing: -.04em; }
h1 { font-weight: 800; }
p, li { color: #c4d1e3; }
.eyebrow {
    color: var(--cyan); text-transform: uppercase; letter-spacing: .18em;
    font: 500 11px 'DM Mono', monospace; margin-bottom: 10px;
}
.hero-title {
    font-size: clamp(2.5rem, 6vw, 5.2rem); line-height: .98;
    font-weight: 800; letter-spacing: -.075em; margin: 0;
}
.gradient-text {
    background: linear-gradient(90deg, #54e1e6, #a78bfa 70%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.subtitle { color: #a9bad1; font-size: 1.08rem; max-width: 760px; }
.panel {
    background: linear-gradient(145deg, rgba(21,34,56,.92), rgba(13,23,39,.92));
    border: 1px solid var(--line); border-radius: 18px;
    padding: 21px 23px; height: 100%;
    box-shadow: 0 12px 35px rgba(0,0,0,.13);
}
.kpi {
    background: linear-gradient(145deg, rgba(24,43,65,.95), rgba(14,24,41,.95));
    border: 1px solid rgba(84,225,230,.18); border-radius: 17px;
    padding: 17px 19px; min-height: 116px;
}
.kpi-label { color: #9aacc5; font-size: .78rem; text-transform: uppercase; letter-spacing: .09em; }
.kpi-value { color: #f3f8ff; font-size: 2rem; font-weight: 800; letter-spacing: -.05em; }
.kpi-note { color: #54e1e6; font-size: .76rem; }
.tag {
    display:inline-block; padding:5px 10px; border-radius:99px;
    background:rgba(84,225,230,.10); color:#79edf0;
    border:1px solid rgba(84,225,230,.22); font-size:.72rem;
    margin: 2px 5px 2px 0;
}
.step {
    color:#8fa4bf; font: 11px 'DM Mono', monospace;
    letter-spacing:.14em; text-transform:uppercase;
}
.callout {
    border-left: 3px solid #54e1e6; padding: 12px 16px;
    background: rgba(84,225,230,.07); border-radius: 0 12px 12px 0;
    color: #d7e7f6;
}
.small-muted { color:#91a5bf; font-size:.82rem; }
hr { border-color: var(--line); }
div.stButton > button {
    border-radius: 12px; border: 1px solid rgba(84,225,230,.35);
    background: rgba(84,225,230,.10); color: #dffeff;
    font-weight: 700; min-height: 2.7rem;
}
div.stButton > button:hover {
    border-color: #54e1e6; background: rgba(84,225,230,.2); color:white;
}
.stTabs [data-baseweb="tab"] { color:#aabbd0; font-weight:700; }
.stTabs [aria-selected="true"] { color:#54e1e6 !important; }
[data-testid="stMetric"] {
    background:rgba(17,26,43,.75); padding:14px 16px;
    border:1px solid var(--line); border-radius:14px;
}
[data-testid="stMetricValue"] { color:#f1f7ff; }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; }
.stCaption { color:#91a5bf; }

/* ---------- EXPERIENCIA CINEMATOGRÁFICA ---------- */
@keyframes planet-spin {
  from { transform: rotate(0deg); background-position: 0% 50%; }
  to   { transform: rotate(360deg); background-position: 100% 50%; }
}
@keyframes ring-spin {
  from { transform: translate(-50%, -50%) rotateX(72deg) rotateZ(0deg); }
  to   { transform: translate(-50%, -50%) rotateX(72deg) rotateZ(360deg); }
}
@keyframes float-planet {
  0%, 100% { translate: 0 0; }
  50% { translate: 0 -13px; }
}
@keyframes star-pulse {
  0%, 100% { opacity: .25; transform: scale(.7); }
  50% { opacity: .9; transform: scale(1.25); }
}
@keyframes scroll-rotation {
  from { transform: rotate(0deg); }
  to { transform: rotate(720deg); }
}
.planet-hero {
  position: relative; overflow: hidden; min-height: 330px;
  margin: 22px 0 26px; padding: 28px 34px;
  display: grid; grid-template-columns: 1.05fr .95fr;
  align-items: center; gap: 20px;
  border-radius: 24px;
  border: 1px solid rgba(84,225,230,.2);
  background:
    radial-gradient(ellipse at 75% 48%, rgba(84,225,230,.15), transparent 35%),
    radial-gradient(ellipse at 15% 100%, rgba(167,139,250,.13), transparent 38%),
    linear-gradient(115deg, rgba(13,25,43,.96), rgba(8,15,29,.92));
  box-shadow: inset 0 1px 0 rgba(255,255,255,.04), 0 20px 60px rgba(0,0,0,.2);
}
.planet-hero:before, .planet-hero:after {
  content:""; position:absolute; border-radius:50%; pointer-events:none;
  background:#d9faff; box-shadow:0 0 10px 2px rgba(84,225,230,.65);
  width:3px;height:3px;top:18%;left:13%;animation:star-pulse 3s ease-in-out infinite;
}
.planet-hero:after { top:76%;left:48%;animation-delay:1.2s;width:2px;height:2px; }
.planet-copy { position:relative; z-index:2; max-width:540px; }
.planet-copy .eyebrow { margin-bottom:13px; }
.planet-copy h3 { font-size:clamp(1.4rem,3vw,2.2rem);line-height:1.1;margin:0 0 12px;color:#f2f7ff; }
.planet-copy p { color:#aebfd3;line-height:1.7;margin:0;max-width:470px; }
.planet-scene {
  height:270px; position:relative; display:flex; align-items:center;
  justify-content:center; isolation:isolate;
}
.planet-glow {
  position:absolute;width:245px;height:245px;border-radius:50%;
  background:rgba(84,225,230,.16);filter:blur(42px);
}
.planet-sphere {
  width:190px;height:190px;border-radius:50%;position:relative;z-index:2;
  overflow:hidden;animation:float-planet 6s ease-in-out infinite;
  background:
    radial-gradient(circle at 30% 25%, rgba(255,255,255,.95) 0%, rgba(255,255,255,.15) 7%, transparent 20%),
    radial-gradient(ellipse at 34% 35%, #b4f4ef 0%, #4ca9b9 22%, #24516e 53%, #101a39 78%);
  box-shadow: inset -28px -16px 42px rgba(0,0,0,.72),
              inset 10px 7px 22px rgba(255,255,255,.28),
              0 0 38px rgba(84,225,230,.28);
}
.planet-sphere:before {
  content:"";position:absolute;inset:-10%;
  background:
    repeating-linear-gradient(165deg, transparent 0 13px, rgba(111,231,220,.25) 14px 18px, transparent 20px 32px),
    radial-gradient(ellipse at 62% 40%, rgba(167,139,250,.5), transparent 28%),
    radial-gradient(ellipse at 25% 65%, rgba(84,225,230,.55), transparent 23%);
  mix-blend-mode:screen;opacity:.7;animation:planet-spin 28s linear infinite;
}
.planet-sphere:after {
  content:"";position:absolute;inset:0;border-radius:50%;
  background:linear-gradient(100deg, transparent 35%, rgba(255,255,255,.18) 48%, transparent 62%);
}
.planet-ring {
  position:absolute;z-index:3;width:290px;height:92px;border:2px solid rgba(167,139,250,.82);
  border-left-color:rgba(84,225,230,.8);border-bottom-color:rgba(84,225,230,.22);
  border-radius:50%;transform:translate(-50%,-50%) rotateX(72deg);
  top:50%;left:50%;filter:drop-shadow(0 0 7px rgba(167,139,250,.55));
  animation:ring-spin 24s linear infinite;
}
.planet-ring-back {
  position:absolute;z-index:1;width:290px;height:92px;border:9px solid rgba(84,225,230,.11);
  border-radius:50%;transform:translate(-50%,-50%) rotateX(72deg);
  top:50%;left:50%;
}
.planet-moon-path {
  position:absolute;width:255px;height:255px;border:1px dashed rgba(190,211,235,.22);
  border-radius:50%;animation:planet-spin 32s linear infinite;
}
.planet-moon {
  position:absolute;width:12px;height:12px;top:21px;left:45px;border-radius:50%;
  background:linear-gradient(135deg,#fff,#a78bfa);box-shadow:0 0 18px #a78bfa;
}
.scroll-planet {
  position:fixed;right:24px;bottom:24px;width:104px;height:104px;
  z-index:0;pointer-events:none;opacity:.20;filter:blur(.1px);
}
.scroll-planet .mini-sphere {
  width:100%;height:100%;border-radius:50%;
  background:
    repeating-linear-gradient(150deg, transparent 0 10px, rgba(84,225,230,.55) 11px 14px, transparent 15px 25px),
    radial-gradient(circle at 28% 25%, #c9ffff, #398da8 35%, #111a3d 75%);
  box-shadow:inset -18px -10px 28px rgba(0,0,0,.85),0 0 35px rgba(84,225,230,.3);
  animation:planet-spin 36s linear infinite;
}
@supports (animation-timeline: scroll()) {
  .scroll-planet .mini-sphere {
    animation:scroll-rotation 1s linear both;
    animation-timeline:scroll(root block);
  }
}
.scroll-hint {
  color:#8fa4bf;font:10px 'DM Mono',monospace;letter-spacing:.16em;
  text-transform:uppercase;margin-top:12px;
}
@media (max-width: 760px) {
  .planet-hero { grid-template-columns:1fr;padding:24px 20px; }
  .planet-scene { height:230px; }
  .planet-sphere { width:155px;height:155px; }
  .planet-ring,.planet-ring-back { width:240px;height:78px; }
  .scroll-planet { width:68px;height:68px;right:10px;bottom:12px;opacity:.12; }
}

</style>
""", unsafe_allow_html=True)

PLOT_TEMPLATE = "plotly_dark"
PLOT_LAYOUT = dict(
    template=PLOT_TEMPLATE,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Manrope", color="#c9d7e8"),
    margin=dict(l=12, r=12, t=35, b=12),
    legend=dict(orientation="h", y=-0.2)
)

# ------------------------ COMPONENTES -------------------------

def section_header(number, title, subtitle):
    st.markdown(f'<div class="step">CAPÍTULO {number} / 06</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="subtitle">{subtitle}</p>', unsafe_allow_html=True)
    st.markdown("---")

def kpi(label, value, note=""):
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True
    )

def panel(title, body):
    st.markdown(
        f'<div class="panel"><div style="font-weight:800;font-size:1.04rem;margin-bottom:10px">{title}</div>'
        f'<div style="color:#b9c9dc;line-height:1.65">{body}</div></div>',
        unsafe_allow_html=True
    )

@st.cache_resource
def load_model(path_string, modified_time):
    return joblib.load(path_string)

def get_model():
    if not MODEL_PATH.exists():
        return None, f"No se encuentra el archivo: {MODEL_PATH.name}"
    try:
        model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        return model, None
    except Exception as exc:
        return None, f"No se ha podido cargar el modelo: {exc}"

def prediction_label(pred):
    return "ÓRBITA CORTA" if int(pred) == 1 else "ÓRBITA LARGA"

def make_gauge(probability):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        number={"suffix": "%", "font": {"size": 37, "color": "#edf4ff"}},
        title={"text": "Probabilidad estimada de órbita corta", "font": {"size": 14, "color": "#b9c9dc"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#9aacc5"},
            "bar": {"color": "#54e1e6"},
            "bgcolor": "rgba(255,255,255,.04)",
            "bordercolor": "rgba(255,255,255,.15)",
            "steps": [
                {"range": [0, 50], "color": "rgba(167,139,250,.12)"},
                {"range": [50, 100], "color": "rgba(84,225,230,.10)"}
            ],
            "threshold": {"line": {"color": "#a78bfa", "width": 3}, "thickness": .8, "value": 50}
        }
    ))
    fig.update_layout(**PLOT_LAYOUT, height=280)
    return fig

# -------------------------- SIDEBAR ---------------------------

with st.sidebar:
    st.markdown("## 🪐 EXOPLANET LAB")
    st.markdown('<span class="tag">MACHINE LEARNING</span><span class="tag">NASA DATA</span>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "NAVEGACIÓN DE LA PRESENTACIÓN",
        [
            "01 · El reto",
            "02 · Valor y aplicaciones",
            "03 · Metodología",
            "04 · Resultados",
            "05 · Demo interactiva",
            "06 · Limitaciones y futuro"
        ],
        label_visibility="visible"
    )
    st.markdown("---")
    st.markdown("**PROYECTO**")
    st.caption("Clasificación de exoplanetas según su periodo orbital.")
    st.caption("Fuente: NASA Exoplanet Archive · pscomppars")
    st.markdown("---")
    st.markdown('<div class="small-muted">Presentación interactiva · 2026</div>', unsafe_allow_html=True)

# ----------------------- 01 INTRODUCCIÓN ----------------------

if page.startswith("01"):
    st.markdown('<div class="eyebrow">01 — INTRODUCCIÓN Y CONTEXTO</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">LEER OTROS<br><span class="gradient-text">MUNDOS.</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtitle">¿Podemos anticipar si un exoplaneta tiene una órbita corta o larga '
        'a partir de las propiedades del planeta y de su estrella?</p>',
        unsafe_allow_html=True
    )
    st.markdown("")

    st.markdown('''
    <div class="planet-hero">
      <div class="planet-copy">
        <div class="eyebrow">EXPLORAR · COMPRENDER · PREDECIR</div>
        <h3>Un universo de datos.<br><span class="gradient-text">Miles de mundos por descubrir.</span></h3>
        <p>Detrás de cada punto del catálogo hay un sistema planetario. Este proyecto utiliza sus propiedades físicas para explorar patrones y estimar su comportamiento orbital.</p>
        <div class="scroll-hint">↓ DESPLÁZATE PARA INICIAR EL VIAJE</div>
      </div>
      <div class="planet-scene">
        <div class="planet-glow"></div>
        <div class="planet-moon-path"><div class="planet-moon"></div></div>
        <div class="planet-ring-back"></div>
        <div class="planet-sphere"></div>
        <div class="planet-ring"></div>
      </div>
    </div>
    ''', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    with a: kpi("Exoplanetas", "6.115", "registros analizados")
    with b: kpi("Estrellas", "4.521", "sistemas anfitriones")
    with c: kpi("Variables", "12", "características predictoras")
    with d: kpi("Clases", "2", "órbita corta / larga")

    st.markdown("### El reto, en una imagen")
    left, right = st.columns([1.15, .85], gap="large")
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**Un problema de clasificación binaria**")
        st.markdown(
            "Imagina recibir la ficha de un planeta recién detectado. Conocemos su radio, "
            "masa, densidad y algunas propiedades de su estrella, pero queremos estimar "
            "a qué categoría orbital pertenece."
        )
        st.markdown("")
        st.markdown('<span class="tag">CLASE 1 · ÓRBITA CORTA</span>', unsafe_allow_html=True)
        st.markdown("Periodo orbital **igual o inferior a 10 días**.")
        st.markdown('<span class="tag">CLASE 0 · ÓRBITA LARGA</span>', unsafe_allow_html=True)
        st.markdown("Periodo orbital **superior a 10 días**.")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        # Ilustración vectorial de dos órbitas
        theta = np.linspace(0, 2*np.pi, 300)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=1.0*np.cos(theta), y=1.0*np.sin(theta), mode="lines",
                                 line=dict(color="#54e1e6", width=3), name="Órbita corta"))
        fig.add_trace(go.Scatter(x=2.0*np.cos(theta), y=2.0*np.sin(theta), mode="lines",
                                 line=dict(color="#a78bfa", width=2, dash="dot"), name="Órbita larga"))
        fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(size=23, color="#ffd166",
                                 line=dict(color="white", width=1)), name="Estrella"))
        fig.add_trace(go.Scatter(x=[.9], y=[.44], mode="markers", marker=dict(size=10, color="#54e1e6"),
                                 name="Planeta A"))
        fig.add_trace(go.Scatter(x=[-1.6], y=[1.2], mode="markers", marker=dict(size=11, color="#a78bfa"),
                                 name="Planeta B"))
        fig.update_layout(**PLOT_LAYOUT, height=330, title="Dos escalas orbitales · esquema conceptual",
                          xaxis=dict(visible=False, scaleanchor="y", scaleratio=1),
                          yaxis=dict(visible=False), showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### ¿De dónde salen los datos?")
    x1, x2 = st.columns([1, 1])
    with x1:
        panel("NASA Exoplanet Archive",
              "Se ha utilizado la tabla <b>pscomppars</b>, que reúne parámetros planetarios y estelares "
              "procedentes de observaciones y estudios publicados.")
    with x2:
        panel("Variables utilizadas",
              "<b>Planeta:</b> radio, masa, densidad y excentricidad.<br>"
              "<b>Estrella:</b> temperatura, luminosidad, radio, masa, edad, metalicidad y gravedad.<br>"
              "<b>Sistema:</b> distancia a la Tierra.")
    st.markdown("")
    st.markdown('<div class="callout"><b>Objetivo:</b> construir un modelo capaz de clasificar exoplanetas '
                'en dos categorías orbitales utilizando información física disponible, sin introducir '
                'directamente el periodo orbital en las variables predictoras.</div>', unsafe_allow_html=True)

# --------------------- 02 VALOR Y APLICACIONES ----------------

elif page.startswith("02"):
    section_header("02", "Del dato a la decisión",
                   "El valor del proyecto no está solo en acertar una etiqueta: está en convertir muchas variables astronómicas en una señal fácil de interpretar.")
    st.markdown("### ¿Qué aporta una herramienta así?")
    cols = st.columns(3)
    with cols[0]:
        panel("01 · Priorización",
              "Ayuda a ordenar grandes catálogos y destacar objetos que merecen un análisis posterior.")
    with cols[1]:
        panel("02 · Exploración",
              "Permite detectar patrones entre propiedades planetarias y características de las estrellas anfitrionas.")
    with cols[2]:
        panel("03 · Apoyo al análisis",
              "Ofrece una estimación reproducible que complementa el trabajo de investigadores y analistas.")
    st.markdown("### Un posible flujo de uso")
    steps = [
        ("01", "Entrada", "Se incorporan las propiedades conocidas de un exoplaneta."),
        ("02", "Modelo", "El pipeline trata los valores ausentes y calcula una predicción."),
        ("03", "Resultado", "Se obtiene la categoría estimada y, si el modelo lo permite, una probabilidad."),
        ("04", "Decisión", "El especialista decide si prioriza el objeto para un estudio más detallado.")
    ]
    for n, title, desc in steps:
        st.markdown(
            f'<div class="panel" style="margin-bottom:10px;display:flex;gap:18px;align-items:center">'
            f'<div style="font:500 24px DM Mono;color:#54e1e6">{n}</div>'
            f'<div><b style="color:#f2f7ff">{title}</b><br><span style="color:#aebfd3">{desc}</span></div></div>',
            unsafe_allow_html=True
        )
    st.markdown("### ¿Dónde estaría el valor estratégico?")
    st.markdown("""
- **Eficiencia:** automatizar una primera clasificación de miles de registros.
- **Consistencia:** aplicar el mismo criterio estadístico a todos los objetos.
- **Escalabilidad:** volver a ejecutar el análisis cuando se incorporen nuevos registros.
- **Conocimiento:** ayudar a formular nuevas preguntas sobre las propiedades de los sistemas planetarios.
""")
    st.markdown('<div class="callout">Este prototipo es una herramienta de apoyo a la exploración científica, '
                'no un sustituto de la confirmación observacional ni de la interpretación de especialistas.</div>',
                unsafe_allow_html=True)

# ----------------------- 03 METODOLOGÍA -----------------------

elif page.startswith("03"):
    section_header("03", "Cómo se construyó el modelo",
                   "Un proceso reproducible: preparar los datos, evitar fugas de información, comparar algoritmos y comprobar qué patrones aparecen.")
    st.markdown("### El recorrido técnico")
    stages = [
        ("01", "Preparación", "Selección de 6.115 planetas y creación de la variable objetivo."),
        ("02", "Separación", "Entrenamiento y prueba agrupados por estrella anfitriona."),
        ("03", "Imputación", "Comparación de KNNImputer e IterativeImputer dentro de pipelines."),
        ("04", "Entrenamiento", "Cinco familias de modelos supervisados y búsqueda de hiperparámetros."),
        ("05", "Evaluación", "Accuracy, precision, recall, F1 y ROC-AUC."),
        ("06", "Exploración", "K-Means para descubrir agrupaciones sin usar la etiqueta.")
    ]
    cols = st.columns(3)
    for i, (n, title, desc) in enumerate(stages):
        with cols[i % 3]:
            st.markdown(
                f'<div class="panel" style="margin-bottom:14px;min-height:145px">'
                f'<div class="eyebrow">{n}</div><b style="color:#f2f7ff">{title}</b>'
                f'<p style="font-size:.88rem;margin-top:8px">{desc}</p></div>',
                unsafe_allow_html=True
            )

    st.markdown("### Decisiones metodológicas clave")
    left, right = st.columns(2, gap="large")
    with left:
        panel("Evitar información filtrada",
              "Se excluyó <b>pl_orbper</b> porque define la etiqueta. También se excluyó "
              "<b>pl_orbsmax</b> por su relación física directa con el periodo orbital. "
              "Se evitó repartir planetas de una misma estrella entre train y test.")
    with right:
        panel("Tratar los datos incompletos",
              "Se compararon dos imputadores. El preprocesamiento se mantuvo dentro del "
              "Pipeline para que cada transformación se aprendiese solo con los datos "
              "de entrenamiento de cada partición.")
    st.markdown("### Modelos evaluados")
    model_names = ["Decision Tree", "Random Forest", "Regresión Logística",
                   "SVM", "Gradient Boosting", "Voting Classifier"]
    st.markdown("".join([f'<span class="tag">{m}</span>' for m in model_names]), unsafe_allow_html=True)
    st.markdown("")
    st.markdown('<div class="callout"><b>Métrica prioritaria: Recall.</b> Se dio especial importancia '
                'a identificar los planetas de órbita corta, reduciendo los falsos negativos de la clase 1. '
                'Aun así, se analizaron también precisión, F1 y ROC-AUC para no evaluar el modelo con una sola cifra.</div>',
                unsafe_allow_html=True)
    st.markdown("### El bloque no supervisado")
    st.write("K-Means se entrenó únicamente con las 12 variables predictoras. La etiqueta `short_orbit` "
             "se utilizó después para interpretar los grupos, nunca para construirlos.")
    km1, km2, km3 = st.columns(3)
    with km1: kpi("K seleccionado", "2", "mayor Silhouette")
    with km2: kpi("Silhouette", "0,343", "separación moderada")
    with km3: kpi("V de Cramér", "0,104", "asociación débil con la etiqueta")

# ----------------------- 04 RESULTADOS ------------------------

elif page.startswith("04"):
    section_header("04", "Resultados: ¿qué hemos conseguido?",
                   "Las métricas muestran distintos equilibrios entre detectar órbitas cortas, acertar las predicciones y separar ambas clases.")
    best_recall = METRICS.loc[METRICS["Recall"].idxmax()]
    best_auc = METRICS.loc[METRICS["ROC-AUC"].idxmax()]
    best_accuracy = METRICS.loc[METRICS["Accuracy"].idxmax()]
    a, b, c = st.columns(3)
    with a: kpi("Mayor recall", f'{best_recall["Recall"]:.2f}%', "SVM · KNN")
    with b: kpi("Mayor ROC-AUC", f'{best_auc["ROC-AUC"]:.2f}%', "Voting Soft")
    with c: kpi("Mayor accuracy", f'{best_accuracy["Accuracy"]:.2f}%', "Gradient Boosting · Iterative")

    st.markdown("### Comparativa de modelos")
    metric_choice = st.selectbox("Selecciona la métrica que quieres comparar",
                                 ["Recall", "Accuracy", "Precision", "F1", "ROC-AUC"])
    plot_df = METRICS.dropna(subset=[metric_choice]).sort_values(metric_choice, ascending=True)
    fig = px.bar(plot_df, x=metric_choice, y="Modelo", orientation="h",
                 text=metric_choice, title=f"Rendimiento en test · {metric_choice}",
                 color=metric_choice, color_continuous_scale=["#6254a8", "#54e1e6"])
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside", cliponaxis=False)
    fig.update_layout(**PLOT_LAYOUT, height=520, coloraxis_showscale=False,
                      xaxis=dict(title="Porcentaje", range=[0, min(100, plot_df[metric_choice].max()+12)]),
                      yaxis=dict(title=""))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Ver tabla completa de métricas"):
        styled = METRICS.copy()
        for col in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]:
            styled[col] = styled[col].map(lambda x: "—" if pd.isna(x) else f"{x:.2f}%")
        st.dataframe(styled, use_container_width=True, hide_index=True)

    st.markdown("### ¿Qué variables ayudan más?")
    imp_method = st.radio("Importancia por permutación (medida sobre Recall)",
                          ["Gradient Boosting", "Random Forest"], horizontal=True)
    imp = IMPORTANCE_GB if imp_method == "Gradient Boosting" else IMPORTANCE_RF
    imp = imp.sort_values("Importancia", ascending=True)
    imp["Nombre"] = imp["Variable"].map(FEATURE_LABELS)
    fig2 = px.bar(imp, x="Importancia", y="Nombre", orientation="h",
                  title=f"Permutation Importance · {imp_method}",
                  color="Importancia", color_continuous_scale=["#a78bfa", "#54e1e6"])
    fig2.update_layout(**PLOT_LAYOUT, height=440, coloraxis_showscale=False,
                       xaxis_title="Cambio medio en Recall al permutar la variable",
                       yaxis_title="")
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Un valor mayor indica que alterar esa variable perjudica más al Recall. "
               "Los valores negativos pueden aparecer por ruido o redundancia entre variables.")


    # ----------- INTERPRETACIÓN DE K-MEANS -----------

    st.markdown("---")
    st.markdown("### ¿Qué patrones descubre K-Means?")
    st.markdown(
        "A diferencia de los modelos supervisados, K-Means no utiliza la variable "
        "`short_orbit` para aprender. Agrupa los planetas según la similitud de sus "
        "características físicas y estelares."
    )

    km_left, km_right = st.columns(2, gap="large")

    with km_left:
        panel(
            "Cluster 0 · Planetas más compactos",
            "Este grupo presenta, en términos generales, planetas de menor "
            "<b>radio</b> y <b>masa</b>, junto con una <b>densidad mayor</b>."
        )

    with km_right:
        panel(
            "Cluster 1 · Planetas de mayor tamaño",
            "Este grupo reúne planetas con un <b>radio</b> y una <b>masa mayores</b>, "
            "una <b>densidad menor</b> y una <b>excentricidad orbital más elevada</b>."
        )

    st.markdown("#### Variables que ayudan a diferenciar los grupos")

    km_features = pd.DataFrame({
        "Variable": [
            "pl_rade", "pl_bmasse", "pl_dens", "pl_orbeccen"
        ],
        "Nombre": [
            "Radio del planeta",
            "Masa del planeta",
            "Densidad del planeta",
            "Excentricidad orbital"
        ],
        "Patrón observado": [
            "Mayor en el Cluster 1",
            "Mayor en el Cluster 1",
            "Mayor en el Cluster 0",
            "Mayor en el Cluster 1"
        ]
    })

    st.dataframe(km_features, use_container_width=True, hide_index=True)

    st.markdown(
        '<div class="callout"><b>Interpretación:</b> K-Means identifica dos perfiles '
        'de planetas diferenciados principalmente por su tamaño, masa, densidad y '
        'excentricidad. Estos grupos describen similitudes en las características '
        'de los planetas, pero no representan directamente las categorías de órbita '
        'corta y larga.</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Las diferencias descritas son tendencias generales observadas al analizar "
        "los clusters, no reglas que se cumplan para todos los planetas."
    )

    # ----------- LECTURA EJECUTIVA -----------

    st.markdown("### Lectura ejecutiva")
    r1, r2 = st.columns(2)
    with r1:
        panel("El modelo según la prioridad",
              "<b>SVM + KNN</b> destaca cuando la prioridad es el recall. "
              "<b>Gradient Boosting + Iterative</b> ofrece el mejor equilibrio individual "
              "en las métricas principales.")
    with r2:
        panel("El insight principal",
              "<b>pl_rade</b> (radio planetario) aparece como la variable más influyente "
              "de forma consistente. Las importancias describen utilidad predictiva, "
              "no causalidad.")

# ---------------------- 05 DEMO INTERACTIVA -------------------

elif page.startswith("05"):
    section_header("05", "Pon el modelo a prueba",
                   "Simula el uso de la herramienta: introduce las propiedades de un exoplaneta y observa la clasificación estimada.")
    model, error = get_model()
    if model is None:
        st.error(error)
        st.info("Guarda el Pipeline entrenado como `modelo_exoplanetas_svm_knn.pkl` en la misma carpeta que app.py.")
    else:
        st.success("Modelo cargado correctamente · Pipeline SVM + KNN")
        st.markdown("### 1. Introduce las características del sistema")
        st.caption("Los valores iniciales son ejemplos editables para probar la interfaz; no representan un planeta real concreto.")
        with st.form("planet_form"):
            left, right, third = st.columns(3)
            values = {}
            with left:
                st.markdown("**Propiedades del planeta**")
                values["pl_rade"] = st.number_input("Radio (radios terrestres)", min_value=0.01, max_value=100.0, value=1.5, step=0.1)
                values["pl_bmasse"] = st.number_input("Masa (masas terrestres)", min_value=0.01, max_value=10000.0, value=3.0, step=0.5)
                values["pl_dens"] = st.number_input("Densidad (g/cm³)", min_value=0.01, max_value=100.0, value=5.0, step=0.1)
                values["pl_orbeccen"] = st.number_input("Excentricidad orbital", min_value=0.0, max_value=1.0, value=0.05, step=0.01)
            with right:
                st.markdown("**Propiedades de la estrella**")
                values["st_teff"] = st.number_input("Temperatura (K)", min_value=500.0, max_value=50000.0, value=5800.0, step=100.0)
                values["st_lum"] = st.number_input("Luminosidad (log solar)", min_value=-10.0, max_value=10.0, value=0.0, step=0.1)
                values["st_rad"] = st.number_input("Radio estelar (radios solares)", min_value=0.01, max_value=100.0, value=1.0, step=0.1)
                values["st_mass"] = st.number_input("Masa estelar (masas solares)", min_value=0.01, max_value=100.0, value=1.0, step=0.1)
            with third:
                st.markdown("**Otras características**")
                values["st_age"] = st.number_input("Edad estelar (Gyr)", min_value=0.0, max_value=20.0, value=4.5, step=0.1)
                values["st_met"] = st.number_input("Metalicidad estelar", min_value=-5.0, max_value=5.0, value=0.0, step=0.1)
                values["st_logg"] = st.number_input("Gravedad superficial (log g)", min_value=-2.0, max_value=8.0, value=4.4, step=0.1)
                values["sy_dist"] = st.number_input("Distancia (parsecs)", min_value=0.01, max_value=100000.0, value=50.0, step=1.0)
            submitted = st.form_submit_button("🚀 CLASIFICAR EXOPLANETA", use_container_width=True)

        if submitted:
            input_df = pd.DataFrame([[values[col] for col in FEATURES]], columns=FEATURES)
            try:
                prediction = int(model.predict(input_df)[0])
                st.markdown("---")
                st.markdown("### 2. Resultado del análisis")
                out1, out2 = st.columns([.85, 1.15], gap="large")
                with out1:
                    if prediction == 1:
                        st.markdown('<div class="panel"><div class="eyebrow">CLASIFICACIÓN ESTIMADA</div>'
                                    '<div style="font-size:2rem;font-weight:800;color:#54e1e6">ÓRBITA CORTA</div>'
                                    '<p>El modelo clasifica este objeto en la clase 1: periodo orbital ≤ 10 días.</p>'
                                    '</div>', unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="panel"><div class="eyebrow">CLASIFICACIÓN ESTIMADA</div>'
                                    '<div style="font-size:2rem;font-weight:800;color:#a78bfa">ÓRBITA LARGA</div>'
                                    '<p>El modelo clasifica este objeto en la clase 0: periodo orbital > 10 días.</p>'
                                    '</div>', unsafe_allow_html=True)
                    st.caption("La clasificación es una estimación estadística, no una medición del periodo orbital.")
                with out2:
                    if hasattr(model, "predict_proba"):
                        probability = float(model.predict_proba(input_df)[0][1])
                        st.plotly_chart(make_gauge(probability), use_container_width=True)
                        st.caption("Probabilidad estimada para la clase 1. No debe interpretarse automáticamente como una probabilidad física perfectamente calibrada.")
                    else:
                        st.info("El modelo no proporciona probabilidades; se muestra únicamente la clase predicha.")
                with st.expander("Ver datos enviados al modelo"):
                    st.dataframe(input_df, use_container_width=True)
            except Exception as exc:
                st.error(f"Error al realizar la predicción: {exc}")
                st.warning("Comprueba que el Pipeline guardado fue entrenado con las mismas 12 variables y nombres.")

        st.markdown("---")
        st.markdown("### 3. Clasificación de muchos planetas")
        st.write("También puedes cargar un CSV con las 12 variables predictoras para obtener predicciones en lote.")
        uploaded = st.file_uploader("Sube un CSV con las columnas del modelo", type=["csv"], key="batch_csv")
        if uploaded is not None:
            try:
                batch = pd.read_csv(uploaded)
                missing = [c for c in FEATURES if c not in batch.columns]
                if missing:
                    st.error("Faltan estas columnas: " + ", ".join(missing))
                else:
                    batch_features = batch[FEATURES].copy()
                    batch_predictions = model.predict(batch_features)
                    result = batch.copy()
                    result["prediccion_short_orbit"] = batch_predictions.astype(int)
                    result["clasificacion"] = result["prediccion_short_orbit"].map(
                        {0: "Órbita larga", 1: "Órbita corta"}
                    )
                    if hasattr(model, "predict_proba"):
                        result["probabilidad_orbita_corta"] = model.predict_proba(batch_features)[:, 1]
                    st.success(f"Predicciones realizadas: {len(result):,} planetas")
                    st.dataframe(result.head(100), use_container_width=True)
                    csv_bytes = result.to_csv(index=False).encode("utf-8")
                    st.download_button("⬇️ Descargar resultados CSV", csv_bytes,
                                       file_name="predicciones_exoplanetas.csv",
                                       mime="text/csv")
            except Exception as exc:
                st.error(f"No se ha podido procesar el archivo: {exc}")

# ------------------- 06 LIMITACIONES Y FUTURO -----------------

elif page.startswith("06"):
    section_header("06", "Lo que queda por explorar",
                   "Un buen modelo no solo explica lo que sabe hacer: también deja claras sus fronteras y cómo podría evolucionar.")
    st.markdown("### Limitaciones actuales")
    l1, l2 = st.columns(2, gap="large")
    with l1:
        panel("Datos observacionales",
              "El archivo puede contener valores ausentes, mediciones con distinta precisión "
              "y sesgos de detección. Los exoplanetas conocidos no representan necesariamente "
              "toda la población existente.")
        st.markdown("")
        panel("Definición de la etiqueta",
              "El límite de 10 días es una decisión del proyecto. Si se cambia, también "
              "cambiarán las clases y posiblemente el rendimiento.")
    with l2:
        panel("Evaluación",
              "El conjunto de prueba se consultó durante la comparación y el análisis de variables. "
              "Una evaluación independiente adicional permitiría estimar mejor la generalización.")
        st.markdown("")
        panel("Interpretabilidad",
              "Las importancias muestran asociaciones predictivas, no causas. Además, las variables "
              "correlacionadas pueden repartirse la importancia.")
    st.markdown("### Hoja de ruta")
    roadmap = [
        ("01", "Validación más robusta", "Validación cruzada agrupada anidada y un test final independiente."),
        ("02", "Más información", "Incorporar nuevas observaciones y variables físicas relevantes."),
        ("03", "Mejor calibración", "Estudiar calibración de probabilidades y umbral de decisión."),
        ("04", "Despliegue", "Automatizar la actualización del catálogo y registrar versiones del modelo.")
    ]
    for n, title, desc in roadmap:
        st.markdown(
            f'<div class="panel" style="margin-bottom:10px;display:flex;gap:16px">'
            f'<div style="font:500 22px DM Mono;color:#a78bfa">{n}</div>'
            f'<div><b style="color:#f3f7ff">{title}</b><br><span style="color:#aebfd3">{desc}</span></div>'
            f'</div>', unsafe_allow_html=True
        )
    st.markdown("### Viabilidad de implementación")
    v1, v2, v3 = st.columns(3)
    with v1:
        panel("Coste inicial",
              "Prototipo ligero: Python, Streamlit y un modelo ya entrenado. No requiere infraestructura compleja para una demostración.")
    with v2:
        panel("Escalabilidad",
              "Puede procesar nuevos CSV y evolucionar hacia una aplicación conectada a una fuente de datos actualizada.")
    with v3:
        panel("Retorno esperado",
              "El valor potencial estaría en ahorrar tiempo de exploración y priorizar análisis. No se calcula un ROI económico sin datos reales de costes y ahorro.")
    st.markdown("")
    st.markdown('<div class="callout"><b>Mensaje final:</b> el aprendizaje automático no sustituye al análisis astronómico; '
                'lo complementa, ayudando a encontrar patrones y a explorar grandes catálogos de forma sistemática.</div>',
                unsafe_allow_html=True)
    st.markdown("")
    st.markdown('<div style="text-align:center;padding:25px 0 10px">'
                '<div class="eyebrow">EXOPLANET LAB · FIN DE LA PRESENTACIÓN</div>'
                '<div style="font-size:2.4rem;font-weight:800;letter-spacing:-.06em">'
                'MÁS DATOS. <span class="gradient-text">MÁS PREGUNTAS.</span></div>'
                '<div class="small-muted">Gracias por vuestra atención.</div></div>',
                unsafe_allow_html=True)


# Planeta ambiental: gira en función del desplazamiento vertical (Chrome/Edge recientes).
st.markdown(
    '<div class="scroll-planet"><div class="mini-sphere"></div></div>',
    unsafe_allow_html=True
)

# --------------------------- FOOTER ---------------------------

st.markdown("---")
st.markdown(
    '<div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap">'
    '<span class="small-muted">🪐 EXOPLANET LAB · Clasificación de periodos orbitales</span>'
    '<span class="small-muted">NASA Exoplanet Archive · Proyecto de Machine Learning</span>'
    '</div>',
    unsafe_allow_html=True
)
