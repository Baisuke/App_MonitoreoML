# -*- coding: utf-8 -*-
"""
Centro de Monitoreo Meteorológico — Australia (Fase 2: Streamlit, inferencia en vivo).
Ejecutar:  streamlit run app.py
"""
import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

import model_utils as mu

st.set_page_config(page_title="Monitoreo Meteorológico — Australia",
                   page_icon="🛰️", layout="wide")

# ---------------- estilo ----------------
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Instrument+Serif&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#0b1220; --bg-2:#0e1729;
    --panel:#111c33; --panel-2:#162543; --line:#1f3358; --line-2:#2a4773;
    --ink:#eef1f8; --ink-2:#c3cee0; --muted:#8a9bb4;
    --amber:#f5b042; --green:#5fbf8a; --red:#ea6a6a; --blue:#6aa6d6;
    --r-lg:18px; --r-md:12px;
  }
  .stApp {
    background:
      radial-gradient(1200px 600px at 80% -10%, rgba(245,176,66,.06), transparent 60%),
      radial-gradient(900px 500px at -10% 110%, rgba(106,166,214,.06), transparent 60%),
      var(--bg);
  }
  html, body, .stApp, [class*="css"] { font-family:'Inter',system-ui,sans-serif !important; }
  .block-container { padding-top:1.5rem; padding-bottom:1rem; max-width:1480px; }
  h1,h2,h3,h4,p,span,label,div { color:var(--ink); }
  .muted{ color:var(--muted); font-size:12px; letter-spacing:.04em; }
  .eyebrow{
    font-size:11px; letter-spacing:.18em; text-transform:uppercase;
    color:var(--amber); font-weight:600;
    display:inline-flex; align-items:center; gap:8px; margin-bottom:6px;
  }
  .eyebrow .pulse{
    width:7px;height:7px;border-radius:50%;background:var(--amber);
    box-shadow:0 0 0 0 rgba(245,176,66,.6); animation:pulse 2s infinite;
  }
  @keyframes pulse{
    0%{box-shadow:0 0 0 0 rgba(245,176,66,.55)}
    70%{box-shadow:0 0 0 10px rgba(245,176,66,0)}
    100%{box-shadow:0 0 0 0 rgba(245,176,66,0)}
  }
  .h-title{
    font-family:'Instrument Serif',serif !important; font-weight:400;
    font-size:32px; letter-spacing:-.01em; line-height:1.1;
  }
  .h-title em { color:var(--amber); font-style:italic; }
  .panel {
    background:var(--panel); border:1px solid var(--line);
    border-radius:var(--r-lg); padding:20px;
    box-shadow:0 20px 60px -20px rgba(8,15,30,.7), 0 4px 12px rgba(8,15,30,.4);
    transition:border-color .25s;
  }
  .panel:hover{ border-color:var(--line-2); }
  .big {
    font-family:'Instrument Serif',serif !important; font-weight:400;
    font-size:78px; line-height:1; letter-spacing:-.03em;
    font-variant-numeric:tabular-nums;
  }
  .state {
    font-size:13px; font-weight:700; letter-spacing:.14em; text-transform:uppercase;
  }
  .a-green{
    background:linear-gradient(135deg,rgba(95,191,138,.10),var(--panel) 55%);
    box-shadow:inset 4px 0 0 0 var(--green), 0 20px 60px -20px rgba(8,15,30,.7);
  }
  .a-amber{
    background:linear-gradient(135deg,rgba(245,176,66,.12),var(--panel) 55%);
    box-shadow:inset 4px 0 0 0 var(--amber), 0 20px 60px -20px rgba(8,15,30,.7);
  }
  .a-red{
    background:linear-gradient(135deg,rgba(234,106,106,.14),var(--panel) 55%);
    box-shadow:inset 4px 0 0 0 var(--red), 0 20px 60px -20px rgba(8,15,30,.7);
  }
  .zone-chip{
    background:rgba(245,176,66,.10); color:var(--amber);
    padding:3px 10px; border-radius:999px; font-size:11px; font-weight:600;
    letter-spacing:.04em; margin-left:8px;
  }
  .sect-label{
    font-size:10px; letter-spacing:.16em; text-transform:uppercase;
    color:var(--muted); font-weight:600;
  }
  /* régimen video hero */
  .regime-card{
    background:var(--panel); border:1px solid var(--line);
    border-radius:var(--r-lg); overflow:hidden; margin-top:14px;
    box-shadow:0 20px 60px -20px rgba(8,15,30,.7);
  }
  .regime-video{ position:relative; width:100%; aspect-ratio:16/9; background:#050a15; overflow:hidden; }
  .regime-video video{
    position:absolute; inset:0; width:100%; height:100%;
    object-fit:cover; display:block;
  }
  .regime-video::after{
    content:""; position:absolute; inset:0; pointer-events:none;
    background:linear-gradient(180deg,
      rgba(11,18,32,.35) 0%, rgba(11,18,32,0) 30%,
      rgba(11,18,32,0) 50%, rgba(11,18,32,.88) 100%);
  }
  .live-tag{
    position:absolute; top:12px; right:12px; z-index:2;
    background:rgba(11,18,32,.65); backdrop-filter:blur(8px);
    border:1px solid rgba(255,255,255,.12); border-radius:999px;
    padding:5px 11px 5px 9px; font-size:10px; font-weight:700;
    letter-spacing:.14em; color:var(--ink);
    display:inline-flex; align-items:center; gap:7px;
  }
  .live-tag i{
    width:6px;height:6px;border-radius:50%;background:var(--red);
    animation:pulse-red 1.6s infinite;
  }
  @keyframes pulse-red{
    0%,100%{opacity:1; box-shadow:0 0 0 0 rgba(234,106,106,.7)}
    50%{opacity:.65; box-shadow:0 0 0 6px rgba(234,106,106,0)}
  }
  .regime-badge{
    position:absolute; top:12px; left:12px; z-index:2;
    background:rgba(11,18,32,.65); backdrop-filter:blur(8px);
    border:1px solid rgba(255,255,255,.12); border-radius:8px;
    padding:6px 11px; font-size:11px; font-weight:700;
    letter-spacing:.06em; color:var(--ink);
    display:inline-flex; align-items:center; gap:8px;
  }
  .regime-badge .dot{width:8px;height:8px;border-radius:50%;background:var(--amber)}
  .regime-overlay{
    position:absolute; left:18px; right:18px; bottom:14px; z-index:2;
  }
  .regime-overlay .name{
    font-family:'Instrument Serif',serif; font-weight:400;
    font-size:24px; letter-spacing:-.01em; line-height:1.1;
    text-shadow:0 2px 12px rgba(0,0,0,.6);
  }
  .regime-overlay .rate{
    font-size:11px; color:var(--ink-2); letter-spacing:.04em;
    text-shadow:0 2px 8px rgba(0,0,0,.6); margin-top:4px;
  }
  .regime-overlay .rate b{ color:var(--amber); font-weight:700; font-variant-numeric:tabular-nums; font-size:13px; }

  [data-testid="stMetricValue"]{
    color:var(--amber) !important;
    font-family:'Instrument Serif',serif !important; font-weight:400 !important;
    font-size:32px !important; letter-spacing:-.02em !important;
  }
  [data-testid="stMetricLabel"]{
    color:var(--muted) !important; font-size:11px !important;
    letter-spacing:.06em !important;
  }
  .stButton>button{
    border-radius:8px; border:1px solid var(--line-2);
    background:var(--bg-2); color:var(--ink);
    font-weight:600; transition:all .2s;
  }
  .stButton>button:hover{ background:var(--panel-2); border-color:var(--amber); color:var(--ink); }
  section[data-testid="stSidebar"]{ background:var(--bg-2); border-right:1px solid var(--line); }
</style>
""", unsafe_allow_html=True)


# ---------------- carga (cacheada) ----------------
@st.cache_resource
def _load():
    art = mu.cargar_modelo()
    df = mu.cargar_datos()
    return art, df

@st.cache_data
def _ventana(ini, fin):
    _, df = _load()
    w = df[(df['Date'] >= ini) & (df['Date'] <= fin)].copy()
    fechas = sorted(w['Date'].dropna().unique())
    return w, [pd.Timestamp(d) for d in fechas]

@st.cache_data
def _referencia():
    _, df = _load()
    return mu.referencia(df)

art, _df = _load()
ref = _referencia()
WIN_INI, WIN_FIN = "2016-06-01", "2016-08-31"
win, fechas = _ventana(WIN_INI, WIN_FIN)
N = len(fechas)
estaciones = sorted([l for l in win['Location'].unique() if l in mu.COORDS])

# ---------------- estado ----------------
ss = st.session_state
ss.setdefault('day', 0)
ss.setdefault('playing', False)
ss.setdefault('station', 'Melbourne' if 'Melbourne' in estaciones else estaciones[0])

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("⚙️ Controles")
    ss.station = st.selectbox("Estación", estaciones, index=estaciones.index(ss.station))
    c1, c2 = st.columns(2)
    if c1.button("▶ Reproducir" if not ss.playing else "⏸ Pausar", use_container_width=True):
        ss.playing = not ss.playing
    if c2.button("⟲ Reiniciar", use_container_width=True):
        ss.day = 0; ss.playing = False
    vel = st.slider("Velocidad", 1, 10, 4)
    ss.day = st.slider("Día", 0, N-1, ss.day)
    umbral = st.slider("Umbral de alerta (%)", 30, 90, 60, 5) / 100
    st.caption(f"Modelo clasificación: **{art['nombre_clf']}**")
    st.caption(f"Modelo regresión: **{art['nombre_reg']}**")
    st.caption("Inferencia en vivo sobre el `.pkl` · ventana jun–ago 2016")

fecha_actual = fechas[ss.day]

# ---------------- INFERENCIA EN VIVO ----------------
# (a) todas las estaciones para el día actual -> mapa + KPIs
hoy = win[win['Date'] == fecha_actual].copy()
hoy = hoy[hoy['Location'].isin(mu.COORDS)].reset_index(drop=True)
pred_hoy = mu.predecir(hoy, art, ref)
hoy = pd.concat([hoy[['Location']], pred_hoy], axis=1)
hoy['lat'] = hoy['Location'].map(lambda l: mu.COORDS[l][0])
hoy['lon'] = hoy['Location'].map(lambda l: mu.COORDS[l][1])

def nivel(p):
    return 'Alta ≥60%' if p >= 0.6 else ('Media 30–60%' if p >= 0.3 else 'Baja <30%')
hoy['nivel'] = hoy['prob'].map(nivel)

# (b) estación seleccionada, serie hasta el día actual
sub = win[(win['Location'] == ss.station) & (win['Date'] <= fecha_actual)].sort_values('Date')
pred_sub = mu.predecir(sub, art, ref)
serie = pd.DataFrame({'Fecha': sub['Date'].values,
                      'Prob': (pred_sub['prob'].values * 100).round(1),
                      'mm': pred_sub['mm'].values.round(1)})
fila = hoy[hoy['Location'] == ss.station]
p_sel = float(fila['prob'].iloc[0]) if len(fila) else 0.0
mm_sel = float(fila['mm'].iloc[0]) if len(fila) else 0.0
c_sel = int(fila['cluster'].iloc[0]) if len(fila) else 0
real_row = sub.iloc[-1] if len(sub) else None
real_txt = "s/d"
if real_row is not None and pd.notna(real_row.get('RainTomorrow')):
    real_txt = "Llovió" if real_row['RainTomorrow'] == 'Yes' else "No llovió"

# ---------------- HEADER ----------------
st.markdown(f"""
<div class='eyebrow'><span class='pulse'></span>Monitoreo en vivo · Australia</div>
<div class='h-title'>Centro de operaciones <em>meteorológicas</em></div>
<p class='muted' style='margin-top:6px;max-width:60ch'>
  Inferencia en vivo del modelo entrenado en la Entrega 3.
  Fecha simulada <b style='color:var(--ink);font-variant-numeric:tabular-nums'>{fecha_actual.strftime('%Y-%m-%d')}</b>
  · día {ss.day+1} de {N}.
</p>
""", unsafe_allow_html=True)
st.progress((ss.day) / (N - 1))

izq, der = st.columns([1, 1.25], gap="medium")

# ---------------- IZQUIERDA ----------------
with izq:
    cls = 'a-red' if p_sel >= umbral else ('a-amber' if p_sel >= 0.3 else 'a-green')
    estado_color = 'var(--red)' if p_sel >= umbral else ('var(--amber)' if p_sel >= 0.3 else 'var(--green)')
    estado = 'Alerta de lluvia' if p_sel >= umbral else ('Precaución' if p_sel >= 0.3 else 'Sin alerta')
    st.markdown(f"""
    <div class="panel {cls}">
      <div class="muted" style='display:flex;align-items:center;gap:6px'>
        <b style='color:var(--ink-2);font-size:13px;font-weight:500'>{ss.station}</b>
        <span class='zone-chip'>{mu.ZONA.get(ss.station,'')}</span>
      </div>
      <div class="big" style='margin-top:8px'>{p_sel*100:.0f}<span style='font-size:38px;color:var(--muted)'>%</span></div>
      <div class="state" style='color:{estado_color};margin-top:4px'>{estado}</div>
      <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:18px;
                  margin-top:20px;padding-top:18px;border-top:1px solid var(--line)">
        <div>
          <div class='sect-label'>Lluvia estimada</div>
          <b style='font-size:18px;color:var(--ink);font-variant-numeric:tabular-nums;font-weight:600'>{mm_sel:.1f} mm</b>
        </div>
        <div>
          <div class='sect-label'>Predicción mañana</div>
          <b style='font-size:18px;color:var(--ink);font-weight:600'>{'Sí' if p_sel>=0.5 else 'No'}</b>
        </div>
        <div>
          <div class='sect-label'>Realidad histórica</div>
          <b style='font-size:18px;color:var(--ink);font-weight:600'>{real_txt}</b>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='sect-label' style='margin-top:18px;margin-bottom:6px'>"
                "Serie de tiempo · probabilidad y mm</div>", unsafe_allow_html=True)
    base = go.Figure()
    base.add_bar(x=serie['Fecha'], y=serie['mm'], name='mm estimados',
                 marker_color='rgba(106,166,214,.45)', yaxis='y2')
    base.add_scatter(x=serie['Fecha'], y=serie['Prob'], name='Prob. lluvia (%)',
                     line=dict(color='#f5b042', width=2.5, shape='spline'))
    base.update_layout(height=240, margin=dict(l=0, r=0, t=10, b=0),
                       paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                       font=dict(color='#8a9bb4', family='Inter'),
                       legend=dict(orientation='h', y=1.18, font=dict(size=11)),
                       yaxis=dict(title='Prob %', range=[0, 100], gridcolor='#1f3358',
                                  zerolinecolor='#1f3358'),
                       yaxis2=dict(overlaying='y', side='right', range=[0, 30], showgrid=False))
    st.plotly_chart(base, use_container_width=True, config={'displayModeBar': False})

    cl = mu.CLUSTERS[c_sel]
    cluster_colors = {0:'#7fb069', 1:'#f5b042', 2:'#caa15a', 3:'#6aa6d6'}
    dot_color = cluster_colors.get(c_sel, '#f5b042')

    import os, base64
    @st.cache_data(show_spinner=False)
    def _video_b64(nombre):
        p = os.path.join(mu.VIDEO_DIR, nombre)
        if not os.path.exists(p):
            return None
        return base64.b64encode(open(p, 'rb').read()).decode()

    _b64 = _video_b64(cl['video'])
    if _b64:
        st.markdown(f"""
        <div class="regime-card">
          <div class="regime-video">
            <span class="live-tag"><i></i>EN VIVO</span>
            <span class="regime-badge"><span class="dot" style="background:{dot_color}"></span>C{c_sel}</span>
            <video autoplay loop muted playsinline preload="auto"
                   src="data:video/mp4;base64,{_b64}"></video>
            <div class="regime-overlay">
              <div class="name">{cl['name']}</div>
              <div class="rate">Tasa histórica de lluvia · <b>{cl['rate']}%</b></div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="panel" style="margin-top:14px">
          <div class='sect-label'>Régimen meteorológico del día</div>
          <div style="font-size:22px;font-weight:600;margin-top:6px;
                      font-family:'Instrument Serif',serif">C{c_sel} · {cl['name']}</div>
          <div class="muted" style='margin-top:4px'>Tasa histórica de lluvia: {cl['rate']}%</div>
          <div class='muted' style='margin-top:10px;color:var(--red)'>⚠ Falta el video: <code>web/videos/{cl['video']}</code></div>
        </div>""", unsafe_allow_html=True)

# ---------------- DERECHA: MAPA ----------------
with der:
    st.markdown("<div class='sect-label'>Mapa de estaciones · estado de alerta</div>",
                unsafe_allow_html=True)
    cmap = {'Baja <30%': '#5fbf8a', 'Media 30–60%': '#f5b042', 'Alta ≥60%': '#ea6a6a'}
    fig = go.Figure()
    for nv, col in cmap.items():
        d = hoy[hoy['nivel'] == nv]
        fig.add_trace(go.Scattergeo(
            lon=d['lon'], lat=d['lat'], mode='markers', name=nv,
            marker=dict(size=11, color=col, line=dict(width=0.5, color='#0b1220')),
            text=d['Location'] + ' · ' + (d['prob']*100).round(0).astype(int).astype(str) + '%',
            hoverinfo='text'))
    fsel = hoy[hoy['Location'] == ss.station]
    if len(fsel):
        fig.add_trace(go.Scattergeo(lon=fsel['lon'], lat=fsel['lat'], mode='markers',
            name='Seleccionada', marker=dict(size=20, color='rgba(0,0,0,0)',
            line=dict(width=2.5, color='#f5b042')), hoverinfo='skip', showlegend=False))
    fig.update_geos(lataxis_range=[-44, -9], lonaxis_range=[112, 155],
                    showcountries=True, countrycolor='#2a4773',
                    showland=True, landcolor='#162543', showocean=True, oceancolor='#0b1220',
                    showframe=False, bgcolor='rgba(0,0,0,0)', resolution=50)
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0),
                      paper_bgcolor='rgba(0,0,0,0)',
                      font=dict(color='#8a9bb4', family='Inter'),
                      legend=dict(orientation='h', y=0.02, x=0.5, xanchor='center',
                                  bgcolor='rgba(14,28,51,.7)', font=dict(size=11)))
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

    n_alert = int((hoy['prob'] >= umbral).sum())
    avg = hoy['prob'].mean() * 100
    n_rain = int((hoy['prob'] >= 0.5).sum())
    k1, k2, k3 = st.columns(3)
    k1.metric("Estaciones en alerta", f"{n_alert}")
    k2.metric("Prob. promedio nacional", f"{avg:.0f}%")
    k3.metric("Lloverá mañana (Sí)", f"{n_rain}")

# ---------------- loop de reproducción ----------------
if ss.playing:
    time.sleep(1.1 - vel * 0.1)
    ss.day = (ss.day + 1) % N
    st.rerun()
