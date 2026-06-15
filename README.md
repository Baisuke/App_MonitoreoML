# App de Monitoreo Meteorológico — Australia

Aplicación de **monitoreo en tiempo real (simulado)** que usa el modelo entrenado
(`mejor_modelo.pkl`) de la Entrega 3 para predecir lluvia, estimar milímetros y
clasificar el régimen meteorológico de cada estación, mostrando todo en un panel
tipo "centro de operaciones".

El feed simula un flujo diario: reproduce las predicciones que el modelo generó
sobre la ventana **junio–agosto 2016** (invierno australiano), avanzando día a día.

---

## Contenido

```
App_Monitoreo/
├── web/
│   ├── index.html        ← FASE 1: página web estática (doble clic)
│   └── data.js           ← datos generados por el modelo (no editar a mano)
├── app.py                ← FASE 2: app Streamlit (inferencia en vivo)
├── model_utils.py        ← carga del modelo + preprocesamiento reutilizable
├── .streamlit/config.toml← tema oscuro de la app Streamlit
├── requirements.txt      ← dependencias de la Fase 2
├── generar_feed.py       ← regenera web/data.js desde el modelo + CSV
├── mejor_modelo.pkl      ← modelo entrenado (clasificación, regresión, clustering)
├── weatherAUS.csv        ← dataset (para estadísticas de imputación)
├── Usar_Modelo.ipynb     ← notebook que muestra cómo cargar y usar el .pkl
└── README.md
```

---

## Fase 1 — Página web estática (lista ✅)

**Cómo abrirla:** haz **doble clic en `web/index.html`**. No requiere instalar nada
ni conexión a internet: funciona en cualquier navegador.

**Qué muestra (4 paneles):**

1. **Alerta de lluvia en vivo** — probabilidad de lluvia mañana de la estación
   seleccionada, con banner de color (verde &lt;30% · ámbar 30–60% · rojo ≥60%),
   milímetros estimados y predicción Sí/No.
2. **Serie de tiempo** — evolución de la probabilidad (línea) y los mm estimados
   (barras) a medida que avanza la simulación.
3. **Régimen meteorológico del día** — a cuál de los 4 regímenes (clusters)
   pertenece el día, su tasa histórica de lluvia y la distribución acumulada.
4. **Mapa de estaciones** — las 49 estaciones sobre el mapa de Australia,
   coloreadas por nivel de alerta, con KPIs nacionales (estaciones en alerta,
   probabilidad promedio, cuántas lloverán).

**Controles:** selector de estación, ▶ Reproducir / ⏸ Pausar, ⟲ Reiniciar y
control de velocidad. También puedes hacer clic en cualquier punto del mapa para
seleccionar esa estación.

**Regenerar los datos** (opcional, si cambias el modelo o la ventana de fechas):

```bash
python generar_feed.py
```

---

## Fase 2 — App Streamlit con inferencia en vivo (lista ✅)

A diferencia de la Fase 1 (que reproduce predicciones guardadas), esta versión
**corre el modelo en tiempo real**: en cada paso de la simulación toma las
observaciones del día y ejecuta el `.pkl` (clasificación + regresión + clustering)
en vivo.

**Cómo ejecutarla:**

```bash
cd App_Monitoreo
pip install -r requirements.txt      # solo la primera vez
streamlit run app.py
```

Se abre en el navegador (http://localhost:8501). Mismos 4 paneles que la Fase 1,
pero con inferencia en vivo:

- **Sidebar:** selector de estación, ▶ Reproducir / ⏸ Pausar, ⟲ Reiniciar,
  velocidad, día y **umbral de alerta ajustable**.
- **Alerta en vivo** (probabilidad, mm, predicción, realidad).
- **Serie de tiempo** (Plotly, doble eje: probabilidad % y mm).
- **Régimen meteorológico** del día (cluster + tasa histórica).
- **Mapa interactivo** (Plotly) con las 49 estaciones y KPIs nacionales.

> **Importante:** el entorno debe tener `scikit-learn` (mismo major que generó el
> `.pkl`, aquí 1.7) para poder cargar el modelo. `requirements.txt` lo incluye.

---

## Notas técnicas

- El `.pkl` guarda el modelo y el `scaler`, pero **no** las medianas de imputación;
  `generar_feed.py` y `Usar_Modelo.ipynb` las recalculan desde `weatherAUS.csv`.
- Mejor modelo de clasificación: **Regresión Logística** (Recall 0.764).
  Regresión: **Random Forest** (RMSE 7.04 mm). Clustering: **K-Means k=4**.
- Los 4 regímenes y su tasa histórica de lluvia: Templado seco (10.7%),
  Cálido moderado (18.8%), Desértico caluroso (5.2%), Frío húmedo (39.8%).
