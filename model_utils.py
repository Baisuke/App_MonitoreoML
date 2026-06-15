# -*- coding: utf-8 -*-
"""Carga del modelo y preprocesamiento reutilizable (inferencia en vivo)."""
import os
import pickle
import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))

ZONA = {
 'Adelaide':'Temperado','Albany':'Temperado','Albury':'Temperado','AliceSprings':'Desertico',
 'BadgerysCreek':'Temperado','Ballarat':'Temperado','Bendigo':'Temperado','Brisbane':'Subtropical',
 'Cairns':'Tropical','Canberra':'Temperado','Cobar':'Desertico','CoffsHarbour':'Subtropical',
 'Dartmoor':'Temperado','Darwin':'Ecuatorial','GoldCoast':'Subtropical','Hobart':'Temperado',
 'Katherine':'Tropical','Launceston':'Temperado','Melbourne':'Temperado','MelbourneAirport':'Temperado',
 'Mildura':'Desertico','Moree':'Grassland','MountGambier':'Temperado','MountGinini':'Temperado',
 'Newcastle':'Temperado','Nhil':'Grassland','NorahHead':'Subtropical','NorfolkIsland':'Subtropical',
 'Nuriootpa':'Temperado','PearceRAAF':'Temperado','Penrith':'Temperado','Perth':'Temperado',
 'PerthAirport':'Temperado','Portland':'Temperado','Richmond':'Temperado','Sale':'Temperado',
 'SalmonGums':'Desertico','Sydney':'Temperado','SydneyAirport':'Temperado','Townsville':'Tropical',
 'Tuggeranong':'Temperado','Uluru':'Desertico','WaggaWagga':'Grassland','Walpole':'Temperado',
 'Watsonia':'Temperado','Williamtown':'Temperado','Witchcliffe':'Temperado','Wollongong':'Temperado',
 'Woomera':'Desertico'}

COORDS = {
 'Adelaide':(-34.93,138.60),'Albany':(-35.02,117.88),'Albury':(-36.07,146.92),'AliceSprings':(-23.70,133.88),
 'BadgerysCreek':(-33.88,150.74),'Ballarat':(-37.56,143.85),'Bendigo':(-36.76,144.28),'Brisbane':(-27.47,153.03),
 'Cairns':(-16.92,145.77),'Canberra':(-35.28,149.13),'Cobar':(-31.50,145.83),'CoffsHarbour':(-30.30,153.12),
 'Dartmoor':(-37.92,141.28),'Darwin':(-12.46,130.84),'GoldCoast':(-28.02,153.40),'Hobart':(-42.88,147.33),
 'Katherine':(-14.46,132.26),'Launceston':(-41.43,147.14),'Melbourne':(-37.81,144.96),'MelbourneAirport':(-37.67,144.84),
 'Mildura':(-34.19,142.16),'Moree':(-29.46,149.84),'MountGambier':(-37.83,140.78),'MountGinini':(-35.53,148.77),
 'Newcastle':(-32.93,151.78),'Nhil':(-36.33,141.65),'NorahHead':(-33.28,151.57),'NorfolkIsland':(-29.04,167.95),
 'Nuriootpa':(-34.48,138.99),'PearceRAAF':(-31.67,116.02),'Penrith':(-33.75,150.69),'Perth':(-31.95,115.86),
 'PerthAirport':(-31.94,115.97),'Portland':(-38.35,141.60),'Richmond':(-33.60,150.75),'Sale':(-38.10,147.07),
 'SalmonGums':(-32.98,121.64),'Sydney':(-33.87,151.21),'SydneyAirport':(-33.95,151.18),'Townsville':(-19.26,146.82),
 'Tuggeranong':(-35.42,149.07),'Uluru':(-25.34,131.04),'WaggaWagga':(-35.11,147.37),'Walpole':(-34.98,116.73),
 'Watsonia':(-37.71,145.08),'Williamtown':(-32.81,151.84),'Witchcliffe':(-34.03,115.10),'Wollongong':(-34.42,150.89),
 'Woomera':(-31.20,136.82)}

CLUSTERS = {
 0:{"name":"Templado seco",     "rate":10.7, "video":"cluster_0_templado_seco.mp4"},
 1:{"name":"Cálido moderado",   "rate":18.8, "video":"cluster_1_calido_moderado.mp4"},
 2:{"name":"Desértico caluroso","rate":5.2,  "video":"cluster_2_desertico_caluroso.mp4"},
 3:{"name":"Frío húmedo",       "rate":39.8, "video":"cluster_3_frio_humedo.mp4"}}

VIDEO_DIR = os.path.join(_DIR, "web", "videos")

NUM_GLOBAL = ['Pressure9am','Pressure3pm','WindGustSpeed','WindSpeed9am','WindSpeed3pm',
              'Humidity9am','Humidity3pm','Temp9am','Temp3pm','MinTemp','MaxTemp','Rainfall','RISK_MM']
NUM_ZONA = ['Sunshine','Evaporation','Cloud9am','Cloud3pm']
CAT = ['WindGustDir','WindDir9am','WindDir3pm','RainToday']


def estacion(m):
    return ('Verano' if m in (12,1,2) else 'Otono' if m in (3,4,5)
            else 'Invierno' if m in (6,7,8) else 'Primavera')


def cargar_modelo(path=None):
    path = path or os.path.join(_DIR, "mejor_modelo.pkl")
    return pickle.load(open(path, "rb"))


def cargar_datos(csv=None):
    csv = csv or os.path.join(_DIR, "weatherAUS.csv")
    df = pd.read_csv(csv)
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df['ClimateZone'] = df['Location'].map(ZONA).fillna('Desconocido')
    return df


def referencia(df):
    med_glob = {c: df[c].median() for c in NUM_GLOBAL + NUM_ZONA if c in df}
    med_zona = {c: df.groupby('ClimateZone')[c].median() for c in NUM_ZONA if c in df}
    modas = {c: (df[c].mode().iloc[0] if not df[c].mode().empty else 'NA') for c in CAT if c in df}
    return med_glob, med_zona, modas


def preparar(df_raw, ref, scaler, VESC):
    med_glob, med_zona, modas = ref
    df = df_raw.copy()
    if 'ClimateZone' not in df:
        df['ClimateZone'] = df['Location'].map(ZONA).fillna('Desconocido')
    df['Season'] = df['Date'].dt.month.map(estacion)
    for c in NUM_ZONA:
        df[c] = df.apply(lambda r: med_zona[c].get(r['ClimateZone'], med_glob[c])
                         if pd.isna(r[c]) else r[c], axis=1)
        df[c] = df[c].fillna(med_glob[c])
    for c in NUM_GLOBAL:
        if c in df:
            df[c] = df[c].fillna(med_glob[c])
    for c in CAT:
        df[c] = df[c].fillna(modas[c])
    df['Year'] = df['Date'].dt.year
    m = df['Date'].dt.month; d = df['Date'].dt.dayofyear
    df['Month_sin'] = np.sin(2*np.pi*m/12); df['Month_cos'] = np.cos(2*np.pi*m/12)
    df['DayOfYear_sin'] = np.sin(2*np.pi*d/365); df['DayOfYear_cos'] = np.cos(2*np.pi*d/365)
    df['RainToday'] = df['RainToday'].map({'Yes':1,'No':0}).fillna(0).astype(int)
    df = pd.get_dummies(df, columns=['WindGustDir','WindDir9am','WindDir3pm'],
                        prefix=['WindGustDir','WindDir9am','WindDir3pm'])
    df = pd.get_dummies(df, columns=['ClimateZone'], prefix='Zone')
    df = pd.get_dummies(df, columns=['Season'], prefix='Season')
    df[VESC] = scaler.transform(df[VESC])
    return df


def predecir(df_raw, art, ref):
    """Inferencia EN VIVO: devuelve DataFrame con prob, mm y cluster por fila."""
    prep = preparar(df_raw, ref, art['scaler'], art['vars_escaladas'])
    Xc = prep.reindex(columns=art['features_clf'], fill_value=0)
    Xr = prep.reindex(columns=art['features_reg'], fill_value=0)
    Xk = prep.reindex(columns=art['features_cluster'], fill_value=0).values
    out = pd.DataFrame(index=df_raw.index)
    out['prob'] = art['modelo_clasificacion'].predict_proba(Xc)[:, 1]
    out['mm'] = np.clip(art['modelo_regresion'].predict(Xr), 0, None)
    out['cluster'] = art['modelo_clustering'].predict(Xk)
    return out
