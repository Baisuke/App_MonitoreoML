# -*- coding: utf-8 -*-
"""Genera web/data.js: feed de predicciones del modelo para la pagina de monitoreo."""
import sys, json, os
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pickle
import numpy as np
import pandas as pd

WIN_INI, WIN_FIN = "2016-06-01", "2016-08-31"

art = pickle.load(open("mejor_modelo.pkl", "rb"))
clf, reg, km = art["modelo_clasificacion"], art["modelo_regresion"], art["modelo_clustering"]
scaler = art["scaler"]
VESC, FCLF, FREG, FCLU = art["vars_escaladas"], art["features_clf"], art["features_reg"], art["features_cluster"]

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

NUM_GLOBAL = ['Pressure9am','Pressure3pm','WindGustSpeed','WindSpeed9am','WindSpeed3pm',
              'Humidity9am','Humidity3pm','Temp9am','Temp3pm','MinTemp','MaxTemp','Rainfall','RISK_MM']
NUM_ZONA = ['Sunshine','Evaporation','Cloud9am','Cloud3pm']
CAT = ['WindGustDir','WindDir9am','WindDir3pm','RainToday']

def estacion(m):
    return ('Verano' if m in (12,1,2) else 'Otono' if m in (3,4,5)
            else 'Invierno' if m in (6,7,8) else 'Primavera')

full = pd.read_csv("weatherAUS.csv")
full['Date'] = pd.to_datetime(full['Date'], errors='coerce')
full['ClimateZone'] = full['Location'].map(ZONA).fillna('Desconocido')
med_glob = {c: full[c].median() for c in NUM_GLOBAL+NUM_ZONA if c in full}
med_zona = {c: full.groupby('ClimateZone')[c].median() for c in NUM_ZONA if c in full}
modas = {c: (full[c].mode().iloc[0] if not full[c].mode().empty else 'NA') for c in CAT if c in full}

def preparar(df):
    df = df.copy()
    df['Season'] = df['Date'].dt.month.map(estacion)
    df['ClimateZone'] = df['Location'].map(ZONA).fillna('Desconocido')
    for c in NUM_ZONA:
        df[c] = df.apply(lambda r: med_zona[c].get(r['ClimateZone'], med_glob[c]) if pd.isna(r[c]) else r[c], axis=1)
        df[c] = df[c].fillna(med_glob[c])
    for c in NUM_GLOBAL:
        if c in df: df[c] = df[c].fillna(med_glob[c])
    for c in CAT: df[c] = df[c].fillna(modas[c])
    df['Year'] = df['Date'].dt.year
    m = df['Date'].dt.month; d = df['Date'].dt.dayofyear
    df['Month_sin']=np.sin(2*np.pi*m/12); df['Month_cos']=np.cos(2*np.pi*m/12)
    df['DayOfYear_sin']=np.sin(2*np.pi*d/365); df['DayOfYear_cos']=np.cos(2*np.pi*d/365)
    df['RainToday'] = df['RainToday'].map({'Yes':1,'No':0}).fillna(0).astype(int)
    df = pd.get_dummies(df, columns=['WindGustDir','WindDir9am','WindDir3pm'],
                        prefix=['WindGustDir','WindDir9am','WindDir3pm'])
    df = pd.get_dummies(df, columns=['ClimateZone'], prefix='Zone')
    df = pd.get_dummies(df, columns=['Season'], prefix='Season')
    df[VESC] = scaler.transform(df[VESC])
    return df

CLUSTERS = {0:{"name":"Templado seco","rate":10.7},1:{"name":"Cálido moderado","rate":18.8},
            2:{"name":"Desértico caluroso","rate":5.2},3:{"name":"Frío húmedo","rate":39.8}}

win = full[(full['Date']>=WIN_INI)&(full['Date']<=WIN_FIN)].copy()
dates = sorted(win['Date'].dropna().unique())
date_str = [pd.Timestamp(d).strftime('%Y-%m-%d') for d in dates]
didx = {d:i for i,d in enumerate(date_str)}

stations = []
for loc in sorted(COORDS):
    sub = win[win['Location']==loc].sort_values('Date')
    if len(sub)==0: continue
    prep = preparar(sub)
    Xc = prep.reindex(columns=FCLF, fill_value=0)
    Xr = prep.reindex(columns=FREG, fill_value=0)
    Xk = prep.reindex(columns=FCLU, fill_value=0).values
    p = clf.predict_proba(Xc)[:,1]
    mm = reg.predict(Xr)
    c = km.predict(Xk)
    real = (sub['RainTomorrow']=='Yes').astype(int).values
    n = len(date_str)
    parr=[None]*n; marr=[None]*n; carr=[None]*n; rarr=[None]*n
    for k,(_,row) in enumerate(sub.iterrows()):
        ds = pd.Timestamp(row['Date']).strftime('%Y-%m-%d')
        j = didx.get(ds)
        if j is None: continue
        parr[j]=round(float(p[k]),3); marr[j]=round(float(max(mm[k],0)),1)
        carr[j]=int(c[k]); rarr[j]=int(real[k]) if not pd.isna(real[k]) else None
    lat,lon = COORDS[loc]
    stations.append({"name":loc,"lat":lat,"lon":lon,"zone":ZONA.get(loc,'Desconocido'),
                     "p":parr,"mm":marr,"c":carr,"real":rarr})

feed = {"dates":date_str,"clusters":CLUSTERS,"stations":stations,
        "meta":{"clf":art["nombre_clf"],"reg":art["nombre_reg"],"win":[WIN_INI,WIN_FIN]}}

os.makedirs("web", exist_ok=True)
with open("web/data.js","w",encoding="utf-8") as f:
    f.write("// Datos generados por el modelo (mejor_modelo.pkl) - no editar a mano\n")
    f.write("const FEED = ")
    json.dump(feed, f, ensure_ascii=False, separators=(',',':'))
    f.write(";\n")

sz = os.path.getsize("web/data.js")/1024
print(f"OK web/data.js generado: {len(stations)} estaciones x {len(date_str)} dias ({sz:.0f} KB)")
print("Rango:", date_str[0], "->", date_str[-1])
# sanity
import statistics
allp = [v for s in stations for v in s['p'] if v is not None]
print(f"Prob lluvia: min={min(allp):.2f} max={max(allp):.2f} media={statistics.mean(allp):.2f}")
