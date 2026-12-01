import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

con = duckdb.connect("ladrones_tiempo.duckdb")
df = con.execute("SELECT * FROM registros_raw").df()

# ==========================================
# U2: ESTADÍSTICA DESCRIPTIVA Y TUKEY (IQR)
# ==========================================
dur_valida = df["duracion_min"].dropna()
rango_dur = dur_valida.max() - dur_valida.min()

print("=== U2: DESCRIPTIVA DE duracion_min (DATOS RAW VÁLIDOS) ===")
print(f"Media: {dur_valida.mean():.2f} min")
print(f"Mediana: {dur_valida.median():.2f} min")
print(f"Desviación estándar: {dur_valida.std(ddof=1):.2f} min")
print(f"Rango: {dur_valida.min():.1f} a {dur_valida.max():.1f} min (amplitud: {rango_dur:.1f})")

print("\n=== U2: RESUMEN POR fuente_ladron ===")
res_fuente = con.execute("""
    SELECT
        fuente_ladron,
        COUNT(*) AS n_total,
        COUNT(duracion_min) AS n_validos,
        ROUND(AVG(duracion_min), 2) AS media,
        ROUND(MEDIAN(duracion_min), 2) AS mediana,
        ROUND(STDDEV_SAMP(duracion_min), 2) AS desv_std,
        ROUND(MIN(duracion_min), 1) AS min_val,
        ROUND(MAX(duracion_min), 1) AS max_val
    FROM registros_raw
    GROUP BY fuente_ladron
    ORDER BY media DESC
""").df()
print(res_fuente.to_string(index=False))

q1 = dur_valida.quantile(0.25)
q3 = dur_valida.quantile(0.75)
iqr = q3 - q1
lim_inf = q1 - 1.5 * iqr
lim_sup = q3 + 1.5 * iqr
outliers_tukey = df[(df["duracion_min"] < lim_inf) | (df["duracion_min"] > lim_sup)]

print(f"\n=== U2: REGLA DE TUKEY (IQR={iqr:.2f}) ===")
print(f"Límite inferior: {lim_inf:.2f} | Límite superior: {lim_sup:.2f}")
print(f"Anomalías detectadas: {len(outliers_tukey)} registros")

# ==========================================
# U3: LIMPIEZA, CAPPING Y ESCALADO
# ==========================================
df_clean = df.copy()

# 1. Imputación por mediana en duracion_min y nivel_foco_previo
med_dur = df_clean["duracion_min"].median()
med_foco = df_clean["nivel_foco_previo"].median()

antes_nulos_dur = df_clean["duracion_min"].isna().sum()
antes_nulos_foco = df_clean["nivel_foco_previo"].isna().sum()
antes_media = df_clean["duracion_min"].mean()
antes_mediana = df_clean["duracion_min"].median()
antes_std = df_clean["duracion_min"].std(ddof=1)

df_clean["duracion_min"] = df_clean["duracion_min"].fillna(med_dur)
df_clean["nivel_foco_previo"] = df_clean["nivel_foco_previo"].fillna(med_foco)

# 2. Capping / winsorización con límites de Tukey
df_clean["duracion_winsor_min"] = df_clean["duracion_min"].clip(lower=lim_inf, upper=lim_sup)

# 3. Escalado Z-score y Min-Max sobre duración winsorizada e interrupciones
scaler_z = StandardScaler()
scaler_mm = MinMaxScaler()

num_cols = ["duracion_winsor_min", "interrupciones_previas", "nivel_foco_previo"]
z_vals = scaler_z.fit_transform(df_clean[num_cols])
mm_vals = scaler_mm.fit_transform(df_clean[num_cols])

for i, col in enumerate(num_cols):
    df_clean[f"{col}_z"] = np.round(z_vals[:, i], 3)
    df_clean[f"{col}_minmax"] = np.round(mm_vals[:, i], 3)

despues_media = df_clean["duracion_winsor_min"].mean()
despues_mediana = df_clean["duracion_winsor_min"].median()
despues_std = df_clean["duracion_winsor_min"].std(ddof=1)

print("\n=== U3: ANTES VS. DESPUÉS DE LIMPIEZA ===")
comparativa_u3 = pd.DataFrame({
    "Métrica": ["Nulos duracion_min", "Nulos nivel_foco_previo", "Media (min)", "Mediana (min)", "Desv. Estándar (min)"],
    "Antes (Raw)": [antes_nulos_dur, antes_nulos_foco, round(antes_media, 2), round(antes_mediana, 2), round(antes_std, 2)],
    "Después (Limpio/Winsor)": [
        int(df_clean["duracion_min"].isna().sum()),
        int(df_clean["nivel_foco_previo"].isna().sum()),
        round(despues_media, 2),
        round(despues_mediana, 2),
        round(despues_std, 2),
    ],
})
print(comparativa_u3.to_string(index=False))

# ==========================================
# U4: PRUEBA t (IC 95%) Y REGRESIÓN LINEAL
# ==========================================
g1 = df_clean[df_clean["tipo_bloque"] == "No planeado"]["duracion_winsor_min"]
g2 = df_clean[df_clean["tipo_bloque"] == "Planeado desbordado"]["duracion_winsor_min"]

t_stat, p_val = stats.ttest_ind(g1, g2, equal_var=False)
diff_medias = g1.mean() - g2.mean()
se_diff = np.sqrt(g1.var(ddof=1) / len(g1) + g2.var(ddof=1) / len(g2))
df_welch = (g1.var(ddof=1) / len(g1) + g2.var(ddof=1) / len(g2)) ** 2 / (
    ((g1.var(ddof=1) / len(g1)) ** 2) / (len(g1) - 1)
    + ((g2.var(ddof=1) / len(g2)) ** 2) / (len(g2) - 1)
)
ci_low, ci_high = stats.t.interval(0.95, df=df_welch, loc=diff_medias, scale=se_diff)

print("\n=== U4: PRUEBA t DE WELCH (No planeado vs. Planeado desbordado) ===")
print(f"Media 'No planeado': {g1.mean():.2f} min | Media 'Planeado desbordado': {g2.mean():.2f} min")
print(f"Diferencia de medias: {diff_medias:.2f} min | IC 95%: [{ci_low:.2f}, {ci_high:.2f}]")
print(f"Estadístico t: {t_stat:.4f} | valor p: {p_val:.4e}")

x = df_clean["interrupciones_previas"].to_numpy()
y = df_clean["duracion_winsor_min"].to_numpy()
reg = stats.linregress(x, y)
r_pearson, p_corr = stats.pearsonr(x, y)

print("\n=== U4: REGRESIÓN LINEAL SIMPLE (interrupciones_previas -> duracion_winsor_min) ===")
print(f"Ecuación: duracion_winsor_min = {reg.intercept:.2f} + {reg.slope:.2f} * interrupciones_previas")
print(f"Correlación de Pearson (r): {r_pearson:.4f} | R^2: {reg.rvalue**2:.4f} | valor p: {p_corr:.4e}")

# ==========================================
# U5: K-MEANS CON SELECCIÓN DE k POR SILUETA
# ==========================================
X_cluster = df_clean[[
    "duracion_winsor_min_z",
    "interrupciones_previas_z",
    "nivel_foco_previo_z",
]].to_numpy()

mejor_k = None
mejor_sil = -1.0
resultados_k = []

for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    etiquetas = km.fit_predict(X_cluster)
    sil = silhouette_score(X_cluster, etiquetas)
    resultados_k.append((k, round(sil, 4)))
    if sil > mejor_sil:
        mejor_sil = sil
        mejor_k = k

print("\n=== U5: SELECCIÓN DE k MEDIANTE COEFICIENTE DE SILUETA ===")
for k, sil in resultados_k:
    marca = " <-- MEJOR" if k == mejor_k else ""
    print(f"k = {k}: silueta = {sil:.4f}{marca}")

km_final = KMeans(n_clusters=mejor_k, random_state=42, n_init=20)
df_clean["cluster_id"] = km_final.fit_predict(X_cluster)

resumen_clusters = (
    df_clean.groupby("cluster_id", as_index=False)
    .agg(
        registros=("id_registro", "count"),
        duracion_prom=("duracion_winsor_min", "mean"),
        interr_prom=("interrupciones_previas", "mean"),
        foco_prom=("nivel_foco_previo", "mean"),
    )
    .sort_values("duracion_prom")
    .reset_index(drop=True)
)

# Asignar nombres propios y acciones distintas según orden de duración promedio
nombres_base = [
    ("Micro-fugas con foco estable", "Aplicar regla de 10 min y revisar solo en bloques programados."),
    ("Interrupciones con dispersión media", "Silenciar chats/notificaciones durante ventanas de trabajo profundo."),
    ("Bloques largos de alto drenaje", "Poner temporizador visible y cerrar distracciones antes de iniciar."),
    ("Episodios críticos de sobrecarga", "Cortar la sesión al detectar fatiga/interrupciones y reprogramar."),
]

mapa_clusters = {}
for idx, row in resumen_clusters.iterrows():
    nombre, accion = nombres_base[idx % len(nombres_base)]
    mapa_clusters[int(row["cluster_id"])] = (nombre, accion)

df_clean["segmento_nombre"] = df_clean["cluster_id"].map(lambda c: mapa_clusters[c][0])
df_clean["accion_segmento"] = df_clean["cluster_id"].map(lambda c: mapa_clusters[c][1])

print("\n=== U5: SEGMENTOS OBTENIDOS Y ACCIONES ===")
for cid, (nombre, accion) in mapa_clusters.items():
    sub = df_clean[df_clean["cluster_id"] == cid]
    print(
        f"Cluster {cid} - {nombre} (n={len(sub)}): "
        f"dur_prom={sub['duracion_winsor_min'].mean():.1f} min, "
        f"interr_prom={sub['interrupciones_previas'].mean():.2f}, "
        f"foco_prom={sub['nivel_foco_previo'].mean():.2f}"
    )
    print(f"   -> Acción: {accion}")

# Guardar tabla limpia en DuckDB y CSV para Streamlit
df_clean.to_csv("tiempo_robado_limpio.csv", index=False)
con.execute("CREATE OR REPLACE TABLE registros_limpios AS SELECT * FROM df_clean;")
con.close()
print("\nListo: se guardaron 'tiempo_robado_limpio.csv' y la tabla 'registros_limpios'.")