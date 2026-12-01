import random
import duckdb
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
random.seed(42)

# 210 registros (30 datos adicionales respecto a los 180 iniciales)
n_filas = 210
fechas = pd.date_range("2026-10-01", periods=n_filas, freq="8h")

fuentes = [
    "Mensajes/Chats",
    "Redes/Video",
    "Interrupciones/Encargos",
    "Traslados/Espera",
    "Cambio de contexto/Procrastinacion",
]
pesos_fuentes = [0.28, 0.25, 0.18, 0.14, 0.15]

# Datos sensibles / identificables anonimizados únicamente con asteriscos (*)
origenes_anonimizados = {
    "Mensajes/Chats": [
        "K**** O*****",
        "G*** N*****",
        "D**** S******",
        "F*****",
        "Grp_T******",
        "V***_B**",
    ],
    "Redes/Video": [
        "YT_S*****",
        "TikT***_Feed",
        "Reels_I***",
        "Stream_L***",
        "Shorts_Y*",
    ],
    "Interrupciones/Encargos": [
        "T*******",
        "A****_C***",
        "Encargo_C***",
        "Llamada_N****",
        "Mandado_C***",
    ],
    "Traslados/Espera": [
        "Ruta_C******",
        "Espera_T*****",
        "Trafico_A**",
        "Retraso_M***",
    ],
    "Cambio de contexto/Procrastinacion": [
        "PC_X**",
        "Lap_G*",
        "Tab_S**",
        "Sin_Etq_*",
        "Pestanas_V***",
    ],
}

franjas = ["Mañana", "Tarde", "Noche", "Madrugada"]
tipos_bloque = ["No planeado", "Planeado desbordado"]

filas = []
for i in range(n_filas):
    fecha = fechas[i]
    es_fin_de_semana = fecha.dayofweek >= 5
    fuente = rng.choice(fuentes, p=pesos_fuentes)
    origen = random.choice(origenes_anonimizados[fuente])
    franja = rng.choice(franjas, p=[0.25, 0.35, 0.30, 0.10])
    tipo = rng.choice(tipos_bloque, p=[0.65, 0.35])

    interrupciones = int(
        rng.poisson(lam=2.4 if fuente == "Mensajes/Chats" else 1.5)
    )
    foco_previo = int(np.clip(rng.normal(loc=3.2, scale=1.1), 1, 5))

    base_min = {
        "Mensajes/Chats": 18,
        "Redes/Video": 32,
        "Interrupciones/Encargos": 25,
        "Traslados/Espera": 40,
        "Cambio de contexto/Procrastinacion": 28,
    }[fuente]

    factor_finde = 1.25 if es_fin_de_semana else 1.0
    factor_interr = 1 + (0.12 * interrupciones)
    duracion = float(
        rng.gamma(
            shape=2.2,
            scale=(base_min / 2.2) * factor_finde * factor_interr,
        )
    )

    filas.append({
        "id_registro": f"REG-{i+1:03d}",
        "fecha": fecha.strftime("%Y-%m-%d"),
        "dia_semana": fecha.day_name(),
        "franja_horaria": franja,
        "fuente_ladron": fuente,
        "origen_anonimizado": origen,
        "tipo_bloque": tipo,
        "duracion_min": round(duracion, 1),
        "interrupciones_previas": interrupciones,
        "nivel_foco_previo": foco_previo,
    })

df = pd.DataFrame(filas)

# Nulos y valores atípicos intencionales para limpieza (U3)
idx_nulos_dur = rng.choice(df.index, size=12, replace=False)
df.loc[idx_nulos_dur, "duracion_min"] = np.nan

idx_nulos_foco = rng.choice(df.index, size=9, replace=False)
df.loc[idx_nulos_foco, "nivel_foco_previo"] = np.nan

outliers_vals = [210.0, 245.5, 195.0, 260.0, 230.0, 205.0, 220.0]
idx_outliers = rng.choice(df.index, size=len(outliers_vals), replace=False)
df.loc[idx_outliers, "duracion_min"] = outliers_vals

csv_path = "tiempo_robado_raw.csv"
df.to_csv(csv_path, index=False)

# Conexión a DuckDB (archivo local ladrones_tiempo.duckdb)
con = duckdb.connect("ladrones_tiempo.duckdb")

con.execute(f"""
    CREATE OR REPLACE TABLE registros_raw AS
    SELECT * FROM read_csv_auto('{csv_path}', header=True);
""")

print("=== Total de registros y nulos ===")
print(
    con.execute("""
        SELECT
            COUNT(*) AS total_registros,
            COUNT(*) - COUNT(duracion_min) AS nulos_duracion,
            COUNT(*) - COUNT(nivel_foco_previo) AS nulos_foco
        FROM registros_raw;
    """).df().to_string(index=False)
)

print("\n=== Resumen por fuente de distracción ===")
print(
    con.execute("""
        SELECT
            fuente_ladron,
            COUNT(*) AS total,
            COUNT(duracion_min) AS validos,
            ROUND(AVG(duracion_min), 2) AS prom_min,
            ROUND(MEDIAN(duracion_min), 2) AS mediana_min,
            ROUND(MAX(duracion_min), 1) AS max_min
        FROM registros_raw
        GROUP BY fuente_ladron
        ORDER BY prom_min DESC;
    """).df().to_string(index=False)
)

print("\n=== Top 8 orígenes anonimizados con más minutos acumulados ===")
print(
    con.execute("""
        SELECT
            origen_anonimizado,
            fuente_ladron,
            COUNT(*) AS eventos,
            ROUND(SUM(duracion_min), 1) AS total_min
        FROM registros_raw
        WHERE duracion_min IS NOT NULL
        GROUP BY origen_anonimizado, fuente_ladron
        ORDER BY total_min DESC
        LIMIT 8;
    """).df().to_string(index=False)
)

con.close()