import altair as alt
import duckdb
import numpy as np
import pandas as pd
from scipy import stats
import streamlit as st

st.set_page_config(
    page_title="Radar de Fugas de Tiempo",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilo minimalista con contraste claro y legible
st.markdown(
    """
    <style>
        .stApp {
            background-color: #F4F5F7;
            color: #111827;
        }
        header[data-testid="stHeader"] {
            background-color: #F4F5F7;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E5E7EB;
        }
        [data-testid="stSidebar"] * {
            color: #111827;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 10px;
            padding: 14px 16px;
        }
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
            color: #4B5563 !important;
            font-weight: 600;
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #111827 !important;
            font-weight: 700;
        }
        .bloque-limpio {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 10px;
            padding: 16px 18px;
            margin-bottom: 12px;
            color: #111827;
        }
        .etiqueta-sec {
            font-size: 0.76rem;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: #6B7280;
            font-weight: 700;
            margin-bottom: 4px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

COLOR_ACENTO = "#1D4ED8"
COLOR_GRIS = "#9CA3AF"


@st.cache_data
def cargar_datos():
    con = duckdb.connect(":memory:")
    limpio = con.execute(
        "SELECT * FROM read_csv_auto('tiempo_robado_limpio.csv', header=True)"
    ).df()
    raw = con.execute(
        "SELECT * FROM read_csv_auto('tiempo_robado_raw.csv', header=True)"
    ).df()
    con.close()
    return limpio, raw


df, df_raw = cargar_datos()

# Barra lateral: filtros interactivos
st.sidebar.markdown('<div class="etiqueta-sec">Filtros</div>', unsafe_allow_html=True)
st.sidebar.title("Exploración")

fuentes_sel = st.sidebar.multiselect(
    "Fuente de distracción",
    options=sorted(df["fuente_ladron"].unique()),
    default=sorted(df["fuente_ladron"].unique()),
)

franjas_sel = st.sidebar.multiselect(
    "Franja horaria",
    options=["Mañana", "Tarde", "Noche", "Madrugada"],
    default=["Mañana", "Tarde", "Noche", "Madrugada"],
)

tipo_sel = st.sidebar.multiselect(
    "Tipo de bloque",
    options=sorted(df["tipo_bloque"].unique()),
    default=sorted(df["tipo_bloque"].unique()),
)

filtrado = df[
    df["fuente_ladron"].isin(fuentes_sel)
    & df["franja_horaria"].isin(franjas_sel)
    & df["tipo_bloque"].isin(tipo_sel)
].copy()

if filtrado.empty:
    st.warning("No hay registros con esa combinación de filtros. Ajusta los filtros en la barra lateral.")
    st.stop()

# Encabezado y narrativa (Storytelling)
st.markdown('<div class="etiqueta-sec">Diagnóstico de uso del tiempo</div>', unsafe_allow_html=True)
st.title("¿En dónde se me está yendo el tiempo?")
st.markdown(
    "Análisis de 210 registros con orígenes anonimizados mediante asteriscos (`*`) en DuckDB y Python. "
    "El objetivo es identificar qué fuentes y patrones drenan más minutos para aplicar un cambio concreto."
)

# 1. Franja superior: KPIs estratégicos
total_horas = filtrado["duracion_winsor_min"].sum() / 60
prom_min = filtrado["duracion_winsor_min"].mean()
med_min = filtrado["duracion_winsor_min"].median()
interr_prom = filtrado["interrupciones_previas"].mean()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Tiempo drenado", f"{total_horas:.1f} h", f"{len(filtrado)} registros")
k2.metric("Promedio por evento", f"{prom_min:.1f} min", "Duración winsorizada")
k3.metric("Mediana", f"{med_min:.1f} min", "Referencia central")
k4.metric("Interrupciones previas", f"{interr_prom:.2f}", "Promedio por bloque")

st.markdown("---")

# 2. Bloque central: gráficos principales con títulos declarativos
por_fuente = (
    filtrado.groupby("fuente_ladron", as_index=False)["duracion_winsor_min"]
    .mean()
    .sort_values("duracion_winsor_min", ascending=False)
)
fuente_lider = por_fuente.iloc[0]["fuente_ladron"]
prom_lider = por_fuente.iloc[0]["duracion_winsor_min"]

por_franja = (
    filtrado.groupby("franja_horaria", as_index=False)["duracion_winsor_min"]
    .mean()
)
orden_franja = ["Mañana", "Tarde", "Noche", "Madrugada"]
por_franja["franja_horaria"] = pd.Categorical(
    por_franja["franja_horaria"], categories=orden_franja, ordered=True
)
por_franja = por_franja.sort_values("franja_horaria")
franja_pico = por_franja.loc[por_franja["duracion_winsor_min"].idxmax(), "franja_horaria"]

c_izq, c_der = st.columns(2)

with c_izq:
    st.markdown('<div class="etiqueta-sec">Comparativa por categoría</div>', unsafe_allow_html=True)
    st.subheader(f"{fuente_lider} concentra el mayor promedio ({prom_lider:.1f} min)")
    graf_fuente = (
        alt.Chart(por_fuente)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            x=alt.X("duracion_winsor_min:Q", title="Minutos promedio"),
            y=alt.Y("fuente_ladron:N", sort="-x", title=None),
            color=alt.condition(
                alt.datum.fuente_ladron == fuente_lider,
                alt.value(COLOR_ACENTO),
                alt.value(COLOR_GRIS),
            ),
            tooltip=[
                "fuente_ladron",
                alt.Tooltip("duracion_winsor_min:Q", format=".1f", title="Promedio (min)"),
            ],
        )
        .properties(height=240)
    )
    st.altair_chart(graf_fuente, use_container_width=True)

with c_der:
    st.markdown('<div class="etiqueta-sec">Ritmo diario</div>', unsafe_allow_html=True)
    st.subheader(f"La franja de {franja_pico} marca el mayor drenaje promedio")
    graf_franja = (
        alt.Chart(por_franja)
        .mark_line(point=True, strokeWidth=2.5, color=COLOR_ACENTO)
        .encode(
            x=alt.X("franja_horaria:N", sort=orden_franja, title=None),
            y=alt.Y("duracion_winsor_min:Q", title="Minutos promedio"),
            tooltip=[
                "franja_horaria",
                alt.Tooltip("duracion_winsor_min:Q", format=".1f", title="Promedio (min)"),
            ],
        )
        .properties(height=240)
    )
    st.altair_chart(graf_franja, use_container_width=True)

st.markdown("---")

# 3. Pestañas de análisis técnico (U2, U3, U4, U5)
tab_u2, tab_u3, tab_u4, tab_u5 = st.tabs([
    "U2 · Descriptiva y Tukey",
    "U3 · Limpieza (Antes vs. Después)",
    "U4 · Inferencia y Regresión",
    "U5 · Segmentación K-means",
])

with tab_u2:
    st.subheader("Distribución de duración y detección de anomalías (Regla de Tukey)")
    col_hist, col_box = st.columns(2)

    with col_hist:
        hist = (
            alt.Chart(filtrado)
            .mark_bar(color=COLOR_ACENTO, opacity=0.85)
            .encode(
                x=alt.X("duracion_winsor_min:Q", bin=alt.Bin(maxbins=20), title="Duración (min)"),
                y=alt.Y("count():Q", title="Frecuencia"),
                tooltip=[alt.Tooltip("count():Q", title="Registros")],
            )
            .properties(height=260, title="Histograma de duración (datos limpios)")
        )
        st.altair_chart(hist, use_container_width=True)

    with col_box:
        raw_sin_nulos = df_raw.dropna(subset=["duracion_min"])
        box = (
            alt.Chart(raw_sin_nulos)
            .mark_boxplot(extent=1.5, color=COLOR_ACENTO)
            .encode(
                x=alt.X("duracion_min:Q", title="Duración raw (min)"),
                y=alt.Y("fuente_ladron:N", title=None),
            )
            .properties(height=260, title="Boxplot por fuente (anomalías Tukey en datos raw)")
        )
        st.altair_chart(box, use_container_width=True)

with tab_u3:
    st.subheader("Impacto de la imputación por mediana y winsorización")
    c_u3_izq, c_u3_der = st.columns([1, 1.3])

    with c_u3_izq:
        raw_valid = df_raw["duracion_min"].dropna()
        comp_df = pd.DataFrame({
            "Métrica": ["Nulos en duración", "Media (min)", "Mediana (min)", "Desv. estándar (min)"],
            "Antes (Raw)": [
                int(df_raw["duracion_min"].isna().sum()),
                round(float(raw_valid.mean()), 2),
                round(float(raw_valid.median()), 2),
                round(float(raw_valid.std(ddof=1)), 2),
            ],
            "Después (Limpio)": [
                int(df["duracion_min"].isna().sum()),
                round(float(df["duracion_winsor_min"].mean()), 2),
                round(float(df["duracion_winsor_min"].median()), 2),
                round(float(df["duracion_winsor_min"].std(ddof=1)), 2),
            ],
        })
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with c_u3_der:
        df_comp_plot = pd.DataFrame({
            "Duración (min)": pd.concat(
                [df_raw["duracion_min"].dropna(), df["duracion_winsor_min"]],
                ignore_index=True,
            ),
            "Estado": (
                ["Antes (Raw)"] * len(df_raw["duracion_min"].dropna())
                + ["Después (Limpio)"] * len(df["duracion_winsor_min"])
            ),
        })
        dens = (
            alt.Chart(df_comp_plot)
            .mark_boxplot(extent=1.5)
            .encode(
                x=alt.X("Duración (min):Q", title="Minutos"),
                y=alt.Y("Estado:N", title=None),
                color=alt.Color(
                    "Estado:N",
                    scale=alt.Scale(domain=["Antes (Raw)", "Después (Limpio)"], range=[COLOR_GRIS, COLOR_ACENTO]),
                    legend=None,
                ),
            )
            .properties(height=210, title="Comparativa Antes vs. Después de acotar picos")
        )
        st.altair_chart(dens, use_container_width=True)

with tab_u4:
    st.subheader("Prueba t de Student y Regresión Lineal Simple")
    c_u4_izq, c_u4_der = st.columns([1, 1.2])

    g_no_plan = df[df["tipo_bloque"] == "No planeado"]["duracion_winsor_min"]
    g_desb = df[df["tipo_bloque"] == "Planeado desbordado"]["duracion_winsor_min"]
    t_stat, p_val = stats.ttest_ind(g_no_plan, g_desb, equal_var=False)
    diff_m = g_no_plan.mean() - g_desb.mean()
    se_m = np.sqrt(g_no_plan.var(ddof=1) / len(g_no_plan) + g_desb.var(ddof=1) / len(g_desb))
    gl = (g_no_plan.var(ddof=1) / len(g_no_plan) + g_desb.var(ddof=1) / len(g_desb)) ** 2 / (
        ((g_no_plan.var(ddof=1) / len(g_no_plan)) ** 2) / (len(g_no_plan) - 1)
        + ((g_desb.var(ddof=1) / len(g_desb)) ** 2) / (len(g_desb) - 1)
    )
    ic_bajo, ic_alto = stats.t.interval(0.95, df=gl, loc=diff_m, scale=se_m)

    r_val, p_corr = stats.pearsonr(df["interrupciones_previas"], df["duracion_winsor_min"])
    pendiente, intercepto, _, _, _ = stats.linregress(
        df["interrupciones_previas"], df["duracion_winsor_min"]
    )

    with c_u4_izq:
        st.markdown(
            f"""
            <div class="bloque-limpio">
                <strong>Prueba t (No planeado vs. Planeado desbordado):</strong><br>
                Diferencia de medias: <code>{diff_m:.2f} min</code><br>
                IC 95%: <code>[{ic_bajo:.2f}, {ic_alto:.2f}]</code> | valor p: <code>{p_val:.4f}</code><br><br>
                <strong>Regresión lineal (interrupciones → duración):</strong><br>
                <code>min = {intercepto:.2f} + {pendiente:.2f} × interrupciones</code><br>
                Pearson <code>r = {r_val:.3f}</code> (p = <code>{p_corr:.4f}</code>)<br><br>
                <span style="color:#4B5563; font-size:0.86rem;">
                Limitación: correlación no implica causalidad; otras variables como la franja horaria o el tipo de actividad también influyen.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_u4_der:
        puntos = (
            alt.Chart(filtrado)
            .mark_circle(size=55, opacity=0.65, color=COLOR_ACENTO)
            .encode(
                x=alt.X("interrupciones_previas:Q", title="Interrupciones previas"),
                y=alt.Y("duracion_winsor_min:Q", title="Duración winsorizada (min)"),
                tooltip=["origen_anonimizado", "interrupciones_previas", "duracion_winsor_min"],
            )
        )
        linea_reg = puntos.transform_regression(
            "interrupciones_previas", "duracion_winsor_min"
        ).mark_line(color="#DC2626", strokeWidth=2.5)

        st.altair_chart(
            (puntos + linea_reg).properties(height=250, title="Dispersión y recta de regresión"),
            use_container_width=True,
        )

with tab_u5:
    st.subheader("Perfiles de fuga de tiempo (K-means) y acción por segmento")

    scatter_k = (
        alt.Chart(filtrado)
        .mark_circle(size=65, opacity=0.75)
        .encode(
            x=alt.X("interrupciones_previas:Q", title="Interrupciones previas"),
            y=alt.Y("duracion_winsor_min:Q", title="Duración winsorizada (min)"),
            color=alt.Color("segmento_nombre:N", title="Segmento"),
            tooltip=["origen_anonimizado", "segmento_nombre", "duracion_winsor_min", "interrupciones_previas"],
        )
        .properties(height=270, title="Segmentos K-means: duración vs. interrupciones")
    )
    st.altair_chart(scatter_k, use_container_width=True)

    seg_resumen = (
        filtrado.groupby(["segmento_nombre", "accion_segmento"], as_index=False)
        .agg(
            registros=("id_registro", "count"),
            promedio_min=("duracion_winsor_min", "mean"),
            interr_prom=("interrupciones_previas", "mean"),
        )
        .sort_values("promedio_min", ascending=False)
    )
    seg_resumen["promedio_min"] = seg_resumen["promedio_min"].round(1)
    seg_resumen["interr_prom"] = seg_resumen["interr_prom"].round(2)

    st.dataframe(seg_resumen, use_container_width=True, hide_index=True)

    if not seg_resumen.empty:
        top_seg = seg_resumen.iloc[0]
        st.info(
            f"**Recomendación principal:** Enfoca tu primera intervención en **{top_seg['segmento_nombre']}** "
            f"({top_seg['promedio_min']} min promedio): *{top_seg['accion_segmento']}*"
        )