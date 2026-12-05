import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="AndesRetail · Segmentación de clientes", page_icon="🛍️", layout="wide")

RFM = ["Recencia_Dias", "Frecuencia_Compras", "Gasto_Total_USD"]
NUM_EJES = ["Recencia_Dias", "Frecuencia_Compras", "Gasto_Total_USD", "Antiguedad_Meses", "Articulos_Por_Orden",
            "Descuento_Promedio_Pct", "Puntaje_Satisfaccion", "PC1", "PC2", "PC3"]


@st.cache_data
def cargar_datos():
    return pd.read_csv("clientes_segmentados.csv")


@st.cache_resource
def cargar_modelos():
    return joblib.load("transformador_rfm.joblib"), joblib.load("modelo_kmeans.joblib"), joblib.load("pca_rfm.joblib")


@st.cache_data
def cargar_json(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


df = cargar_datos()
transformador, kmeans, pca = cargar_modelos()
SEG = cargar_json("segmentos.json")
META = cargar_json("metadata_modelo.json")
COLORES = {v["etiqueta"]: v["color"] for v in SEG.values()}
INFO = {v["etiqueta"]: v for v in SEG.values()}
ORDEN = [v["etiqueta"] for v in sorted(SEG.values(), key=lambda s: -df.loc[df["Segmento"] == s["etiqueta"], "Gasto_Total_USD"].mean())]

# ------------------------------------------------------------------ encabezado
st.markdown(
    """
    <div style="background:linear-gradient(120deg,#0f172a,#0f766e);padding:26px 32px;border-radius:14px;color:white;margin-bottom:12px">
      <h1 style="margin:0;color:white">🛍️ AndesRetail — Inteligencia Comercial y Segmentación de Clientes</h1>
      <p style="margin:8px 0 0 0;font-size:1.05rem">Analítica descriptiva, clustering RFM (Yeo-Johnson + K-means, k = %d) y clasificación de clientes nuevos
      para diseñar estrategias de retención y fidelización en Latinoamérica.</p>
    </div>
    """ % META["k"],
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ panel lateral de filtros globales
st.sidebar.header("🎛️ Filtros Globales")
st.sidebar.caption("Aplican a las pestañas de Resumen y de Exploración Visual.")
seg_sel = st.sidebar.multiselect("Segmento / Clúster", ORDEN, default=ORDEN)
pais_sel = st.sidebar.multiselect("País", sorted(df["Pais"].unique()), default=sorted(df["Pais"].unique()))
cat_sel = st.sidebar.multiselect("Categoría Favorita", sorted(df["Categoria_Favorita"].unique()), default=sorted(df["Categoria_Favorita"].unique()))
canal_sel = st.sidebar.multiselect("Canal Principal", sorted(df["Canal_Principal"].unique()), default=sorted(df["Canal_Principal"].unique()))
g_min, g_max = float(df["Gasto_Total_USD"].min()), float(df["Gasto_Total_USD"].max())
r_min, r_max = int(df["Recencia_Dias"].min()), int(df["Recencia_Dias"].max())
gasto_rng = st.sidebar.slider("Gasto Total (USD)", g_min, g_max, (g_min, g_max))
rec_rng = st.sidebar.slider("Recencia (días)", r_min, r_max, (r_min, r_max))

filtro = (
    df["Segmento"].isin(seg_sel) & df["Pais"].isin(pais_sel) & df["Categoria_Favorita"].isin(cat_sel)
    & df["Canal_Principal"].isin(canal_sel) & df["Gasto_Total_USD"].between(*gasto_rng) & df["Recencia_Dias"].between(*rec_rng)
)
dff = df[filtro]
st.sidebar.download_button("⬇️ Descargar base filtrada (CSV)", dff.to_csv(index=False).encode("utf-8-sig"),
                           file_name="clientes_filtrados.csv", mime="text/csv", disabled=dff.empty)
st.sidebar.caption(f"{len(dff):,} de {len(df):,} clientes cumplen los filtros.")

tab1, tab2, tab3, tab4 = st.tabs(["📊 1. Resumen Ejecutivo y KPIs", "🔍 2. Exploración Visual de Clústeres",
                                  "🎯 3. Simulador de Nuevos Clientes", "🧪 4. Metodología y Auditoría"])

# ------------------------------------------------------------------ pestaña 1
with tab1:
    if dff.empty:
        st.warning("Ningún cliente cumple los filtros seleccionados. Amplía los filtros del panel lateral.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        g_all, r_all, s_all = df["Gasto_Total_USD"].mean(), df["Recencia_Dias"].mean(), df["Puntaje_Satisfaccion"].mean()
        c1.metric("Clientes Seleccionados", f"{len(dff):,}", f"{100 * len(dff) / len(df):.1f}% de cartera", delta_color="off")
        c2.metric("Gasto Promedio (USD)", f"${dff['Gasto_Total_USD'].mean():,.2f}", f"{dff['Gasto_Total_USD'].mean() - g_all:+,.2f} vs. global")
        c3.metric("Recencia Media (Días)", f"{dff['Recencia_Dias'].mean():.1f} días", f"{dff['Recencia_Dias'].mean() - r_all:+.1f} d vs. global", delta_color="inverse")
        c4.metric("Satisfacción Promedio", f"{dff['Puntaje_Satisfaccion'].mean():.2f} / 5.0", f"{dff['Puntaje_Satisfaccion'].mean() - s_all:+.2f} vs. global")
        c5.metric("Ingresos Acumulados", f"${dff['Gasto_Total_USD'].sum():,.0f}", f"{100 * dff['Gasto_Total_USD'].sum() / df['Gasto_Total_USD'].sum():.1f}% del total", delta_color="off")

        st.subheader("📋 Tabla Comparativa por Segmento y Estrategia Comercial")
        t = dff.groupby("Segmento").agg(Clientes=("CustomerID", "count"), Gasto=("Gasto_Total_USD", "mean"), Ingresos=("Gasto_Total_USD", "sum"),
                                        Frecuencia=("Frecuencia_Compras", "mean"), Recencia=("Recencia_Dias", "mean"),
                                        Satisfaccion=("Puntaje_Satisfaccion", "mean"), Antiguedad=("Antiguedad_Meses", "mean")).reset_index()
        t["% Clientes"] = 100 * t["Clientes"] / t["Clientes"].sum()
        t["% Ingresos"] = 100 * t["Ingresos"] / t["Ingresos"].sum()
        t["Descripción del Perfil"] = t["Segmento"].map(lambda s: INFO[s]["descripcion"])
        t["Oferta Comercial Recomendada"] = t["Segmento"].map(lambda s: INFO[s]["oferta"])
        t = t.sort_values("Gasto", ascending=False)
        t = t[["Segmento", "Clientes", "% Clientes", "% Ingresos", "Gasto", "Frecuencia", "Recencia", "Satisfaccion", "Antiguedad",
               "Descripción del Perfil", "Oferta Comercial Recomendada"]].rename(columns={"Gasto": "Gasto Prom. (USD)", "Recencia": "Recencia (Días)",
                                                                                        "Satisfaccion": "Satisfacción", "Antiguedad": "Antigüedad (Meses)"})
        st.dataframe(t.round(2), use_container_width=True, hide_index=True)

        st.subheader("🌎 Composición de la Cartera y Participación de Valor")
        dim = st.radio("Ver composición por:", ["Pais", "Categoria_Favorita", "Canal_Principal"], horizontal=True,
                       format_func=lambda x: {"Pais": "País", "Categoria_Favorita": "Categoría Favorita", "Canal_Principal": "Canal Principal"}[x])
        ca, cb = st.columns(2)
        comp = dff.groupby([dim, "Segmento"]).size().reset_index(name="Clientes")
        fig_c = px.bar(comp, x=dim, y="Clientes", color="Segmento", color_discrete_map=COLORES, barmode="stack",
                       title=f"Clientes por {dim.replace('_', ' ')} y segmento")
        ca.plotly_chart(fig_c, use_container_width=True)
        val = dff.groupby("Segmento")["Gasto_Total_USD"].sum().reset_index()
        fig_p = px.pie(val, names="Segmento", values="Gasto_Total_USD", color="Segmento", color_discrete_map=COLORES, hole=0.45,
                       title="Participación de cada segmento en los ingresos")
        cb.plotly_chart(fig_p, use_container_width=True)

# ------------------------------------------------------------------ pestaña 2
with tab2:
    st.subheader("Exploración visual de los clústeres")
    if dff.empty:
        st.warning("Ningún cliente cumple los filtros seleccionados.")
    else:
        modo = st.radio("Tipo de gráfico", ["2D", "3D"], horizontal=True)
        cx, cy, cz = st.columns(3)
        x = cx.selectbox("Eje X", NUM_EJES, index=NUM_EJES.index("Recencia_Dias"))
        y = cy.selectbox("Eje Y", NUM_EJES, index=NUM_EJES.index("Frecuencia_Compras"))
        z = cz.selectbox("Eje Z (solo 3D)", NUM_EJES, index=NUM_EJES.index("Gasto_Total_USD"), disabled=(modo == "2D"))
        hover = ["CustomerID", "Pais", "Canal_Principal", "Segmento"]
        if modo == "2D":
            fig = px.scatter(dff, x=x, y=y, color="Segmento", color_discrete_map=COLORES, hover_data=hover, opacity=0.8, height=600)
        else:
            fig = px.scatter_3d(dff, x=x, y=y, z=z, color="Segmento", color_discrete_map=COLORES, hover_data=hover, opacity=0.8, height=700)
            fig.update_traces(marker_size=3.5)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Haz clic en la leyenda para ocultar un segmento. PC1, PC2 y PC3 son los componentes principales del RFM transformado.")

        st.subheader("Distribución de una variable por segmento")
        var = st.selectbox("Variable", NUM_EJES[:7], index=2)
        st.plotly_chart(px.box(dff, x="Segmento", y=var, color="Segmento", color_discrete_map=COLORES, points="outliers"), use_container_width=True)

# ------------------------------------------------------------------ pestaña 3
with tab3:
    st.subheader("Clasificación de un cliente nuevo")
    st.write("Captura los datos del cliente. Se aplican **la misma transformación (Yeo-Johnson y estandarización) del entrenamiento** y el modelo "
             "K-means serializado para asignarle un segmento. El segmento se decide con Recencia, Frecuencia y Gasto (RFM); los demás datos son informativos.")
    with st.form("form_cliente"):
        f1, f2, f3 = st.columns(3)
        pais = f1.selectbox("País", sorted(df["Pais"].unique()))
        cat = f2.selectbox("Categoría favorita", sorted(df["Categoria_Favorita"].unique()))
        canal = f3.selectbox("Canal principal", sorted(df["Canal_Principal"].unique()))
        g1, g2, g3 = st.columns(3)
        rec = g1.number_input("Recencia (días desde su última compra)", min_value=0, value=30, step=1)
        frec = g2.number_input("Frecuencia (número de pedidos)", min_value=1, max_value=200, value=6, step=1)
        gasto = g3.number_input("Gasto total acumulado (USD)", min_value=1.0, max_value=10000.0, value=500.0, step=10.0)
        h1, h2, h3, h4 = st.columns(4)
        antig = h1.number_input("Antigüedad (meses)", min_value=1, max_value=120, value=12, step=1)
        arts = h2.number_input("Artículos por orden", min_value=1.0, max_value=10.0, value=2.5, step=0.1)
        desc = h3.number_input("Descuento promedio (%)", min_value=0.0, max_value=100.0, value=10.0, step=0.5)
        sat = h4.number_input("Satisfacción (1 a 5)", min_value=1.0, max_value=5.0, value=4.0, step=0.1)
        enviar = st.form_submit_button("🎯 Clasificar cliente")

    if enviar:
        ticket = gasto / frec
        if ticket > META["rangos_validos"]["ticket_promedio_maximo"]:
            st.error(f"El ticket promedio (${ticket:,.0f} por pedido) supera el máximo válido (${META['rangos_validos']['ticket_promedio_maximo']:,}). Revisa el gasto y la frecuencia.")
        else:
            nuevo = pd.DataFrame([[rec, frec, gasto]], columns=RFM)
            z_nuevo = transformador.transform(nuevo)                 # mismo scaler / transformación del entrenamiento
            cl = int(kmeans.predict(z_nuevo)[0])
            seg = SEG[str(cl)]
            st.success(f"Segmento asignado: **{seg['etiqueta']}**")
            m1, m2 = st.columns([2, 1])
            m1.markdown("**Descripción del perfil**"); m1.write(seg["descripcion"])
            m1.markdown("**Oferta comercial recomendada**"); m1.info(seg["oferta"])
            prom = df[df["Segmento"] == seg["etiqueta"]]
            m2.metric("Gasto del cliente vs. promedio del segmento", f"${gasto:,.0f}", f"{gasto - prom['Gasto_Total_USD'].mean():+,.0f} USD")
            m2.metric("Recencia del cliente vs. promedio del segmento", f"{rec} días", f"{rec - prom['Recencia_Dias'].mean():+.0f} d", delta_color="inverse")
            m2.metric("Frecuencia del cliente vs. promedio del segmento", f"{frec}", f"{frec - prom['Frecuencia_Compras'].mean():+.1f}")

            # posición del cliente nuevo entre los clústeres (PCA)
            pc = pca.transform(z_nuevo)[0]
            fig = px.scatter(df, x="PC1", y="PC2", color="Segmento", color_discrete_map=COLORES, opacity=0.45, height=500)
            fig.add_scatter(x=[pc[0]], y=[pc[1]], mode="markers", name="Cliente nuevo", marker=dict(symbol="star", size=20, color="black", line=dict(width=1, color="white")))
            fig.update_layout(title="Ubicación del cliente nuevo entre los segmentos")
            st.plotly_chart(fig, use_container_width=True)

            dist = np.linalg.norm(kmeans.cluster_centers_ - z_nuevo, axis=1)
            tabla_d = pd.DataFrame({"Segmento": [SEG[str(i)]["etiqueta"] for i in range(len(dist))], "Distancia al centroide": dist}).sort_values("Distancia al centroide")
            st.caption("Distancia del cliente a cada centroide (en el espacio transformado; menor = más parecido).")
            st.dataframe(tabla_d.round(3), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ pestaña 4
with tab4:
    st.subheader("Metodología y auditoría del modelo")
    st.markdown(
        f"""
1. **Limpieza:** {META['registros_iniciales']:,} registros iniciales → **{META['registros_finales']:,}** clientes válidos.
2. **Imputación:** satisfacción con la mediana y canal con la moda (variables que no entran al clustering).
3. **Variables del clustering:** Recencia, Frecuencia y Gasto (RFM); las demás se usan para caracterizar los segmentos.
4. **Transformación:** {META['transformacion']} (reduce la asimetría del gasto y pone las tres variables en la misma escala).
5. **Número de clústeres:** k = {META['k']}, con silueta = {META['silueta_final']:.3f}; elegido con codo, silueta, Calinski-Harabasz, Davies-Bouldin y estabilidad.
6. **Codificación:** {META['codificacion']}.
        """
    )
    st.markdown("**Registros eliminados en la limpieza**")
    st.dataframe(pd.DataFrame(META["limpieza"]).rename(columns={"motivo": "Motivo", "registros": "Registros"}), hide_index=True, use_container_width=True)
    st.markdown("**Métricas por número de clústeres**")
    st.dataframe(pd.DataFrame(META["metricas_k"]).round(3), hide_index=True, use_container_width=True)
    st.markdown("**Versiones de las librerías con que se entrenó**")
    st.json(META["versiones"])
