# -*- coding: utf-8 -*-
"""Prototipo web (Streamlit) del agente de navegacion urbana RL + GNN.

Demo interactiva: configurar una ciudad sintetica, elegir origen/destino, y comparar
la ruta del agente Graph-DQN contra Dijkstra y A*, con animacion de la onda de
congestion y evaluacion Monte Carlo. Usa el nucleo validado en trafico_core.py.

Ejecutar:  streamlit run app.py
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import time

import numpy as np
import networkx as nx
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

import trafico_core as core

st.set_page_config(page_title="Navegación urbana RL + GNN", layout="wide", page_icon="🚦")

NIVELES_SATURACION = {"Bajo": 0.6, "Medio": 1.0, "Alto": 1.5}
COLOR_POLITICA = {
    "Agente RL (GNN)": "#2ca02c",
    "Dijkstra reactivo": "#ff7f0e",
    "A* estático": "#1f77b4",
}
SEMILLA_ESCENARIO = 12345  # semilla fija de la dinamica, para comparar de forma justa


# ---------------------------------------------------------------------------
# Carga de recursos (cacheados)
# ---------------------------------------------------------------------------
@st.cache_resource
def cargarModelo():
    """Carga el agente entrenado desde modelo_agente.pt, o None si no existe."""
    if not os.path.exists("modelo_agente.pt"):
        return None
    return core.cargarAgente("modelo_agente.pt")


def obtenerCiudad(tamano, semilla):
    """Genera (o recupera) la ciudad actual en el estado de sesion."""
    clave = (int(tamano), int(semilla))
    if st.session_state.get("clave_ciudad") != clave:
        st.session_state.clave_ciudad = clave
        st.session_state.grafo = core.generarTopologiaUrbana(int(tamano), int(semilla))
        # Reinicia el par origen/destino al cambiar de ciudad.
        st.session_state.origen = None
        st.session_state.destino = None
    return st.session_state.grafo


def posicionesDibujo(grafo):
    """Convierte posiciones (fila, columna) a coordenadas de dibujo (x=col, y=-fila)."""
    posiciones = nx.get_node_attributes(grafo, "pos")
    return {nodo: (p[1], -p[0]) for nodo, p in posiciones.items()}


# ---------------------------------------------------------------------------
# Figura del grafo
# ---------------------------------------------------------------------------
def figuraCiudad(grafo, congestion, rutas=None, origen=None, destino=None,
                 posicionAgente=None, titulo=""):
    """Construye una figura Plotly de la ciudad con congestion y rutas.

    Args:
        grafo (networkx.Graph): topologia.
        congestion (dict): {(a, b): ratio densidad/capacidad} por arista.
        rutas (dict): {nombre_politica: [nodos]} a superponer.
        origen (int): nodo origen a resaltar.
        destino (int): nodo destino a resaltar.
        posicionAgente (int): nodo donde dibujar el agente (para animacion).
        titulo (str): titulo de la figura.

    Returns:
        plotly.graph_objects.Figure
    """
    xy = posicionesDibujo(grafo)
    figura = go.Figure()

    # Aristas coloreadas por congestion (rojo mas intenso = mas congestionada).
    for (nodoA, nodoB), ratio in congestion.items():
        intensidad = min(ratio, 2.0) / 2.0
        color = f"rgb({int(70 + 185 * intensidad)},{int(90 * (1 - intensidad))},{int(90 * (1 - intensidad))})"
        x0, y0 = xy[nodoA]
        x1, y1 = xy[nodoB]
        figura.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines",
            line=dict(width=2 + 5 * intensidad, color=color),
            hoverinfo="skip", showlegend=False))

    # Rutas de las politicas.
    if rutas:
        for nombre, ruta in rutas.items():
            if not ruta:
                continue
            xs = [xy[n][0] for n in ruta]
            ys = [xy[n][1] for n in ruta]
            figura.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines",
                line=dict(width=4, color=COLOR_POLITICA.get(nombre, "#444")),
                name=nombre, opacity=0.9))

    # Nodos (con customdata para captar clicks).
    figura.add_trace(go.Scatter(
        x=[xy[n][0] for n in grafo.nodes()],
        y=[xy[n][1] for n in grafo.nodes()],
        mode="markers",
        marker=dict(size=15, color="lightgray", line=dict(width=1, color="gray")),
        customdata=list(grafo.nodes()),
        hovertemplate="Nodo %{customdata}<extra></extra>",
        showlegend=False))

    # Origen, destino y agente.
    if origen is not None:
        figura.add_trace(go.Scatter(x=[xy[origen][0]], y=[xy[origen][1]], mode="markers",
                                    marker=dict(size=24, color="#2ca02c"), name="Origen"))
    if destino is not None:
        figura.add_trace(go.Scatter(x=[xy[destino][0]], y=[xy[destino][1]], mode="markers",
                                    marker=dict(size=24, color="#9467bd", symbol="star"),
                                    name="Destino"))
    if posicionAgente is not None:
        figura.add_trace(go.Scatter(x=[xy[posicionAgente][0]], y=[xy[posicionAgente][1]],
                                    mode="markers",
                                    marker=dict(size=20, color="#d62728", symbol="circle-open",
                                                line=dict(width=4)),
                                    name="Agente"))

    figura.update_layout(
        title=titulo, showlegend=True, height=560,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="white")
    return figura


def rutaDe(grafo, politica, saturacion, origen, destino):
    """Devuelve el recorrido (lista de nodos) de una politica en el escenario."""
    resultado = core.rollearConHistorial(grafo.copy(), politica, saturacion,
                                          SEMILLA_ESCENARIO, origen, destino)
    return resultado["recorrido"], resultado["tiempoViaje"], resultado["exito"]


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------
agente = cargarModelo()

st.sidebar.title("🚦 Configuración")
tamano = st.sidebar.slider("Tamaño de la ciudad (lado de la grilla)", 5, 9, 6)
nombreNivel = st.sidebar.radio("Nivel de saturación del tráfico", list(NIVELES_SATURACION),
                               index=1, horizontal=True)
saturacion = NIVELES_SATURACION[nombreNivel]

if "semilla_ciudad" not in st.session_state:
    st.session_state.semilla_ciudad = 1
if st.sidebar.button("🎲 Nueva ciudad"):
    st.session_state.semilla_ciudad += 1

grafo = obtenerCiudad(tamano, st.session_state.semilla_ciudad)
nodos = list(grafo.nodes())

st.sidebar.markdown("**Origen y destino**")
st.sidebar.caption("Hacé clic en dos nodos del mapa, o usá los controles.")
if st.sidebar.button("🎯 Par aleatorio lejano"):
    o, d = core.muestrearParLejano(grafo, np.random.default_rng(st.session_state.semilla_ciudad + 7))
    st.session_state.origen, st.session_state.destino = o, d
if st.sidebar.button("↺ Reiniciar selección"):
    st.session_state.origen = None
    st.session_state.destino = None

st.session_state.setdefault("origen", None)
st.session_state.setdefault("destino", None)

# Selectores numericos (respaldo siempre funcional).
col_o, col_d = st.sidebar.columns(2)
st.session_state.origen = col_o.selectbox("Origen", [None] + nodos,
                                          index=([None] + nodos).index(st.session_state.origen)
                                          if st.session_state.origen in nodos else 0)
st.session_state.destino = col_d.selectbox("Destino", [None] + nodos,
                                           index=([None] + nodos).index(st.session_state.destino)
                                           if st.session_state.destino in nodos else 0)

if agente is None:
    st.sidebar.error("Falta modelo_agente.pt. Entrenalo con:\n\npython entrenar_y_exportar.py")

# ---------------------------------------------------------------------------
# Cuerpo principal
# ---------------------------------------------------------------------------
st.title("Navegación urbana con Aprendizaje por Refuerzo y GNN")
st.caption("Prototipo interactivo — el agente Graph-DQN decide en vivo y se compara con "
           "Dijkstra y A\\* sobre una ciudad sintética con congestión dinámica.")

pestanas = st.tabs(["🗺️ Comparación de rutas", "🎬 Animación", "📊 Evaluación Monte Carlo"])

# ===== Pestaña 1: comparación =====
with pestanas[0]:
    origen, destino = st.session_state.origen, st.session_state.destino
    politicas = {"Dijkstra reactivo": core.politicaDijkstraReactiva,
                 "A* estático": core.politicaAEstrellaEstatica}
    if agente is not None:
        politicas["Agente RL (GNN)"] = core.politicaAgenteRL(agente)

    if origen is None or destino is None or origen == destino:
        st.info("Elegí un **origen** y un **destino** distintos (clic en el mapa o en la barra lateral).")
        congestionInicial = {(a, b): grafo[a][b].get("base_density", 0.3) / grafo[a][b]["capacity"]
                             for a, b in grafo.edges()}
        evento = st.plotly_chart(figuraCiudad(grafo, congestionInicial, titulo="Ciudad"),
                                 use_container_width=True, on_select="rerun", key="mapa0")
    else:
        rutas, metricas = {}, []
        for nombre, politica in politicas.items():
            recorrido, tiempo, exito = rutaDe(grafo, politica, saturacion, origen, destino)
            rutas[nombre] = recorrido
            metricas.append((nombre, tiempo, exito))
        # Congestion inicial para el mapa.
        entornoTmp = core.TrafficGraphEnv(grafo=grafo.copy(), nivelSaturacion=saturacion)
        entornoTmp.reset(seed=SEMILLA_ESCENARIO, options={"origen": origen, "destino": destino})
        congestion = {(a, b): entornoTmp.grafo[a][b]["density"] / entornoTmp.grafo[a][b]["capacity"]
                      for a, b in grafo.edges()}

        col_mapa, col_met = st.columns([3, 1])
        with col_mapa:
            evento = st.plotly_chart(
                figuraCiudad(grafo, congestion, rutas, origen, destino,
                             titulo=f"Rutas ({nombreNivel} saturación)"),
                use_container_width=True, on_select="rerun", key="mapa1")
        with col_met:
            st.markdown("### Tiempo de viaje")
            attRef = next((t for n, t, e in metricas if n == "Dijkstra reactivo"), None)
            for nombre, tiempo, exito in metricas:
                delta = None
                if attRef and nombre == "Agente RL (GNN)":
                    delta = f"{100 * (tiempo - attRef) / attRef:+.0f}% vs Dijkstra"
                st.metric(nombre, f"{tiempo:.1f}" + ("" if exito else " ⚠️"), delta,
                          delta_color="inverse")
            st.caption("Menor es mejor. ⚠️ = no llegó al destino.")

    # Captura de clicks en el mapa (selecciona origen/destino).
    seleccion = getattr(evento, "selection", None) if evento else None
    if seleccion and seleccion.get("points"):
        for punto in seleccion["points"]:
            nodoClic = punto.get("customdata")
            if isinstance(nodoClic, list):
                nodoClic = nodoClic[0]
            if nodoClic is None:
                continue
            if st.session_state.get("ultimo_clic") == (punto.get("point_index"), nodoClic):
                continue
            st.session_state.ultimo_clic = (punto.get("point_index"), nodoClic)
            if st.session_state.origen is None:
                st.session_state.origen = int(nodoClic)
            elif st.session_state.destino is None and int(nodoClic) != st.session_state.origen:
                st.session_state.destino = int(nodoClic)
            else:
                st.session_state.origen = int(nodoClic)
                st.session_state.destino = None
            st.rerun()

# ===== Pestaña 2: animación =====
with pestanas[1]:
    origen, destino = st.session_state.origen, st.session_state.destino
    if agente is None:
        st.warning("Se necesita el modelo entrenado (modelo_agente.pt) para animar al agente.")
    elif origen is None or destino is None or origen == destino:
        st.info("Elegí origen y destino en la pestaña de comparación o en la barra lateral.")
    else:
        historial = core.rollearConHistorial(grafo.copy(), core.politicaAgenteRL(agente),
                                              saturacion, SEMILLA_ESCENARIO, origen, destino)
        recorrido = historial["recorrido"]
        congestiones = historial["congestiones"]
        totalPasos = len(recorrido) - 1
        st.caption(f"El agente recorre {totalPasos} tramos. Deslizá el paso o reproducí la animación.")

        colreproducir, colslider = st.columns([1, 4])
        reproducir = colreproducir.button("▶ Reproducir")
        paso = colslider.slider("Paso", 0, totalPasos, 0)

        contenedor = st.empty()

        def dibujarPaso(indice):
            figura = figuraCiudad(grafo, congestiones[indice],
                                  rutas={"Agente RL (GNN)": recorrido[:indice + 1]},
                                  origen=origen, destino=destino,
                                  posicionAgente=recorrido[indice],
                                  titulo=f"Paso {indice}/{totalPasos}")
            contenedor.plotly_chart(figura, use_container_width=True)

        if reproducir:
            for indice in range(totalPasos + 1):
                dibujarPaso(indice)
                time.sleep(0.4)
        else:
            dibujarPaso(paso)

# ===== Pestaña 3: Monte Carlo =====
with pestanas[2]:
    if agente is None:
        st.warning("Se necesita el modelo entrenado (modelo_agente.pt) para la evaluación.")
    else:
        st.markdown("Corre muchos escenarios aleatorios y compara al agente contra los baselines.")
        numero = st.slider("Cantidad de escenarios", 20, 300, 100, step=20)
        if st.button("Correr evaluación Monte Carlo"):
            ciudades = [core.generarTopologiaUrbana(int(tamano), semilla=500 + i) for i in range(6)]
            politicas_mc = {"A* estatico": core.politicaAEstrellaEstatica,
                            "Dijkstra reactivo": core.politicaDijkstraReactiva,
                            "Agente RL (GNN)": core.politicaAgenteRL(agente)}
            with st.spinner("Simulando escenarios..."):
                datos = core.evaluarDetallado([agente], ciudades, saturacion, numero, semillaBase=5000)
                resumen = core.resumirMetricas(datos)
            pares = datos["paresATT"]
            rl = np.array(pares["rl"])
            dij = np.array(pares["dijkstra"])

            c1, c2, c3 = st.columns(3)
            c1.metric("ATT medio — RL", f"{resumen['Agente RL (GNN)']['ATT']:.1f}")
            c2.metric("ATT medio — Dijkstra", f"{resumen['Dijkstra reactivo']['ATT']:.1f}")
            if len(rl):
                c3.metric("RL gana en", f"{100 * np.mean(rl < dij):.0f}% de los viajes")

            if len(rl) > 1:
                diferencias = rl - dij
                _, pvalor = stats.wilcoxon(rl, dij)
                st.markdown(f"**Diferencia media (RL − Dijkstra):** {diferencias.mean():+.2f}  |  "
                            f"**p-valor (Wilcoxon):** {pvalor:.2g}  "
                            f"{'✅ significativo' if pvalor < 0.05 else '❌ no significativo'}")
                figura = go.Figure(go.Histogram(x=diferencias, nbinsx=25, marker_color="#2ca02c"))
                figura.add_vline(x=0, line_dash="dash", line_color="black")
                figura.update_layout(
                    title="Distribución de la diferencia de ATT (RL − Dijkstra); < 0 = el RL gana",
                    xaxis_title="Diferencia de ATT", yaxis_title="Escenarios", height=380,
                    margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(figura, use_container_width=True)
