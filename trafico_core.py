# -*- coding: utf-8 -*-
"""Nucleo reutilizable del agente RL+GNN de navegacion urbana.

Extraido del notebook agente_rl_gnn_trafico.ipynb (mismo codigo validado).
Usado por la app Streamlit (app.py) y por el script de entrenamiento/export.
"""

import random
import math
from collections import deque, namedtuple

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy import stats

import torch
import torch.nn as nn
import torch.nn.functional as F

import gymnasium as gym
from gymnasium import spaces

from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATv2Conv

# Dispositivo: GPU si esta disponible (recomendado en Colab), CPU en caso contrario.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Dispositivo de computo: {DEVICE}")


def fijarSemilla(semilla):
    """Fija la semilla global de random, numpy y torch para reproducibilidad.

    Args:
        semilla (int): valor de la semilla a aplicar en todos los generadores.
    """
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


SEMILLA_GLOBAL = 42
fijarSemilla(SEMILLA_GLOBAL)


# --- Constantes de modelado del problema ---------------------------------

# Features de nodo: [es_actual, es_destino, x_norm, y_norm, grado_norm, fase_sin, fase_cos].
# Las dos ultimas codifican la fase temporal del trafico, clave para la anticipacion.
DIMENSION_FEATURES_NODO = 7

# Cada arista se describe con 5 features: [longitud_norm, tiempo_transito_norm, ratio_congestion,
# velocidad_norm, emisiones_norm].
DIMENSION_FEATURES_ARISTA = 5

# En una grilla urbana el grado maximo de una interseccion es 4 (N, S, E, O).
MAXIMO_VECINOS = 4

# Escalas de normalizacion de las features de arista.
ESCALA_LONGITUD = 2.0
ESCALA_TIEMPO_TRANSITO = 6.0
ESCALA_EMISIONES = 1.5

# Parametros de la funcion de costo multi-objetivo (latencia + emisiones).
PESO_TIEMPO = 1.0
PESO_EMISIONES = 0.3

# Velocidad en flujo libre (coherente con velocidadLibre del generador de topologias).
VELOCIDAD_LIBRE = 1.0

# Coeficientes del factor de emision por distancia segun la velocidad (curva en U
# simplificada): mas emisiones a baja velocidad por el regimen de arranque y frenado.
EMISION_K1 = 0.3
EMISION_K2 = 0.2
EMISION_K3 = 0.1

# Sensibilidad de la funcion BPR a la congestion (mayor => atravesar congestion penaliza mas).
ALPHA_BPR = 0.5

# Intensidad del foco de congestion movil, en multiplos de la capacidad de la via.
# Un valor alto hace que rodear el foco sea mucho mas barato que atravesarlo.
FACTOR_ONDA = 3.0

# Peso del reward shaping potencial hacia el destino (solo afecta el entrenamiento).
PESO_SHAPING = 1.5

# Recompensas del entorno.
BONUS_LLEGADA = 30.0
PENALIZACION_ACCION_INVALIDA = 5.0

# Periodo (en pasos) del patron temporal de congestion. Determina la velocidad de la onda.
# Ajustado a 12: con una onda mas rapida la vision del peso *actual* de Dijkstra queda
# desactualizada durante el viaje, lo que premia la anticipacion del agente RL.
PERIODO_TRAFICO = 12

# Distancia minima (en fraccion del lado de la grilla) entre origen y destino. Viajes mas
# largos hacen que anticipar la onda de congestion tenga un valor real frente a reaccionar.
FACTOR_DISTANCIA_OD = 1.0


# --- Configuracion del experimento ---------------------------------------
TAMANOS_ENTRENAMIENTO = [6, 7]      # grillas vistas durante el entrenamiento
TAMANOS_NO_VISTOS = [8, 9]          # grillas reservadas para el test de generalizacion
NUMERO_SEMILLAS = 3                 # numero de agentes entrenados (rigor estadistico)
NUMERO_EPISODIOS = 1500             # episodios de entrenamiento por agente
EPSILON_INICIAL = 1.0
EPSILON_FINAL = 0.05
EPSILON_DECAIMIENTO = 0.997
NIVEL_SATURACION_ENTRENAMIENTO = 1.0

# Conjunto de topologias de entrenamiento (reproducible).


def generarTopologiaUrbana(tamano, semilla, probabilidadQuitarVia=0.06, velocidadLibre=1.0):
    """Genera una ciudad sintetica como grafo NetworkX con atributos de via.

    Construye una grilla de tamano x tamano, elimina algunas vias al azar sin
    desconectar la red y asigna a cada arista: longitud, capacidad, densidad base
    y tiempo en flujo libre. Las posiciones de los nodos sirven de heuristica para A*.

    Args:
        tamano (int): lado de la grilla; la ciudad tendra tamano*tamano intersecciones.
        semilla (int): semilla del generador aleatorio para reproducibilidad.
        probabilidadQuitarVia (float): probabilidad de intentar eliminar cada via.
        velocidadLibre (float): velocidad de referencia para el tiempo en flujo libre.

    Returns:
        networkx.Graph: grafo conexo con atributo de grafo 'size', de nodo ('pos') y de
        arista ('length', 'capacity', 'base_density', 't_free').
    """
    generador = np.random.default_rng(semilla)
    grillaBase = nx.grid_2d_graph(tamano, tamano)

    grafo = nx.Graph()
    grafo.graph["size"] = tamano
    for (fila, columna) in grillaBase.nodes():
        idNodo = fila * tamano + columna
        grafo.add_node(idNodo, pos=(float(fila), float(columna)))

    for (nodoA, nodoB) in grillaBase.edges():
        idA = nodoA[0] * tamano + nodoA[1]
        idB = nodoB[0] * tamano + nodoB[1]
        grafo.add_edge(idA, idB)

    # Eliminacion de vias al azar manteniendo la conectividad de la red.
    aristas = list(grafo.edges())
    generador.shuffle(aristas)
    for (idA, idB) in aristas:
        if generador.random() < probabilidadQuitarVia:
            grafo.remove_edge(idA, idB)
            if not nx.is_connected(grafo):
                grafo.add_edge(idA, idB)

    # Atributos heterogeneos por via.
    posiciones = nx.get_node_attributes(grafo, "pos")
    for (idA, idB) in grafo.edges():
        distancia = math.dist(posiciones[idA], posiciones[idB])
        longitud = distancia * float(generador.uniform(0.8, 1.4))
        capacidad = float(generador.uniform(0.8, 1.6))
        densidadBase = float(generador.uniform(0.1, 0.5)) * capacidad
        grafo[idA][idB]["length"] = longitud
        grafo[idA][idB]["capacity"] = capacidad
        grafo[idA][idB]["base_density"] = densidadBase
        grafo[idA][idB]["t_free"] = longitud / velocidadLibre

    return grafo


def muestrearParLejano(grafo, generador):
    """Muestrea un par (origen, destino) separados al menos FACTOR_DISTANCIA_OD*(lado-1).

    Asegura viajes lo bastante largos como para que anticipar la congestion tenga valor.

    Args:
        grafo (networkx.Graph): topologia sobre la que muestrear.
        generador (numpy.random.Generator): generador aleatorio reproducible.

    Returns:
        tuple: (origen, destino) como enteros.
    """
    nodos = list(grafo.nodes())
    lado = grafo.graph.get("size", int(round(math.sqrt(grafo.number_of_nodes()))))
    umbral = FACTOR_DISTANCIA_OD * (lado - 1)
    posiciones = nx.get_node_attributes(grafo, "pos")
    origen = destino = int(generador.choice(nodos))
    for _ in range(80):
        origen = int(generador.choice(nodos))
        destino = int(generador.choice(nodos))
        if origen == destino:
            continue
        if abs(posiciones[origen][0] - posiciones[destino][0]) + \
                abs(posiciones[origen][1] - posiciones[destino][1]) >= umbral:
            return origen, destino
    return origen, destino


class TrafficGraphEnv(gym.Env):
    """Entorno de RL de navegacion sobre una red vial con congestion predecible.

    La observacion es un objeto torch_geometric.data.Data (no un array clasico),
    porque el agente usa una GNN. Aun asi, el entorno respeta la interfaz Gymnasium.

    Attributes:
        action_space (gym.spaces.Discrete): hasta MAXIMO_VECINOS acciones (elegir vecino).
        pesoTiempo (float): peso del tiempo de transito en el costo multi-objetivo.
        pesoEmisiones (float): peso de las emisiones en el costo multi-objetivo.
    """

    metadata = {"render_modes": []}

    def __init__(self, grafo=None, nivelSaturacion=1.0, sigmaRuido=0.07,
                 pesoTiempo=PESO_TIEMPO, pesoEmisiones=PESO_EMISIONES,
                 alphaBPR=ALPHA_BPR, factorOnda=FACTOR_ONDA,
                 periodoTrafico=PERIODO_TRAFICO, maximoPasosFactor=5,
                 usarShaping=False, gammaShaping=0.95, pesoShaping=PESO_SHAPING):
        """Inicializa el entorno.

        Args:
            grafo (networkx.Graph): topologia inicial; si es None se debe pasar una en reset().
            nivelSaturacion (float): escala global de densidad (estres de la red).
            sigmaRuido (float): desvio del ruido estocastico de la densidad.
            pesoTiempo (float): peso del tiempo de transito en el costo.
            pesoEmisiones (float): peso de las emisiones en el costo.
            alphaBPR (float): sensibilidad de la funcion BPR a la congestion.
            factorOnda (float): intensidad del foco movil en multiplos de la capacidad.
            periodoTrafico (int): periodo en pasos del patron temporal de congestion.
            maximoPasosFactor (int): el episodio se trunca a maximoPasosFactor * numNodos pasos.
            usarShaping (bool): si True, agrega reward shaping potencial hacia el destino
                (solo se usa en entrenamiento; no afecta las metricas de evaluacion).
            gammaShaping (float): factor de descuento usado en el shaping potencial.
            pesoShaping (float): peso del termino de shaping.
        """
        super().__init__()
        self.grafo = grafo
        self.nivelSaturacion = nivelSaturacion
        self.sigmaRuido = sigmaRuido
        self.pesoTiempo = pesoTiempo
        self.pesoEmisiones = pesoEmisiones
        self.alphaBPR = alphaBPR
        self.factorOnda = factorOnda
        self.periodoTrafico = periodoTrafico
        self.maximoPasosFactor = maximoPasosFactor
        self.usarShaping = usarShaping
        self.gammaShaping = gammaShaping
        self.pesoShaping = pesoShaping
        self.action_space = spaces.Discrete(MAXIMO_VECINOS)
        self.observation_space = spaces.Graph(
            node_space=spaces.Box(low=-np.inf, high=np.inf, shape=(DIMENSION_FEATURES_NODO,)),
            edge_space=spaces.Box(low=-np.inf, high=np.inf, shape=(DIMENSION_FEATURES_ARISTA,)),
        )
        self.nodoActual = None
        self.nodoDestino = None
        self.tiempo = 0
        self.pasos = 0

    def _centroCongestion(self, tiempo):
        """Devuelve la posicion (fila, columna) del foco de congestion en un instante dado.

        El foco recorre la diagonal de la grilla con un barrido triangular periodico, de modo
        que su posicion es una funcion deterministica y predecible del tiempo.

        Args:
            tiempo (int): instante para el cual calcular la posicion del foco.

        Returns:
            tuple: coordenadas (fila, columna) del centro de la onda de congestion.
        """
        fraccion = (tiempo % self.periodoTrafico) / self.periodoTrafico
        avance = fraccion * 2.0
        if avance > 1.0:
            avance = 2.0 - avance
        limite = self.tamanoGrilla - 1
        return (avance * limite, avance * limite)

    def _densidadObjetivo(self, idA, idB, tiempo):
        """Calcula la densidad objetivo de una via segun la onda de congestion.

        Args:
            idA (int): nodo origen de la via.
            idB (int): nodo destino de la via.
            tiempo (int): instante para el cual evaluar el objetivo.

        Returns:
            float: densidad objetivo de la via en ese instante.
        """
        centro = self._centroCongestion(tiempo)
        puntoMedio = ((self._posiciones[idA][0] + self._posiciones[idB][0]) / 2.0,
                      (self._posiciones[idA][1] + self._posiciones[idB][1]) / 2.0)
        distancia = math.dist(puntoMedio, centro)
        radio = max(1.0, self.tamanoGrilla * 0.45)
        intensidad = math.exp(-(distancia / radio) ** 2)
        arista = self.grafo[idA][idB]
        objetivo = (arista["base_density"] + intensidad * self.factorOnda * arista["capacity"])
        return objetivo * self.nivelSaturacion

    def _actualizarTrafico(self):
        """Avanza el tiempo y mueve la densidad de cada via hacia su objetivo temporal."""
        self.tiempo += 1
        for (idA, idB) in self.grafo.edges():
            arista = self.grafo[idA][idB]
            objetivo = self._densidadObjetivo(idA, idB, self.tiempo)
            ruido = self._generador.normal(0.0, self.sigmaRuido)
            nuevaDensidad = arista["density"] + 0.5 * (objetivo - arista["density"]) + ruido
            arista["density"] = float(np.clip(nuevaDensidad, 0.0, arista["capacity"] * 2.0))

    def tiempoTransito(self, idA, idB):
        """Calcula el tiempo de transito actual de una via segun la funcion BPR.

        Args:
            idA (int): nodo origen de la via.
            idB (int): nodo destino de la via.

        Returns:
            float: tiempo de transito considerando la congestion vigente.
        """
        arista = self.grafo[idA][idB]
        ratio = arista["density"] / arista["capacity"]
        return arista["t_free"] * (1.0 + self.alphaBPR * (ratio ** 4))

    def velocidad(self, idA, idB):
        """Calcula la velocidad efectiva de una via (longitud / tiempo de transito).

        Args:
            idA (int): nodo origen de la via.
            idB (int): nodo destino de la via.

        Returns:
            float: velocidad efectiva; cae al aumentar la congestion.
        """
        return self.grafo[idA][idB]["length"] / self.tiempoTransito(idA, idB)

    def factorEmision(self, velocidad):
        """Factor de emision por unidad de distancia segun la velocidad (curva en U).

        Args:
            velocidad (float): velocidad efectiva de circulacion.

        Returns:
            float: emision por unidad de distancia; mayor a baja velocidad.
        """
        velocidadSegura = max(velocidad, 0.1)
        return EMISION_K1 / velocidadSegura + EMISION_K2 + EMISION_K3 * velocidad

    def emisiones(self, idA, idB):
        """Estima las emisiones de recorrer una via.

        Args:
            idA (int): nodo origen de la via.
            idB (int): nodo destino de la via.

        Returns:
            float: emisiones = longitud * factor de emision(velocidad efectiva).
        """
        return self.grafo[idA][idB]["length"] * self.factorEmision(self.velocidad(idA, idB))

    def costoMultiObjetivo(self, idA, idB):
        """Combina latencia y proxy energetico en un unico costo escalar.

        Args:
            idA (int): nodo origen de la via.
            idB (int): nodo destino de la via.

        Returns:
            float: costo ponderado tiempo + energia de recorrer la via.
        """
        tiempo = self.tiempoTransito(idA, idB)
        emisiones = self.emisiones(idA, idB)
        return self.pesoTiempo * tiempo + self.pesoEmisiones * emisiones

    def _vecinosOrdenados(self, nodo):
        """Devuelve los vecinos del nodo ordenados y recortados a MAXIMO_VECINOS."""
        return sorted(self.grafo.neighbors(nodo))[:MAXIMO_VECINOS]

    def observar(self):
        """Construye la observacion (grafo PyG) y los metadatos de accion del estado actual.

        Returns:
            tuple: (data, meta) donde data es un torch_geometric.data.Data con features
            de nodo y arista, y meta es un dict con 'nodoActual', 'nodoDestino',
            'vecinos' (lista de 4, -1 = vacio), 'featuresVecinos' (4x3) y 'mascara' (4).
        """
        numNodos = self.grafo.number_of_nodes()
        escalaPos = max(1.0, float(self.tamanoGrilla - 1))
        fase = 2.0 * math.pi * (self.tiempo % self.periodoTrafico) / self.periodoTrafico
        faseSeno = math.sin(fase)
        faseCoseno = math.cos(fase)

        features = np.zeros((numNodos, DIMENSION_FEATURES_NODO), dtype=np.float32)
        for nodo in self.grafo.nodes():
            grado = self.grafo.degree(nodo)
            features[nodo] = [
                1.0 if nodo == self.nodoActual else 0.0,
                1.0 if nodo == self.nodoDestino else 0.0,
                self._posiciones[nodo][0] / escalaPos,
                self._posiciones[nodo][1] / escalaPos,
                grado / float(MAXIMO_VECINOS),
                faseSeno,
                faseCoseno,
            ]

        indicesAristas = []
        featuresAristas = []
        for (idA, idB) in self.grafo.edges():
            for (origen, destino) in ((idA, idB), (idB, idA)):
                indicesAristas.append([origen, destino])
                featuresAristas.append(self._featuresArista(origen, destino))

        data = Data(
            x=torch.tensor(features, dtype=torch.float32),
            edge_index=torch.tensor(indicesAristas, dtype=torch.long).t().contiguous(),
            edge_attr=torch.tensor(np.array(featuresAristas), dtype=torch.float32),
        )

        vecinos = self._vecinosOrdenados(self.nodoActual)
        listaVecinos = [-1] * MAXIMO_VECINOS
        featuresVecinos = np.zeros((MAXIMO_VECINOS, DIMENSION_FEATURES_ARISTA), dtype=np.float32)
        mascara = [0.0] * MAXIMO_VECINOS
        for indice, vecino in enumerate(vecinos):
            listaVecinos[indice] = vecino
            featuresVecinos[indice] = self._featuresArista(self.nodoActual, vecino)
            mascara[indice] = 1.0

        meta = {
            "nodoActual": self.nodoActual,
            "nodoDestino": self.nodoDestino,
            "vecinos": listaVecinos,
            "featuresVecinos": featuresVecinos,
            "mascara": mascara,
        }
        return data, meta

    def _featuresArista(self, idA, idB):
        """Devuelve el vector de 3 features normalizadas de una via."""
        arista = self.grafo[idA][idB]
        return [
            arista["length"] / ESCALA_LONGITUD,
            self.tiempoTransito(idA, idB) / ESCALA_TIEMPO_TRANSITO,
            arista["density"] / arista["capacity"],
            self.velocidad(idA, idB) / VELOCIDAD_LIBRE,
            self.emisiones(idA, idB) / ESCALA_EMISIONES,
        ]

    def reset(self, seed=None, options=None):
        """Reinicia el entorno a un nuevo episodio.

        Args:
            seed (int): semilla del generador del entorno.
            options (dict): admite 'grafo', 'origen' y 'destino' para fijar el escenario.

        Returns:
            tuple: (observacion, info) segun la interfaz Gymnasium.
        """
        super().reset(seed=seed)
        self._generador = np.random.default_rng(seed)

        if options is not None and options.get("grafo") is not None:
            self.grafo = options["grafo"]
        if self.grafo is None:
            raise ValueError("Se requiere un grafo: pasalo en el constructor o en options['grafo'].")

        self.tamanoGrilla = self.grafo.graph.get(
            "size", int(round(math.sqrt(self.grafo.number_of_nodes()))))
        self._posiciones = nx.get_node_attributes(self.grafo, "pos")
        self.tiempo = 0

        # Inicializa la densidad dinamica de cada via segun el patron en t = 0.
        for (idA, idB) in self.grafo.edges():
            objetivoInicial = self._densidadObjetivo(idA, idB, 0)
            limite = self.grafo[idA][idB]["capacity"] * 2.0
            self.grafo[idA][idB]["density"] = float(np.clip(objetivoInicial, 0.0, limite))

        nodos = list(self.grafo.nodes())
        if options is not None and options.get("origen") is not None:
            self.nodoActual = options["origen"]
            self.nodoDestino = options["destino"]
        else:
            self.nodoActual, self.nodoDestino = muestrearParLejano(self.grafo, self._generador)

        # Potencial (distancia en flujo libre al destino) para el reward shaping.
        self._potencialDestino = nx.shortest_path_length(
            self.grafo, target=self.nodoDestino, weight="t_free")

        self.pasos = 0
        self.maximoPasos = self.maximoPasosFactor * self.grafo.number_of_nodes()
        data, meta = self.observar()
        return (data, meta), {}

    def mascaraAcciones(self):
        """Devuelve la lista booleana de acciones validas del estado actual."""
        vecinos = self._vecinosOrdenados(self.nodoActual)
        return [indice < len(vecinos) for indice in range(MAXIMO_VECINOS)]

    def step(self, accion):
        """Avanza un paso aplicando la accion (moverse a un vecino).

        Args:
            accion (int): indice del vecino destino dentro de la lista ordenada de vecinos.

        Returns:
            tuple: (observacion, recompensa, terminado, truncado, info) segun Gymnasium.
            info incluye 'tiempoTransito' y 'ratioCongestion' de la via recorrida.
        """
        vecinos = self._vecinosOrdenados(self.nodoActual)
        self.pasos += 1

        if accion >= len(vecinos):
            # Accion invalida: penaliza y no se mueve (con enmascarado no deberia ocurrir).
            self._actualizarTrafico()
            data, meta = self.observar()
            truncado = self.pasos >= self.maximoPasos
            return (data, meta), -PENALIZACION_ACCION_INVALIDA, False, truncado, {
                "tiempoTransito": 0.0, "ratioCongestion": 0.0}

        nodoAnterior = self.nodoActual
        vecino = vecinos[accion]
        arista = self.grafo[nodoAnterior][vecino]
        tiempo = self.tiempoTransito(nodoAnterior, vecino)
        ratioCongestion = arista["density"] / arista["capacity"]
        costo = self.costoMultiObjetivo(nodoAnterior, vecino)

        self.nodoActual = vecino
        self._actualizarTrafico()

        recompensa = -costo
        if self.usarShaping:
            # Reward shaping potencial (Ng et al., 1999): F = gamma*phi(s') - phi(s),
            # con phi(n) = -distancia al destino. Es invariante a la politica optima.
            potencialAnterior = -self._potencialDestino[nodoAnterior]
            potencialNuevo = -self._potencialDestino[vecino]
            recompensa += self.pesoShaping * (self.gammaShaping * potencialNuevo - potencialAnterior)
        terminado = self.nodoActual == self.nodoDestino
        if terminado:
            recompensa += BONUS_LLEGADA
        truncado = (not terminado) and (self.pasos >= self.maximoPasos)

        data, meta = self.observar()
        info = {"tiempoTransito": tiempo, "ratioCongestion": ratioCongestion}
        return (data, meta), recompensa, terminado, truncado, info


class CodificadorGNN(nn.Module):
    """Codificador inductivo de grafos basado en GATv2 que produce embeddings de nodo."""

    def __init__(self, dimensionEntrada=DIMENSION_FEATURES_NODO,
                 dimensionOculta=64, dimensionArista=DIMENSION_FEATURES_ARISTA, cabezas=4):
        """Inicializa el codificador.

        Args:
            dimensionEntrada (int): dimension de las features de nodo.
            dimensionOculta (int): dimension de los embeddings de salida.
            dimensionArista (int): dimension de las features de arista.
            cabezas (int): numero de cabezas de atencion (se promedian, concat=False).
        """
        super().__init__()
        self.conv1 = GATv2Conv(dimensionEntrada, dimensionOculta, heads=cabezas,
                               concat=False, edge_dim=dimensionArista)
        self.conv2 = GATv2Conv(dimensionOculta, dimensionOculta, heads=cabezas,
                               concat=False, edge_dim=dimensionArista)
        self.dimensionSalida = dimensionOculta

    def forward(self, x, indicesAristas, featuresAristas):
        """Calcula los embeddings de nodo.

        Args:
            x (Tensor): features de nodo [numNodos, dimensionEntrada].
            indicesAristas (Tensor): conectividad [2, numAristas].
            featuresAristas (Tensor): features de arista [numAristas, dimensionArista].

        Returns:
            Tensor: embeddings de nodo [numNodos, dimensionOculta].
        """
        h = F.elu(self.conv1(x, indicesAristas, featuresAristas))
        h = F.elu(self.conv2(h, indicesAristas, featuresAristas))
        return h


Transicion = namedtuple("Transicion", ["data", "meta", "accion", "recompensa",
                                        "dataSiguiente", "metaSiguiente", "terminado"])


class BufferRepeticion:
    """Memoria de repeticion de experiencias (replay buffer) de tamano acotado."""

    def __init__(self, capacidad):
        """Inicializa el buffer.

        Args:
            capacidad (int): numero maximo de transiciones almacenadas.
        """
        self.memoria = deque(maxlen=capacidad)

    def agregar(self, transicion):
        """Agrega una transicion a la memoria."""
        self.memoria.append(transicion)

    def muestrear(self, tamanoLote):
        """Devuelve una muestra aleatoria de transiciones.

        Args:
            tamanoLote (int): numero de transiciones a muestrear.

        Returns:
            list[Transicion]: muestra aleatoria sin reemplazo.
        """
        return random.sample(self.memoria, tamanoLote)

    def __len__(self):
        return len(self.memoria)


class AgenteGraphDQN:
    """Agente DQN cuyo estado se codifica con una GNN sobre el grafo de la red vial."""

    def __init__(self, dimensionOculta=64, gamma=0.98, tasaAprendizaje=1e-3,
                 capacidadBuffer=10000, tamanoLote=64, actualizarObjetivoCada=200):
        """Inicializa el agente, las redes online y objetivo, y el optimizador.

        Args:
            dimensionOculta (int): dimension de los embeddings de la GNN.
            gamma (float): factor de descuento.
            tasaAprendizaje (float): tasa de aprendizaje del optimizador Adam.
            capacidadBuffer (int): capacidad del replay buffer.
            tamanoLote (int): tamano del minibatch de entrenamiento.
            actualizarObjetivoCada (int): cada cuantos pasos se copia la red objetivo.
        """
        self.gamma = gamma
        self.tamanoLote = tamanoLote
        self.actualizarObjetivoCada = actualizarObjetivoCada

        self.gnnOnline = CodificadorGNN(dimensionOculta=dimensionOculta).to(DEVICE)
        self.cabezaOnline = self._construirCabeza(dimensionOculta).to(DEVICE)
        self.gnnObjetivo = CodificadorGNN(dimensionOculta=dimensionOculta).to(DEVICE)
        self.cabezaObjetivo = self._construirCabeza(dimensionOculta).to(DEVICE)
        self._sincronizarObjetivo()

        parametros = list(self.gnnOnline.parameters()) + list(self.cabezaOnline.parameters())
        self.optimizador = torch.optim.Adam(parametros, lr=tasaAprendizaje)
        self.buffer = BufferRepeticion(capacidadBuffer)
        self.pasosEntrenamiento = 0

    @staticmethod
    def _construirCabeza(dimensionOculta):
        """Construye la MLP que estima Q a partir de [h_u, h_v, e_uv, h_destino]."""
        dimensionEntrada = 3 * dimensionOculta + DIMENSION_FEATURES_ARISTA
        return nn.Sequential(
            nn.Linear(dimensionEntrada, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def _sincronizarObjetivo(self):
        """Copia los pesos de las redes online a las redes objetivo."""
        self.gnnObjetivo.load_state_dict(self.gnnOnline.state_dict())
        self.cabezaObjetivo.load_state_dict(self.cabezaOnline.state_dict())

    def _codificarLote(self, listaData, gnn):
        """Codifica una lista de grafos en un unico Batch y devuelve embeddings y offsets.

        Args:
            listaData (list[Data]): grafos a codificar.
            gnn (CodificadorGNN): red codificadora a usar (online u objetivo).

        Returns:
            tuple: (embeddings [sumaNodos, dim], offsets [numGrafos]) donde offsets[i]
            es el indice global del primer nodo del grafo i dentro del Batch.
        """
        lote = Batch.from_data_list(listaData).to(DEVICE)
        embeddings = gnn(lote.x, lote.edge_index, lote.edge_attr)
        offsets = lote.ptr[:-1]
        return embeddings, offsets

    def _valoresQ(self, embeddings, offsets, metas, cabeza):
        """Calcula Q para las hasta 4 acciones de cada muestra de forma vectorizada.

        Args:
            embeddings (Tensor): embeddings de nodo de todo el lote [sumaNodos, dim].
            offsets (Tensor): offset global del primer nodo de cada grafo [numGrafos].
            metas (list[dict]): metadatos de accion por muestra (de env.observar()).
            cabeza (nn.Module): MLP que estima Q.

        Returns:
            Tensor: valores Q [numGrafos, MAXIMO_VECINOS], con -inf en acciones invalidas.
        """
        numGrafos = len(metas)
        dimension = embeddings.size(1)

        nodoActual = torch.tensor([m["nodoActual"] for m in metas], device=DEVICE, dtype=torch.long)
        nodoDestino = torch.tensor([m["nodoDestino"] for m in metas], device=DEVICE, dtype=torch.long)
        vecinos = torch.tensor([m["vecinos"] for m in metas], device=DEVICE, dtype=torch.long)
        featuresVecinos = torch.tensor(
            np.array([m["featuresVecinos"] for m in metas]), device=DEVICE, dtype=torch.float32)
        mascara = torch.tensor([m["mascara"] for m in metas], device=DEVICE, dtype=torch.bool)

        nodoActualGlobal = offsets + nodoActual
        nodoDestinoGlobal = offsets + nodoDestino
        vecinosClamp = vecinos.clamp(min=0)
        vecinosGlobal = offsets.unsqueeze(1) + vecinosClamp

        hActual = embeddings[nodoActualGlobal]
        hDestino = embeddings[nodoDestinoGlobal]
        hVecinos = embeddings[vecinosGlobal.reshape(-1)].reshape(numGrafos, MAXIMO_VECINOS, dimension)

        hActualExp = hActual.unsqueeze(1).expand(numGrafos, MAXIMO_VECINOS, dimension)
        hDestinoExp = hDestino.unsqueeze(1).expand(numGrafos, MAXIMO_VECINOS, dimension)
        entrada = torch.cat([hActualExp, hVecinos, featuresVecinos, hDestinoExp], dim=-1)

        q = cabeza(entrada).squeeze(-1)
        q = q.masked_fill(~mascara, float("-inf"))
        return q

    def seleccionarAccion(self, observacion, epsilon):
        """Elige una accion epsilon-greedy entre las acciones validas del estado.

        Args:
            observacion (tuple): (data, meta) devuelto por el entorno.
            epsilon (float): probabilidad de exploracion.

        Returns:
            int: indice de la accion elegida.
        """
        data, meta = observacion
        accionesValidas = [i for i in range(MAXIMO_VECINOS) if meta["mascara"][i] > 0]
        if random.random() < epsilon:
            return random.choice(accionesValidas)
        with torch.no_grad():
            embeddings, offsets = self._codificarLote([data], self.gnnOnline)
            q = self._valoresQ(embeddings, offsets, [meta], self.cabezaOnline)
        return int(torch.argmax(q[0]).item())

    def optimizar(self):
        """Ejecuta un paso de optimizacion DQN sobre un minibatch del replay buffer.

        Returns:
            float: valor de la perdida, o None si aun no hay suficientes muestras.
        """
        if len(self.buffer) < self.tamanoLote:
            return None

        transiciones = self.buffer.muestrear(self.tamanoLote)
        datas = [t.data for t in transiciones]
        metas = [t.meta for t in transiciones]
        datasSiguiente = [t.dataSiguiente for t in transiciones]
        metasSiguiente = [t.metaSiguiente for t in transiciones]
        acciones = torch.tensor([t.accion for t in transiciones], device=DEVICE, dtype=torch.long)
        recompensas = torch.tensor([t.recompensa for t in transiciones], device=DEVICE, dtype=torch.float32)
        terminados = torch.tensor([t.terminado for t in transiciones], device=DEVICE, dtype=torch.bool)

        embeddings, offsets = self._codificarLote(datas, self.gnnOnline)
        qTodos = self._valoresQ(embeddings, offsets, metas, self.cabezaOnline)
        qTomado = qTodos.gather(1, acciones.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            embeddingsSig, offsetsSig = self._codificarLote(datasSiguiente, self.gnnObjetivo)
            qSiguiente = self._valoresQ(embeddingsSig, offsetsSig, metasSiguiente, self.cabezaObjetivo)
            qSiguienteMax = qSiguiente.max(dim=1).values
            qSiguienteMax = torch.nan_to_num(qSiguienteMax, neginf=0.0)
            qSiguienteMax[terminados] = 0.0
            objetivo = recompensas + self.gamma * qSiguienteMax

        perdida = F.smooth_l1_loss(qTomado, objetivo)
        self.optimizador.zero_grad()
        perdida.backward()
        self.optimizador.step()

        self.pasosEntrenamiento += 1
        if self.pasosEntrenamiento % self.actualizarObjetivoCada == 0:
            self._sincronizarObjetivo()

        return float(perdida.item())


def entrenarAgente(agente, grafos, numeroEpisodios, nivelSaturacion, semillaBase):
    """Entrena el agente Graph-DQN sobre un conjunto de topologias.

    Args:
        agente (AgenteGraphDQN): agente a entrenar (se modifica in situ).
        grafos (list): topologias de entrenamiento disponibles.
        numeroEpisodios (int): cantidad de episodios de entrenamiento.
        nivelSaturacion (float): nivel de saturacion de la red durante el entrenamiento.
        semillaBase (int): semilla base de los episodios para reproducibilidad.

    Returns:
        dict: historiales 'recompensa', 'perdida' y 'tiempoViaje' por episodio.
    """
    historial = {"recompensa": [], "perdida": [], "tiempoViaje": []}
    epsilon = EPSILON_INICIAL

    for episodio in range(numeroEpisodios):
        grafo = grafos[episodio % len(grafos)]
        entorno = TrafficGraphEnv(grafo=grafo, nivelSaturacion=nivelSaturacion, usarShaping=True)
        observacion, _ = entorno.reset(seed=semillaBase + episodio)

        recompensaEpisodio = 0.0
        tiempoViajeEpisodio = 0.0
        perdidasEpisodio = []
        terminado = False
        truncado = False

        while not (terminado or truncado):
            accion = agente.seleccionarAccion(observacion, epsilon)
            observacionSiguiente, recompensa, terminado, truncado, info = entorno.step(accion)

            agente.buffer.agregar(Transicion(
                data=observacion[0], meta=observacion[1], accion=accion,
                recompensa=recompensa, dataSiguiente=observacionSiguiente[0],
                metaSiguiente=observacionSiguiente[1], terminado=terminado))

            perdida = agente.optimizar()
            if perdida is not None:
                perdidasEpisodio.append(perdida)

            observacion = observacionSiguiente
            recompensaEpisodio += recompensa
            tiempoViajeEpisodio += info["tiempoTransito"]

        epsilon = max(EPSILON_FINAL, epsilon * EPSILON_DECAIMIENTO)
        historial["recompensa"].append(recompensaEpisodio)
        historial["perdida"].append(np.mean(perdidasEpisodio) if perdidasEpisodio else 0.0)
        historial["tiempoViaje"].append(tiempoViajeEpisodio if terminado else np.nan)

    return historial


def _indiceAccionHaciaVecino(entorno, nodoDestino):
    """Traduce 'moverse al nodoDestino' al indice de accion del entorno.

    Args:
        entorno (TrafficGraphEnv): entorno en su estado actual.
        nodoDestino (int): nodo vecino al que se quiere mover.

    Returns:
        int: indice de accion, o None si el nodoDestino no es vecino valido.
    """
    vecinos = entorno._vecinosOrdenados(entorno.nodoActual)
    if nodoDestino in vecinos:
        return vecinos.index(nodoDestino)
    return None


def politicaAEstrellaEstatica(entorno, observacion, estado):
    """Politica A* que planifica una sola vez y luego sigue la ruta calculada.

    Args:
        entorno (TrafficGraphEnv): entorno actual.
        observacion (tuple): observacion actual (no usada, interfaz uniforme).
        estado (dict): estado persistente de la politica entre pasos.

    Returns:
        int: indice de accion a ejecutar.
    """
    if "ruta" not in estado:
        posiciones = nx.get_node_attributes(entorno.grafo, "pos")
        destino = entorno.nodoDestino

        def heuristica(nodoA, nodoB):
            return math.dist(posiciones[nodoA], posiciones[destino]) / ESCALA_TIEMPO_TRANSITO

        def peso(nodoA, nodoB, datos):
            return entorno.tiempoTransito(nodoA, nodoB)

        estado["ruta"] = nx.astar_path(entorno.grafo, entorno.nodoActual, destino,
                                       heuristic=heuristica, weight=peso)
        estado["indice"] = 0

    estado["indice"] += 1
    siguienteNodo = estado["ruta"][min(estado["indice"], len(estado["ruta"]) - 1)]
    accion = _indiceAccionHaciaVecino(entorno, siguienteNodo)
    return accion if accion is not None else 0


def politicaDijkstraReactiva(entorno, observacion, estado):
    """Politica Dijkstra que replanifica en cada paso sobre las condiciones vigentes.

    Args:
        entorno (TrafficGraphEnv): entorno actual.
        observacion (tuple): observacion actual (no usada, interfaz uniforme).
        estado (dict): estado persistente (no usado, interfaz uniforme).

    Returns:
        int: indice de accion a ejecutar.
    """
    def peso(nodoA, nodoB, datos):
        return entorno.tiempoTransito(nodoA, nodoB)

    ruta = nx.dijkstra_path(entorno.grafo, entorno.nodoActual, entorno.nodoDestino, weight=peso)
    siguienteNodo = ruta[1] if len(ruta) > 1 else ruta[0]
    accion = _indiceAccionHaciaVecino(entorno, siguienteNodo)
    return accion if accion is not None else 0


def politicaAgenteRL(agente):
    """Devuelve una politica que usa el agente RL entrenado de forma voraz (epsilon=0)."""
    def politica(entorno, observacion, estado):
        return agente.seleccionarAccion(observacion, epsilon=0.0)
    return politica


def ejecutarEpisodio(grafo, politica, nivelSaturacion, semilla, origen=None, destino=None):
    """Ejecuta un episodio completo con una politica dada y mide su desempeno.

    Args:
        grafo (networkx.Graph): topologia del escenario.
        politica (callable): funcion (entorno, observacion, estado) -> accion.
        nivelSaturacion (float): nivel de saturacion de la red.
        semilla (int): semilla del entorno (fija origen/destino y dinamica).
        origen (int): nodo origen opcional para fijar el escenario.
        destino (int): nodo destino opcional para fijar el escenario.

    Returns:
        dict: 'tiempoViaje', 'exito' (bool), 'pasos' y 'congestionMedia' del episodio.
    """
    entorno = TrafficGraphEnv(grafo=grafo, nivelSaturacion=nivelSaturacion)
    opciones = None
    if origen is not None:
        opciones = {"origen": origen, "destino": destino}
    observacion, _ = entorno.reset(seed=semilla, options=opciones)

    estado = {}
    tiempoViaje = 0.0
    congestiones = []
    terminado = False
    truncado = False

    while not (terminado or truncado):
        accion = politica(entorno, observacion, estado)
        observacion, recompensa, terminado, truncado, info = entorno.step(accion)
        tiempoViaje += info["tiempoTransito"]
        congestiones.append(info["ratioCongestion"])

    return {
        "tiempoViaje": tiempoViaje,
        "exito": bool(terminado),
        "pasos": entorno.pasos,
        "congestionMedia": float(np.mean(congestiones)) if congestiones else 0.0,
    }


def evaluarDetallado(agentes, grafos, nivelSaturacion, numeroEscenarios, semillaBase):
    """Evalua todas las politicas sobre los mismos escenarios y devuelve metricas crudas.

    Para el agente RL, el ATT de cada escenario es el promedio sobre los agentes
    entrenados con distintas semillas (solo cuentan las corridas que alcanzan el destino).

    Args:
        agentes (list[AgenteGraphDQN]): agentes RL entrenados (uno por semilla).
        grafos (list): topologias disponibles para muestrear escenarios.
        nivelSaturacion (float): nivel de saturacion de la red.
        numeroEscenarios (int): cantidad de escenarios (grafo+origen+destino) a evaluar.
        semillaBase (int): semilla base para generar escenarios reproducibles.

    Returns:
        dict: por politica, listas de ATT y congestion por escenario y tasa de exito;
        ademas 'paresATT' con los ATT pareados RL vs Dijkstra para el test estadistico.
    """
    generador = np.random.default_rng(semillaBase)
    nombres = ["A* estatico", "Dijkstra reactivo", "Agente RL (GNN)"]
    datos = {nombre: {"att": [], "congestion": [], "exito": []} for nombre in nombres}
    paresATT = {"rl": [], "dijkstra": []}

    for indice in range(numeroEscenarios):
        grafo = grafos[int(generador.integers(0, len(grafos)))]
        nodos = list(grafo.nodes())
        origen, destino = muestrearParLejano(grafo, generador)
        semilla = semillaBase + indice

        medicionA = ejecutarEpisodio(grafo, politicaAEstrellaEstatica, nivelSaturacion,
                                     semilla, origen, destino)
        medicionD = ejecutarEpisodio(grafo, politicaDijkstraReactiva, nivelSaturacion,
                                     semilla, origen, destino)

        attRL = []
        congRL = []
        exitosRL = []
        for agente in agentes:
            medicion = ejecutarEpisodio(grafo, politicaAgenteRL(agente), nivelSaturacion,
                                        semilla, origen, destino)
            exitosRL.append(1.0 if medicion["exito"] else 0.0)
            if medicion["exito"]:
                attRL.append(medicion["tiempoViaje"])
                congRL.append(medicion["congestionMedia"])

        for nombre, medicion in (("A* estatico", medicionA), ("Dijkstra reactivo", medicionD)):
            datos[nombre]["exito"].append(1.0 if medicion["exito"] else 0.0)
            if medicion["exito"]:
                datos[nombre]["att"].append(medicion["tiempoViaje"])
                datos[nombre]["congestion"].append(medicion["congestionMedia"])

        datos["Agente RL (GNN)"]["exito"].append(float(np.mean(exitosRL)))
        if attRL:
            datos["Agente RL (GNN)"]["att"].append(float(np.mean(attRL)))
            datos["Agente RL (GNN)"]["congestion"].append(float(np.mean(congRL)))

        # Par para el test estadistico: solo si ambos alcanzaron el destino.
        if medicionD["exito"] and attRL:
            paresATT["dijkstra"].append(medicionD["tiempoViaje"])
            paresATT["rl"].append(float(np.mean(attRL)))

    datos["paresATT"] = paresATT
    return datos


def resumirMetricas(datos):
    """Resume las metricas crudas en media, intervalo de confianza del 95 % y tasa de exito.

    Args:
        datos (dict): salida de evaluarDetallado para un nivel de saturacion.

    Returns:
        dict: por politica, dict con 'ATT', 'IC95', 'congestion' y 'tasaExito'.
    """
    resumen = {}
    for nombre in ("A* estatico", "Dijkstra reactivo", "Agente RL (GNN)"):
        att = np.array(datos[nombre]["att"], dtype=float)
        intervalo = 1.96 * att.std() / math.sqrt(len(att)) if len(att) > 1 else float("nan")
        resumen[nombre] = {
            "ATT": float(att.mean()) if len(att) else float("nan"),
            "IC95": float(intervalo),
            "congestion": float(np.mean(datos[nombre]["congestion"])) if datos[nombre]["congestion"] else float("nan"),
            "tasaExito": float(np.mean(datos[nombre]["exito"])),
        }
    return resumen


# =====================================================================
# Helpers adicionales para el prototipo web (no estan en el notebook)
# =====================================================================

def cargarAgente(ruta, dispositivo=None):
    """Carga un agente Graph-DQN entrenado desde disco para inferencia.

    Args:
        ruta (str): ruta al archivo .pt con los state_dict del modelo.
        dispositivo (torch.device): dispositivo destino; por defecto DEVICE.

    Returns:
        AgenteGraphDQN: agente listo para inferencia (epsilon=0).
    """
    dispositivo = dispositivo or DEVICE
    punto = torch.load(ruta, map_location=dispositivo)
    agente = AgenteGraphDQN(dimensionOculta=punto.get("dimensionOculta", 64))
    agente.gnnOnline.load_state_dict(punto["gnn"])
    agente.cabezaOnline.load_state_dict(punto["cabeza"])
    agente.gnnOnline.eval()
    agente.cabezaOnline.eval()
    return agente


def guardarAgente(agente, ruta, dimensionOculta=64):
    """Guarda los pesos de un agente entrenado para uso posterior en inferencia.

    Args:
        agente (AgenteGraphDQN): agente entrenado.
        ruta (str): ruta destino del archivo .pt.
        dimensionOculta (int): dimension oculta usada al construir el agente.
    """
    torch.save({
        "gnn": agente.gnnOnline.state_dict(),
        "cabeza": agente.cabezaOnline.state_dict(),
        "dimensionOculta": dimensionOculta,
    }, ruta)


def rollearConHistorial(grafo, politica, nivelSaturacion, semilla, origen, destino):
    """Ejecuta un episodio y registra, por paso, el nodo visitado y la congestion.

    Sirve para animar la evolucion de la onda de congestion y el avance del agente.

    Args:
        grafo (networkx.Graph): topologia del escenario.
        politica (callable): politica a ejecutar (entorno, observacion, estado) -> accion.
        nivelSaturacion (float): nivel de saturacion de la red.
        semilla (int): semilla del entorno.
        origen (int): nodo origen.
        destino (int): nodo destino.

    Returns:
        dict: 'recorrido' (lista de nodos), 'congestiones' (lista de dicts arista->ratio
        por paso), 'tiempoViaje' total y 'exito'.
    """
    entorno = TrafficGraphEnv(grafo=grafo, nivelSaturacion=nivelSaturacion)
    observacion, _ = entorno.reset(seed=semilla, options={"origen": origen, "destino": destino})
    estado = {}
    recorrido = [entorno.nodoActual]

    def snapshot():
        return {(a, b): entorno.grafo[a][b]["density"] / entorno.grafo[a][b]["capacity"]
                for a, b in entorno.grafo.edges()}

    congestiones = [snapshot()]
    tiempoViaje = 0.0
    terminado = truncado = False
    while not (terminado or truncado):
        accion = politica(entorno, observacion, estado)
        observacion, _, terminado, truncado, info = entorno.step(accion)
        recorrido.append(entorno.nodoActual)
        congestiones.append(snapshot())
        tiempoViaje += info["tiempoTransito"]
    return {"recorrido": recorrido, "congestiones": congestiones,
            "tiempoViaje": tiempoViaje, "exito": bool(terminado)}
