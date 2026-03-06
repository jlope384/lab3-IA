import heapq
import pandas as pd

# ==================================================
# a) ESTRUCTURA DE NODO
# ==================================================
class Node:
    def __init__(self, state, parent=None, g=0, h=0):
        self.state = state
        self.parent = parent
        self.g = g
        self.h = h

    def f(self):
        return self.g + self.h

    def __lt__(self, other):
        return self.f() < other.f()


# ==================================================
# b) ESTRUCTURAS DE DATOS
# ==================================================

# ---------- FIFO ----------
class FIFO:
    def __init__(self):
        self.data = []

    def EMPTY(self):
        return len(self.data) == 0

    def TOP(self):
        return self.data[0]

    def POP(self):
        return self.data.pop(0)

    def ADD(self, element):
        self.data.append(element)
        return self.data


# ---------- LIFO ----------
class LIFO:
    def __init__(self):
        self.data = []

    def EMPTY(self):
        return len(self.data) == 0

    def TOP(self):
        return self.data[-1]

    def POP(self):
        return self.data.pop()

    def ADD(self, element):
        self.data.append(element)
        return self.data


# ---------- PRIORITY ----------
class PRIORITY:
    def __init__(self):
        self.data = []

    def EMPTY(self):
        return len(self.data) == 0

    def TOP(self):
        return self.data[0][1]

    def POP(self):
        return heapq.heappop(self.data)[1]

    def ADD(self, element, priority):
        heapq.heappush(self.data, (priority, element))
        return self.data


# ==================================================
# CARGAR DATOS DESDE EXCEL
# ==================================================

cost_df = pd.read_excel("funcion_de_costo.xlsx")
heuristic_df = pd.read_excel("heuristica.xlsx")


def _pick_column(df, candidates, sheet_name):
    for column in candidates:
        if column in df.columns:
            return column
    raise KeyError(
        f"No se encontró ninguna columna válida en {sheet_name}. "
        f"Esperadas: {candidates}. Encontradas: {list(df.columns)}"
    )


origin_col = _pick_column(cost_df, ["Origen", "Origin"], "funcion_de_costo.xlsx")
destination_col = _pick_column(cost_df, ["Destino", "Destination"], "funcion_de_costo.xlsx")
cost_col = _pick_column(cost_df, ["Costo", "Cost"], "funcion_de_costo.xlsx")

heuristic_node_col = _pick_column(heuristic_df, ["Nodo", "Activity"], "heuristica.xlsx")
heuristic_value_col = _pick_column(
    heuristic_df,
    ["Heuristica", "Heuristic", "Recovery time after burning 300cal (minutes)"],
    "heuristica.xlsx"
)

# Crear grafo
graph = {}
for _, row in cost_df.iterrows():
    origin = row[origin_col]
    destination = row[destination_col]
    cost = row[cost_col]

    if origin not in graph:
        graph[origin] = []

    graph[origin].append((destination, cost))

# Crear heurística
heuristic = {}
for _, row in heuristic_df.iterrows():
    heuristic[row[heuristic_node_col]] = row[heuristic_value_col]


# ==================================================
# FUNCIÓN PARA RECONSTRUIR RUTA
# ==================================================
def reconstruct(node):
    path = []
    while node:
        path.append(node.state)
        node = node.parent
    return path[::-1]


def _normalize_name(value):
    return "".join(ch for ch in str(value).lower() if ch.isalnum())


def resolve_node_name(name):
    available_nodes = set(graph.keys())
    available_nodes.update(heuristic.keys())

    if name in available_nodes:
        return name

    normalized_target = _normalize_name(name)
    normalized_nodes = {node: _normalize_name(node) for node in available_nodes}

    for node in available_nodes:
        if normalized_nodes[node] == normalized_target:
            return node

    partial_matches = [
        node for node, normalized in normalized_nodes.items()
        if normalized_target in normalized or normalized in normalized_target
    ]
    if len(partial_matches) == 1:
        return partial_matches[0]

    raise KeyError(
        f"No se encontró el nodo '{name}'. Nodos disponibles: {sorted(available_nodes)}"
    )


# ==================================================
# c) IMPLEMENTACIÓN DE LOS 5 ALGORITMOS
# ==================================================

# ---------- BFS ----------
def BFS(start, goal):
    frontier = FIFO()
    frontier.ADD(Node(start))
    visited = {start}

    while not frontier.EMPTY():
        current = frontier.POP()

        if current.state == goal:
            return reconstruct(current), current.g

        for neighbor, cost in graph.get(current.state, []):
            if neighbor not in visited:
                visited.add(neighbor)
                frontier.ADD(Node(neighbor, current, current.g + cost))

    return None


# ---------- DFS ----------
def DFS(start, goal):
    frontier = LIFO()
    frontier.ADD(Node(start))
    visited = {start}

    while not frontier.EMPTY():
        current = frontier.POP()

        if current.state == goal:
            return reconstruct(current), current.g

        for neighbor, cost in graph.get(current.state, []):
            if neighbor not in visited:
                visited.add(neighbor)
                frontier.ADD(Node(neighbor, current, current.g + cost))

    return None


# ---------- UCS ----------
def UCS(start, goal):
    frontier = PRIORITY()
    frontier.ADD(Node(start), 0)
    visited = {}

    while not frontier.EMPTY():
        current = frontier.POP()

        if current.state == goal:
            return reconstruct(current), current.g

        if current.state in visited and visited[current.state] <= current.g:
            continue

        visited[current.state] = current.g

        for neighbor, cost in graph.get(current.state, []):
            new_node = Node(neighbor, current, current.g + cost)
            frontier.ADD(new_node, new_node.g)

    return None


# ---------- Greedy ----------
def GREEDY(start, goal):
    frontier = PRIORITY()
    frontier.ADD(Node(start, h=heuristic[start]), heuristic[start])
    visited = {start}

    while not frontier.EMPTY():
        current = frontier.POP()

        if current.state == goal:
            return reconstruct(current), current.g

        for neighbor, cost in graph.get(current.state, []):
            if neighbor not in visited:
                visited.add(neighbor)
                new_node = Node(
                    neighbor,
                    current,
                    current.g + cost,
                    heuristic[neighbor]
                )
                frontier.ADD(new_node, new_node.h)

    return None


# ---------- A* ----------
def A_STAR(start, goal):
    frontier = PRIORITY()
    frontier.ADD(Node(start, h=heuristic[start]), heuristic[start])
    visited = {}

    while not frontier.EMPTY():
        current = frontier.POP()

        if current.state == goal:
            return reconstruct(current), current.g

        if current.state in visited and visited[current.state] <= current.g:
            continue

        visited[current.state] = current.g

        for neighbor, cost in graph.get(current.state, []):
            new_node = Node(
                neighbor,
                current,
                current.g + cost,
                heuristic[neighbor]
            )
            frontier.ADD(new_node, new_node.f())

    return None


# ==================================================
# EJECUCIÓN
# ==================================================

start = resolve_node_name("WarmUp")
goal = resolve_node_name("Stretching")

print("BFS:", BFS(start, goal))
print("DFS:", DFS(start, goal))
print("UCS:", UCS(start, goal))
print("Greedy:", GREEDY(start, goal))
print("A*:", A_STAR(start, goal))