"""
Centralities/core.py
--------------------
A plug-and-play wrapper around NetworkX centralities tailored for N×N adjacency
matrices (your migration graphs).

Key entry points:
  - compute_node_centralities(adjacency) -> np.ndarray [N, 4]
      (degree (raw), eigenvector, closeness, betweenness)  **drop-in**
  - compute_centralities(adjacency, names=[...], **options) -> (features, names_out)

All functions assume nodes are 0..N-1 in row/column order.
"""

from __future__ import annotations
from typing import Iterable, Tuple, Dict, List, Callable, Optional
import numpy as np
import networkx as nx

def build_graph_from_adjacency(
    adj: np.ndarray,
    *,
    use_weights: bool = False,
    directed: bool = False,
    force_undirected: bool = True,
    zero_diag: bool = True,
    binarize_if_no_weights: bool = True,
) -> nx.Graph:
    """
    Convert an adjacency matrix to a NetworkX Graph.
    """
    A = np.asarray(adj, dtype=float)
    if zero_diag:
        np.fill_diagonal(A, 0.0)
    if force_undirected:
        A = 0.5 * (A + A.T)

    if not use_weights and binarize_if_no_weights:
        A = (A > 0).astype(float)

    G = nx.from_numpy_array(A, create_using=nx.Graph() if (force_undirected or not directed) else nx.DiGraph())
    
    if not use_weights:
        # Ensure centrality algos that accept 'weight' see unweighted graph
        for _, _, d in G.edges(data=True):
            d.pop("weight", None)
    return G


# -------------------------- centrality registry -----------------------------

def _as_vector_from_dict(d: Dict[int, float], n: int) -> np.ndarray:
    return np.array([float(d.get(i, 0.0)) for i in range(n)], dtype=np.float64)

def _safe_eigenvector(G: nx.Graph, max_iter: int = 2000, tol: float = 1e-6, weight: Optional[str] = None) -> Dict[int, float]:
    """
    Robust Eigenvector Centrality.
    1. Try standard Power Iteration.
    2. Try NumPy Eigensolver (ARPACK).
    3. Return Zeros if both fail (e.g. disconnected/singular graph).
    """
    try:
        return nx.eigenvector_centrality(G, max_iter=max_iter, tol=tol, weight=weight)
    except Exception:
        try:
            # Fallback to numpy-based method (slower but usually robust)
            return nx.eigenvector_centrality_numpy(G, weight=weight)
        except Exception:
            # Last resort: return zeros to prevent pipeline crash
            # This happens on very sparse/disconnected graphs where ARPACK fails
            return {n: 0.0 for n in G.nodes()}

def _safe_katz(G: nx.Graph, alpha: Optional[float], beta: float = 1.0, weight: Optional[str] = None) -> Dict[int, float]:
    if alpha is None:
        # choose a safe alpha < 1 / lambda_max(A)
        try:
            import numpy.linalg as npl
            A = nx.to_numpy_array(G, weight=weight, dtype=float)
            # guard empty graphs
            if A.size == 0:
                return {n: 0.0 for n in G.nodes()}
            lam_max = max(0.0, float(np.max(np.abs(npl.eigvals(A)))))
            alpha = 0.9 / (lam_max + 1e-12) if lam_max > 0 else 0.1
        except Exception:
            alpha = 0.1
    try:
        return nx.katz_centrality(G, alpha=alpha, beta=beta, weight=weight, max_iter=1000, tol=1e-6)
    except Exception:
        try:
            return nx.katz_centrality_numpy(G, alpha=alpha, beta=beta, weight=weight)
        except Exception:
            return {n: 0.0 for n in G.nodes()}

def _current_flow_supported() -> bool:
    try:
        import scipy  # noqa: F401
        return True
    except Exception:
        return False

def _cf_closeness(G: nx.Graph, weight: Optional[str]) -> Dict[int, float]:
    # Works only on connected graphs; use largest component else 0 for others
    if not nx.is_connected(G):
        result = {n: 0.0 for n in G.nodes()}
        for comp in nx.connected_components(G):
            H = G.subgraph(comp).copy()
            if H.number_of_nodes() < 2:
                continue
            vals = nx.current_flow_closeness_centrality(H, weight=weight)
            result.update(vals)
        return result
    return nx.current_flow_closeness_centrality(G, weight=weight)

def _cf_betweenness(G: nx.Graph, weight: Optional[str]) -> Dict[int, float]:
    if not nx.is_connected(G):
        result = {n: 0.0 for n in G.nodes()}
        for comp in nx.connected_components(G):
            H = G.subgraph(comp).copy()
            if H.number_of_nodes() < 2:
                continue
            vals = nx.current_flow_betweenness_centrality(H, weight=weight, normalized=True)
            result.update(vals)
        return result
    return nx.current_flow_betweenness_centrality(G, weight=weight, normalized=True)

# Registry functions map a (Graph, options) -> dict(node->value)
CentralityFunc = Callable[[nx.Graph, Optional[str]], Dict[int, float]]

CENTRALITY_REGISTRY: Dict[str, Dict[str, object]] = {
    "degree": {
        "fn": lambda G, weight: dict(G.degree(weight=None)),
        "uses_weight": False,
        "desc": "Raw degree counts.",
    },
    "eigenvector": {
        "fn": lambda G, weight: _safe_eigenvector(G, max_iter=2000, tol=1e-6, weight=weight),
        "uses_weight": True,
        "desc": "Eigenvector centrality (double fallback).",
    },
    "closeness": {
        "fn": lambda G, weight: nx.closeness_centrality(G, distance=weight),
        "uses_weight": True,
        "desc": "Closeness centrality.",
    },
    "betweenness": {
        "fn": lambda G, weight: nx.betweenness_centrality(G, weight=weight, normalized=True),
        "uses_weight": True,
        "desc": "Betweenness centrality.",
    },
    "degree_centrality": {
        "fn": lambda G, weight: nx.degree_centrality(G),
        "uses_weight": False,
        "desc": "Normalized degree centrality.",
    },
    "harmonic": {
        "fn": lambda G, weight: nx.harmonic_centrality(G, distance=weight),
        "uses_weight": True,
        "desc": "Harmonic centrality.",
    },
    "pagerank": {
        "fn": lambda G, weight: nx.pagerank(G, alpha=0.85, weight=weight, max_iter=200),
        "uses_weight": True,
        "desc": "PageRank.",
    },
    "katz": {
        "fn": lambda G, weight: _safe_katz(G, alpha=None, beta=1.0, weight=weight),
        "uses_weight": True,
        "desc": "Katz centrality.",
    },
}

if _current_flow_supported():
    CENTRALITY_REGISTRY.update({
        "current_flow_closeness": {
            "fn": lambda G, weight: _cf_closeness(G, weight),
            "uses_weight": True,
            "desc": "Current-flow closeness.",
        },
        "current_flow_betweenness": {
            "fn": lambda G, weight: _cf_betweenness(G, weight),
            "uses_weight": True,
            "desc": "Current-flow betweenness.",
        },
    })

DEFAULT_PRESET: List[str] = ["degree", "eigenvector", "closeness", "betweenness"]

# -------------------------- public API ---------------------------------------

def list_available_centralities() -> List[str]:
    """Return the registered centrality names in stable order."""
    return sorted(CENTRALITY_REGISTRY.keys())

def compute_centralities(
    adj: np.ndarray,
    names: Optional[Iterable[str]] = None,
    *,
    use_weights: bool = False,
    directed: bool = False,
    force_undirected: bool = True,
    zero_diag: bool = True,
    binarize_if_no_weights: bool = True,
) -> Tuple[np.ndarray, List[str]]:
    names = list(DEFAULT_PRESET if names is None else names)
    G = build_graph_from_adjacency(
        adj,
        use_weights=use_weights,
        directed=directed,
        force_undirected=force_undirected,
        zero_diag=zero_diag,
        binarize_if_no_weights=binarize_if_no_weights,
    )
    n = G.number_of_nodes()
    feats: List[np.ndarray] = []
    names_out: List[str] = []

    for name in names:
        if name not in CENTRALITY_REGISTRY:
            raise ValueError(f"Unknown centrality '{name}'.")
        entry = CENTRALITY_REGISTRY[name]
        fn: Callable[[nx.Graph, Optional[str]], Dict[int, float]] = entry["fn"]
        weight_key = "weight" if (use_weights and entry.get("uses_weight", False)) else None
        vals_dict = fn(G, weight_key)
        feats.append(_as_vector_from_dict(vals_dict, n))
        names_out.append(name)

    return np.stack(feats, axis=1), names_out

def compute_node_centralities(
    adj: np.ndarray,
    *,
    use_weights: bool = False,
) -> np.ndarray:
    feats, _ = compute_centralities(
        adj,
        names=DEFAULT_PRESET,
        use_weights=use_weights,
        directed=False,
        force_undirected=True,
        zero_diag=True,
        binarize_if_no_weights=not use_weights,
    )
    return feats

def compute_node_centralities_directed(
    adj: np.ndarray,
    *,
    use_weights: bool = False,
) -> np.ndarray:
    feats, _ = compute_centralities(
        adj,
        names=DEFAULT_PRESET,
        use_weights=use_weights,
        directed=True,
        force_undirected=False,
        zero_diag=True,
        binarize_if_no_weights=not use_weights,
    )
    return feats
