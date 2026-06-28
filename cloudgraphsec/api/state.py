"""
api/state.py — shared application state for the API.

Holds the loaded GNN model and an in-memory store of scans (result + the built
graph, so /explain and /report can be served afterwards). The store is bounded
to avoid unbounded memory growth in a long-running server.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Dict, Optional

import networkx as nx


class AppState:
    def __init__(self, max_scans: int = 64):
        self.model = None
        self.model_name = "rule-fallback"
        self.torch_available = False
        self._scans: "OrderedDict[str, Dict]" = OrderedDict()
        self._path_index: Dict[str, str] = {}   # path_id -> scan_id
        self._max = max_scans
        self._lock = threading.Lock()

    # -- model -------------------------------------------------------- #
    def load_model(self) -> None:
        """Load (or train) the GNN model. Degrades to rule-fallback if torch
        or a checkpoint is unavailable."""
        try:
            import torch  # noqa: F401
            from ..gnn.train import ensure_model
            self.model = ensure_model()
            self.model_name = "CloudGraphSec-GAT"
            self.torch_available = True
        except Exception as exc:  # pragma: no cover - environment dependent
            self.model = None
            self.model_name = "rule-fallback"
            self.torch_available = False
            print(f"[CloudGraphSec] GNN unavailable ({exc}); using rule fallback.")

    # -- scan store --------------------------------------------------- #
    def add_scan(self, scan_id: str, result: Dict, graph: nx.MultiDiGraph) -> None:
        with self._lock:
            self._scans[scan_id] = {"result": result, "graph": graph}
            self._scans.move_to_end(scan_id)
            for p in result.get("all_paths", []):
                self._path_index[p["path_id"]] = scan_id
            while len(self._scans) > self._max:
                old_id, old = self._scans.popitem(last=False)
                for p in old["result"].get("all_paths", []):
                    self._path_index.pop(p["path_id"], None)

    def get_scan(self, scan_id: str) -> Optional[Dict]:
        return self._scans.get(scan_id)

    def get_scan_by_path(self, path_id: str) -> Optional[str]:
        return self._path_index.get(path_id)

    def find_path(self, path_id: str) -> Optional[Dict]:
        scan_id = self._path_index.get(path_id)
        if not scan_id:
            return None
        scan = self._scans.get(scan_id)
        if not scan:
            return None
        for p in scan["result"].get("all_paths", []):
            if p["path_id"] == path_id:
                return {"path": p, "graph": scan["graph"], "scan_id": scan_id}
        return None


# Module-level singleton used by the routes.
STATE = AppState()
