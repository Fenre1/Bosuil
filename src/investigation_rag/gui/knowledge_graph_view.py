"""Qt knowledge graph with cached layouts and batched drawing for large scopes."""
from __future__ import annotations

from PyQt5.QtCore import QObject, QPointF, QRunnable, Qt, QThreadPool, QTimer, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QPainter, QPen
from PyQt5.QtWidgets import (QGraphicsEllipseItem, QGraphicsItem, QGraphicsPathItem, QGraphicsScene,
                            QGraphicsSimpleTextItem, QGraphicsView)

from investigation_rag.gui.knowledge_graph_layout import graph_positions
from investigation_rag.gui.knowledge_graph_batch import GraphBatchItem, NODE_COLORS, edge_geometry, edge_label


class _LayoutSignals(QObject):
    finished = pyqtSignal(object, object, str)


class _LayoutTask(QRunnable):
    def __init__(self, key):
        super().__init__()
        self.key = key
        self.signals = _LayoutSignals()

    def run(self):
        nodes, edges, layout, spacing, aspect = self.key
        try:
            positions = graph_positions(nodes, edges, mode=layout, spacing=spacing, aspect=aspect)
            self.signals.finished.emit(self.key, positions, "")
        except Exception as exc:
            self.signals.finished.emit(self.key, {}, str(exc))


class LODLabel(QGraphicsSimpleTextItem):
    """Skip unreadable text when zoomed out; hovered node labels remain visible."""
    always_show = False

    def paint(self, painter, option, widget=None):
        if self.always_show or painter.worldTransform().m11() >= .45:
            super().paint(painter, option, widget)


class KGNodeItem(QGraphicsEllipseItem):
    def __init__(self, node_id: int, name: str, node_type: str, view: "KnowledgeGraphView"):
        super().__init__(-31, -31, 62, 62)
        self.node_id, self.view, self.edges = node_id, view, []
        self.setBrush(QBrush(QColor(NODE_COLORS.get(node_type, "#90a4ae"))))
        self.setPen(QPen(QColor("#263238"), 2))
        self.setFlags(QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemIsSelectable | QGraphicsItem.ItemSendsGeometryChanges)
        self.setToolTip(f"{name}\n{node_type} · node {node_id}\nClick to focus; drag to move")
        label = LODLabel(name if len(name) <= 28 else name[:25] + "…")
        label.setParentItem(self)
        label.setPos(-label.boundingRect().width() / 2, 35)
        self.setZValue(2)
        self.setAcceptHoverEvents(True)

    def hoverEnterEvent(self, event):
        self.childItems()[0].always_show = True
        self.childItems()[0].update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        self.childItems()[0].always_show = False
        self.childItems()[0].update()
        super().hoverLeaveEvent(event)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            if not self.view._laying_out:
                self.view.positions[self.node_id] = QPointF(value)
                self.view._signature = None
            for edge in self.edges:
                edge.update_path()
        return super().itemChange(change, value)

    def mousePressEvent(self, event):
        self._press_position = event.scenePos()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton and (event.scenePos() - self._press_position).manhattanLength() < 4:
            # Defer scene rebuilding until native mouse dispatch has finished.
            view, node_id = self.view, self.node_id
            QTimer.singleShot(0, lambda: view.node_selected.emit(node_id))


class KGEdgeItem(QGraphicsPathItem):
    def __init__(self, source: KGNodeItem, target: KGNodeItem, claim: dict, view: "KnowledgeGraphView", offset: float):
        super().__init__()
        self.source, self.target, self.claim, self.view, self.offset = source, target, claim, view, offset
        self.setFlags(QGraphicsItem.ItemIsSelectable)
        colour = "#546e7a" if claim["review_status"] == "accepted" else "#9e9e9e"
        pen = QPen(QColor(colour), 2)
        if claim["polarity"] != "affirmed":
            pen.setStyle(Qt.DashLine)
        self.setPen(pen)
        self.label = LODLabel(edge_label(claim))
        view.scene().addItem(self.label)
        self.label.setBrush(QBrush(QColor("#37474f")))
        self.label.setZValue(1)
        self.label.setAcceptedMouseButtons(Qt.NoButton)
        self.setToolTip(f"{claim['subject']} → {claim['predicate']} → {claim['object']}\n"
                        f"{claim['polarity']} · {claim['review_status']}\n{claim['quote']}")
        source.edges.append(self)
        target.edges.append(self)
        self.update_path()

    def update_path(self):
        bounds = self.label.boundingRect()
        path, arrows, label = edge_geometry(self.source.pos(), self.target.pos(), self.offset, bounds.width(), bounds.height())
        path.addPath(arrows)
        self.setPath(path)
        self.label.setPos(label)

    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        self.view.claim_selected.emit(self.claim["id"])


class KnowledgeGraphView(QGraphicsView):
    node_selected = pyqtSignal(int)
    claim_selected = pyqtSignal(int)
    drawn = pyqtSignal(int, int)
    layout_failed = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setMinimumSize(300, 220)
        self.setBackgroundBrush(QColor("#fafcfd"))
        self.setAccessibleName("Directed knowledge graph; select a relationship in the table to read evidence")
        self.positions: dict[int, QPointF] = {}
        self._laying_out = False
        self._signature = None
        self._counts = (0, 0)
        self._layout_key = None
        self._locations = {}
        self._request = None
        self._task = None
        self._pool = QThreadPool.globalInstance()

    def reset_graph(self):
        """Invalidate pending layouts when changing investigations or closing."""
        self._request = None
        self._signature = None
        self._layout_key = None
        self._locations = {}
        self.positions.clear()
        self.scene().clear()
        self._counts = (0, 0)

    def cancel_pending(self):
        pending = self._request is not None
        self._request = None
        return pending

    def rearrange(self):
        self.cancel_pending()
        self.positions.clear()
        self._signature = self._layout_key = None
        self._locations = {}

    def _prepare(self, claims, limit, layout, extra_nodes, focus_id):
        candidates = {}
        for claim in claims:
            for role in ("subject", "object"):
                candidates[claim[role + "_id"]] = (claim[role], claim[role + "_type"])
        for node in extra_nodes or []:
            candidates.setdefault(node["id"], (node["name"], node["node_type"]))
        nodes = {}
        if focus_id in candidates:
            nodes[focus_id] = candidates[focus_id]
        for node_id, value in candidates.items():
            if not limit or len(nodes) < limit:
                nodes[node_id] = value
        seen, visible = set(), []
        for claim in claims:
            a, b = claim["subject_id"], claim["object_id"]
            key = (a, b, claim["predicate"], claim.get("attribute", ""), claim["polarity"], claim["attribution"], claim["time_text"])
            if a in nodes and b in nodes and key not in seen:
                seen.add(key)
                visible.append(claim)
        metrics = self.fontMetrics()
        width = max((metrics.horizontalAdvance(name if len(name) <= 28 else name[:25] + "…")
                     for name, kind in nodes.values()), default=170)
        edges = tuple(dict.fromkeys((c["subject_id"], c["object_id"]) for c in visible))
        layout_key = (tuple(nodes), edges, layout, (max(200, width + 45), 170),
                      round(self.viewport().width() / max(1, self.viewport().height()), 1))
        # Include evidence/review changes so tooltips and edge styling stay current.
        signature = (tuple(nodes.items()), tuple(tuple(c.get(k) for k in
                     ("id", "subject_id", "object_id", "predicate", "attribute", "polarity", "attribution", "time_text", "review_status", "quote"))
                     for c in visible), layout_key,
                     tuple((key, value.x(), value.y()) for key, value in self.positions.items()))
        return nodes, visible, layout_key, signature

    def request_claims(self, claims, limit=0, *, layout="connected", extra_nodes=None, focus_id=None):
        """Compute large layouts off the UI thread; only the latest request renders.

        At most one task and one replacement request are retained by this view.
        Synchronous draw_claims remains available for exports/tests/benchmarks.
        """
        request = self._prepare(claims, limit, layout, extra_nodes, focus_id)
        self._request = request
        if request[3] == self._signature:
            self._request = None
            self.drawn.emit(*self._counts)
        elif request[2] == self._layout_key or len(request[0]) <= 1000:
            self._draw_prepared(request)
            self._request = None
            self.drawn.emit(*self._counts)
        elif self._task is None:
            self._start_layout(request[2])

    def _start_layout(self, key):
        task = self._task = _LayoutTask(key)
        task.signals.finished.connect(self._layout_ready)
        self._pool.start(task)

    def _layout_ready(self, key, positions, error):
        self._task = None
        request = self._request
        if request is None:
            return
        if request[3] == self._signature:
            self._request = None
            return
        if request[2] != key:
            if request[2] == self._layout_key:
                self._draw_prepared(request)
                self._request = None
                self.drawn.emit(*self._counts)
            else:
                self._start_layout(request[2])
            return
        if error:
            self._request = None
            self.layout_failed.emit(error)
            return
        self._layout_key, self._locations = key, positions
        self._draw_prepared(request)
        self._request = None
        self.drawn.emit(*self._counts)

    def draw_claims(self, claims: list[dict], limit: int = 0, *, layout: str = "connected",
                    extra_nodes: list[dict] | None = None, focus_id=None) -> tuple[int, int]:
        """Zero means all matching nodes. Only manual positions survive a redraw."""
        self._request = None
        self._draw_prepared(self._prepare(claims, limit, layout, extra_nodes, focus_id))
        return self._counts

    def _draw_prepared(self, request):
        nodes, claims, layout_key, signature = request
        if signature == self._signature:
            return
        if self._layout_key != layout_key:
            ids, edges, layout, spacing, aspect = layout_key
            self._locations = graph_positions(ids, edges, mode=layout, spacing=spacing, aspect=aspect)
            self._layout_key = layout_key
        self._laying_out = True
        self.scene().clear()
        locations = {node_id: QPointF(self.positions.get(node_id, QPointF(*self._locations[node_id]))) for node_id in nodes}
        if len(nodes) > 1000 or len(claims) > 2000:
            self.scene().addItem(GraphBatchItem(nodes, claims, locations, self))
            self.setSceneRect(self.scene().itemsBoundingRect().adjusted(-80, -80, 80, 80))
            self._laying_out = False
            self._signature, self._counts = signature, (len(nodes), len(claims))
            return
        items = {}
        for node_id, (name, node_type) in nodes.items():
            item = KGNodeItem(node_id, name, node_type, self)
            self.scene().addItem(item)
            items[node_id] = item
        for node_id, item in items.items():
            item.setPos(locations[node_id])
        pairs = {}
        # Identical labelled edges were grouped in _prepare; the table stays complete.
        for claim in claims:
            a, b = claim["subject_id"], claim["object_id"]
            pair = tuple(sorted((a, b)))
            offset = pairs.get(pair, 0) * 35
            pairs[pair] = pairs.get(pair, 0) + 1
            edge = KGEdgeItem(items[a], items[b], claim, self, offset)
            self.scene().addItem(edge)
        self.setSceneRect(self.scene().itemsBoundingRect().adjusted(-80, -80, 80, 80))
        self._laying_out = False
        self._signature, self._counts = signature, (len(items), len(claims))

    def fit_graph(self):
        if self._counts[0]:
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        scale = self.transform().m11() * factor
        if 0.0001 < scale < 6:
            self.scale(factor, factor)
        event.accept()
