"""One scene item for large graphs; drawing calls are batched in Qt/C++."""
from collections import defaultdict
import math

from PyQt5.QtCore import QElapsedTimer, QLineF, QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QColor, QFontMetricsF, QPainterPath, QPen, QPolygonF
from PyQt5.QtWidgets import QApplication, QGraphicsItem, QStyleOptionGraphicsItem, QToolTip


NODE_COLORS = {"person": "#64b5f6", "organization": "#81c784", "event": "#ffb74d", "location": "#ba68c8",
               "date": "#4db6ac", "time": "#4db6ac", "time_period": "#4db6ac", "duration": "#4db6ac",
               "quantity": "#fff176", "value": "#fff176"}


def edge_geometry(a, b, offset, label_width=0, label_height=18):
    """The detailed and batched renderers share curved edges and arrow geometry."""
    arrows = QPainterPath()
    if a == b:
        path = QPainterPath(a + QPointF(20, -25))
        path.cubicTo(a + QPointF(110, -110), a + QPointF(-110, -110), a + QPointF(-20, -25))
        tip = a + QPointF(-20, -25)
        arrows.addPolygon(QPolygonF([tip, tip + QPointF(-12, -4), tip + QPointF(-3, -12), tip]))
        return path, arrows, a + QPointF(-label_width / 2, -105)
    delta = b - a
    length = max(math.hypot(delta.x(), delta.y()), 1)
    unit = delta / length
    normal = QPointF(-unit.y(), unit.x())
    start, end = a + unit * 33, b - unit * 33
    mid = (a + b) / 2 + normal * offset
    path = QPainterPath(start)
    path.quadTo(mid, end)
    direction = end - mid
    direction /= max(math.hypot(direction.x(), direction.y()), 1)
    perpendicular = QPointF(-direction.y(), direction.x())
    arrows.addPolygon(QPolygonF([end, end - direction * 12 + perpendicular * 5,
                                end - direction * 12 - perpendicular * 5, end]))
    label_y = mid.y() - 14
    if abs(delta.y()) < length * .35 and label_width > length - 70:
        label_y = min(a.y(), b.y()) - label_height - 42 - abs(offset)
    return path, arrows, QPointF(mid.x() - label_width / 2, label_y)


def edge_label(claim):
    attribute = f" ({claim['attribute']})" if claim.get("attribute") else ""
    qualifier = "" if claim["polarity"] == "affirmed" else f" [{claim['polarity']}]"
    return claim["predicate"] + attribute + qualifier


class GraphBatchItem(QGraphicsItem):
    """No per-node/edge/label QGraphicsItems, including during zoom and pan.

    A spatial hash bounds node hit testing. Edge picking scans bounding rectangles
    before measuring paths, avoiding huge indexes for long inter-component edges.
    """
    def __init__(self, nodes, claims, positions, view):
        super().__init__()
        self.nodes, self.claims, self.locations, self.view = nodes, claims, positions, view
        self.hover_node = None
        self.drag_node = None
        self.drag_position = None
        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption)
        self.metrics = QFontMetricsF(QApplication.font())
        self._hover_timer = QElapsedTimer()
        self._hover_timer.start()
        self.rebuild()

    def rebuild(self):
        self.prepareGeometryChange()
        self.points, self.cells, self.paths = {}, defaultdict(list), {}
        self.edges = []
        self.labels = {}
        for node_id, (name, kind) in self.nodes.items():
            point = self.locations[node_id]
            self.points.setdefault(NODE_COLORS.get(kind, "#90a4ae"), QPolygonF()).append(point)
            self.cells[(math.floor(point.x() / 160), math.floor(point.y() / 160))].append(node_id)
            text = name if len(name) <= 28 else name[:25] + "…"
            self.labels[node_id] = (text, self.metrics.horizontalAdvance(text))
        pairs = {}
        bounds = QRectF()
        for claim in self.claims:
            a, b = claim["subject_id"], claim["object_id"]
            pair = tuple(sorted((a, b)))
            offset = pairs.get(pair, 0) * 35
            pairs[pair] = pairs.get(pair, 0) + 1
            text = edge_label(claim)
            width = self.metrics.horizontalAdvance(text)
            path, arrows, label = edge_geometry(self.locations[a], self.locations[b], offset, width, self.metrics.height())
            style = (claim["review_status"] == "accepted", claim["polarity"] != "affirmed")
            if style not in self.paths:
                self.paths[style] = (QPainterPath(), QPainterPath())
            self.paths[style][0].addPath(path)
            self.paths[style][1].addPath(arrows)
            label_bounds = QRectF(label, QPointF(label.x() + width, label.y() + self.metrics.height()))
            rect = path.controlPointRect().united(arrows.controlPointRect()).united(label_bounds)
            bounds = bounds.united(rect)
            self.edges.append((claim, path, label, text, rect))
        for node_id, point in self.locations.items():
            width = max(66, self.labels[node_id][1])
            bounds = bounds.united(QRectF(point.x() - width / 2, point.y() - 33, width, 95))
        self._bounds = bounds.adjusted(-10, -10, 10, 10)
        self.update()

    def boundingRect(self):
        return self._bounds

    def paint(self, painter, option, widget=None):
        lod = QStyleOptionGraphicsItem.levelOfDetailFromTransform(painter.worldTransform())
        for (accepted, dashed), (path, arrows) in self.paths.items():
            pen = QPen(QColor("#546e7a" if accepted else "#9e9e9e"), 2)
            if dashed:
                pen.setStyle(Qt.DashLine)
            painter.setPen(pen)
            painter.drawPath(path)
            if lod >= .25:
                painter.drawPath(arrows)
        painter.setPen(QPen(QColor("#263238"), 66, Qt.SolidLine, Qt.RoundCap))
        for points in self.points.values():
            painter.drawPoints(points)
        for colour, points in self.points.items():
            painter.setPen(QPen(QColor(colour), 62, Qt.SolidLine, Qt.RoundCap))
            painter.drawPoints(points)
        visible = option.exposedRect
        if lod >= .45:
            painter.setPen(QColor("#37474f"))
            for claim, path, label, text, rect in self.edges:
                if visible.intersects(rect):
                    painter.drawText(label + QPointF(0, self.metrics.ascent()), text)
            for node_id, (text, width) in self.labels.items():
                point = self.locations[node_id]
                if visible.intersects(QRectF(point.x() - width / 2, point.y() - 33, width, 95)):
                    painter.drawText(point + QPointF(-width / 2, 35 + self.metrics.ascent()), text)
        if self.drag_node is not None and self.drag_position is not None:
            painter.setPen(QPen(QColor("#1565c0"), 3))
            painter.drawEllipse(self.drag_position, 34, 34)
        elif self.hover_node is not None:
            painter.setPen(QPen(QColor("#1565c0"), 4))
            point = self.locations[self.hover_node]
            painter.drawEllipse(point, 34, 34)
            if lod < .45:
                text, width = self.labels[self.hover_node]
                painter.drawText(point + QPointF(-width / 2, 35 + self.metrics.ascent()), text)

    def node_at(self, point):
        cell_x, cell_y = math.floor(point.x() / 160), math.floor(point.y() / 160)
        radius = min(70, max(33, 6 / max(self.view.transform().m11(), .001)))
        for x in range(cell_x - 1, cell_x + 2):
            for y in range(cell_y - 1, cell_y + 2):
                for node_id in self.cells.get((x, y), ()):
                    if QLineF(point, self.locations[node_id]).length() <= radius:
                        return node_id
        return None

    def edge_at(self, point):
        tolerance = min(25, max(6, 5 / max(self.view.transform().m11(), .001)))
        target = QRectF(point.x() - tolerance, point.y() - tolerance, tolerance * 2, tolerance * 2)
        for claim, path, label, text, rect in reversed(self.edges):
            if not rect.intersects(target):
                continue
            if self.view.transform().m11() >= .45 and QRectF(label, QPointF(label.x() + self.metrics.horizontalAdvance(text), label.y() + self.metrics.height())).contains(point):
                return claim
            # Qt flattens a Bezier into short segments only for nearby candidates.
            polygon = path.toSubpathPolygons()[0]
            for a, b in zip(polygon, list(polygon)[1:]):
                delta, offset = b - a, point - a
                denominator = delta.x() ** 2 + delta.y() ** 2
                t = max(0, min(1, (offset.x() * delta.x() + offset.y() * delta.y()) / denominator)) if denominator else 0
                if QLineF(point, a + delta * t).length() <= tolerance:
                    return claim
        return None

    def hoverMoveEvent(self, event):
        node_id = self.node_at(event.pos())
        if node_id != self.hover_node:
            self.hover_node = node_id
            self.update()
        if node_id is not None:
            name, kind = self.nodes[node_id]
            QToolTip.showText(event.screenPos(), f"{name}\n{kind} · node {node_id}\nClick to focus; drag to move", self.view)
        elif self._hover_timer.elapsed() >= 80:
            self._hover_timer.restart()
            claim = self.edge_at(event.pos())
            if claim:
                QToolTip.showText(event.screenPos(), f"{claim['subject']} → {claim['predicate']} → {claim['object']}\n"
                    f"{claim['polarity']} · {claim['review_status']}\n{claim['quote']}", self.view)
            else:
                QToolTip.hideText()

    def hoverLeaveEvent(self, event):
        self.hover_node = None
        QToolTip.hideText()
        self.update()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            event.ignore()
            return
        self._press = event.pos()
        self.drag_node = self.node_at(event.pos())
        if self.drag_node is not None:
            self._origin = self.locations[self.drag_node]
            event.accept()
        elif self.edge_at(event.pos()) is not None:
            event.accept()
        else:
            event.ignore()  # Let the view pan on empty background.

    def mouseMoveEvent(self, event):
        if self.drag_node is not None:
            self.drag_position = self._origin + event.pos() - self._press
            self.update()

    def mouseReleaseEvent(self, event):
        node_id = self.drag_node
        if node_id is not None:
            self.drag_node = None
            if (event.pos() - self._press).manhattanLength() < 4:
                view = self.view
                QTimer.singleShot(0, lambda: view.node_selected.emit(node_id))
            else:
                self.locations[node_id] = self._origin + event.pos() - self._press
                self.view.positions[node_id] = QPointF(self.locations[node_id])
                self.view._signature = None
                self.rebuild()
                self.view.setSceneRect(self.boundingRect().adjusted(-80, -80, 80, 80))
            self.drag_position = None
            self.update()
        elif (event.pos() - self._press).manhattanLength() < 4:
            claim = self.edge_at(event.pos())
            if claim:
                self.view.claim_selected.emit(claim["id"])
