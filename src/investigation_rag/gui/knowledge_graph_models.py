"""Lightweight models and bounded node lookup for the knowledge graph UI."""
from pathlib import Path

from PyQt5.QtCore import QAbstractTableModel, QModelIndex, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QStandardItem, QStandardItemModel
from PyQt5.QtWidgets import QCompleter, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget


def component_rows(claims, nodes):
    """Connected components in O(V+E) storage, without constructing scene items."""
    parent = {node: node for node in nodes}
    sizes = {node: 1 for node in nodes}

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for claim in claims:
        a, b = root(claim["subject_id"]), root(claim["object_id"])
        if a != b:
            if sizes[a] < sizes[b]:
                a, b = b, a
            parent[b] = a
            sizes[a] += sizes[b]
    groups, counts = {}, {}
    for node in nodes:
        groups.setdefault(root(node), set()).add(node)
    for claim in claims:
        key = root(claim["subject_id"])
        counts[key] = counts.get(key, 0) + 1
    rows, isolated = [], set()
    for key, members in groups.items():
        count = counts.get(key, 0)
        if len(members) == 1 and count == 0:
            isolated.update(members)
        else:
            representative = min(members)
            rows.append((nodes[representative]["name"], members, count))
    rows.sort(key=lambda row: (-len(row[1]), row[0].casefold(), min(row[1])))
    if isolated:
        rows.append(("Isolated nodes", isolated, 0))
    return rows


class ClaimTableModel(QAbstractTableModel):
    headers = ("Subject", "Relationship", "Object / value", "Property", "Polarity",
               "Attributed to", "Time", "Review", "Source")
    fields = ("subject", "predicate", "object", "attribute", "polarity", "attribution", "time_text", "review_status")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.claims = []

    def set_claims(self, claims):
        if len(claims) == len(self.claims) and all(a is b for a, b in zip(claims, self.claims)):
            return
        self.beginResetModel()
        self.claims = claims
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.claims)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal and 0 <= section < len(self.headers):
            return self.headers[section]
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or not 0 <= index.row() < len(self.claims) or not 0 <= index.column() < len(self.headers):
            return None
        claim = self.claims[index.row()]
        if role == Qt.UserRole:
            return claim["id"]
        if role in (Qt.DisplayRole, Qt.ToolTipRole):
            if index.column() < len(self.fields):
                return str(claim.get(self.fields[index.column()], ""))
            suffix = " [imported quote]" if claim.get("imported") and not claim["source_current"] else ""
            return Path(claim["path"]).name + suffix
        return None


class ComponentTableModel(QAbstractTableModel):
    """One row per connected component; isolated nodes share one overview row."""
    headers = ("Connected group · double-click to explore", "Nodes", "Source claims")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.groups = []

    def set_groups(self, groups):
        self.beginResetModel()
        self.groups = groups
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.groups)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal and 0 <= section < len(self.headers):
            return self.headers[section]
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.DisplayRole):
        if index.isValid() and 0 <= index.row() < len(self.groups) and 0 <= index.column() < 3:
            label, nodes, claims = self.groups[index.row()]
            if role in (Qt.DisplayRole, Qt.ToolTipRole):
                return (label, len(nodes), claims)[index.column()]
        return None


class NodeFinder(QWidget):
    """Search all node identities, but put at most 30 matches into the popup."""
    changed = pyqtSignal()
    result_limit = 30

    def __init__(self, parent=None, *, focus=True):
        super().__init__(parent)
        self.focus_mode = focus
        self.nodes = {}
        self._entries = []
        self._selected_id = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a node by name, type, source or #ID…")
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName("Find a knowledge graph node")
        self.clear_button = QPushButton("Clear focus" if focus else "Clear selection")
        self.clear_button.clicked.connect(self.clear)
        row.addWidget(self.search, 1)
        row.addWidget(self.clear_button)
        layout.addLayout(row)
        self.status = QLabel(self._description())
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.results = QStandardItemModel(self)
        self.completer = QCompleter(self.results, self)
        self.completer.setCompletionMode(QCompleter.UnfilteredPopupCompletion)
        self.completer.setMaxVisibleItems(12)
        self.search.setCompleter(self.completer)
        self.completer.activated[QModelIndex].connect(self._activate)
        self.search.returnPressed.connect(self._commit_current)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self.find_matches)
        self.search.textEdited.connect(self._edited)
        self.clear_button.setEnabled(False)

    def currentData(self):
        return self._selected_id

    def _description(self):
        node = self.nodes.get(self._selected_id)
        if node:
            return f"{'Focused' if self.focus_mode else 'Selected'}: {node['name']} · {node['node_type']} · #{node['id']}"
        return "All nodes" if self.focus_mode else "No node selected"

    def set_nodes(self, nodes):
        self.timer.stop()
        self.completer.popup().hide()
        self.results.clear()
        self.nodes = {node["id"]: node for node in nodes}
        entries = []
        for node in self.nodes.values():
            source = node.get("source", "")
            label = f"{node['name']} · {node['node_type']} · {source + ' · ' if source else ''}#{node['id']}"
            entries.append((label.casefold(), label, node["id"], node["name"].casefold()))
        self._entries = sorted(entries)
        self.select_node(self._selected_id if self._selected_id in self.nodes else None)

    def _edited(self, text):
        self.results.clear()
        if not text.strip():
            self.clear()
        else:
            self.timer.start()

    def find_matches(self):
        self.timer.stop()
        query = self.search.text().strip().casefold()
        self.results.clear()
        if not query:
            return
        # Prefix matches first; substring matches include source/type/ID metadata.
        prefix, other, count = [], [], 0
        for searchable, label, node_id, name in self._entries:
            if query in searchable:
                count += 1
                matches = prefix if name.startswith(query) else other
                if len(matches) < self.result_limit:
                    matches.append((label, node_id))
        for label, node_id in (prefix + other)[:self.result_limit]:
            item = QStandardItem(label)
            item.setData(node_id, Qt.UserRole)
            self.results.appendRow(item)
        suffix = f"{count} matches"
        if count > self.result_limit:
            suffix += f"; showing {self.result_limit}, refine your search"
        self.status.setText(self._description() + " · " + suffix)
        if self.search.hasFocus() and self.results.rowCount():
            self.completer.complete()

    def _activate(self, index):
        self.select_node(index.data(Qt.UserRole))

    def _commit_current(self):
        index = self.completer.popup().currentIndex()
        if self.results.rowCount() and index.isValid():
            self._activate(index)
        elif self.results.rowCount() == 1:
            self._activate(self.results.index(0, 0))

    def select_node(self, node_id):
        if node_id is not None and node_id not in self.nodes:
            return
        changed = node_id != self._selected_id
        self._selected_id = node_id
        self.timer.stop()
        self.results.clear()
        self.search.clear()
        self.completer.popup().hide()
        node = self.nodes.get(node_id)
        self.status.setText(self._description())
        self.status.setToolTip(node.get("source", "") if node else "")
        self.clear_button.setEnabled(node is not None)
        if changed:
            self.changed.emit()

    def clear(self):
        self.select_node(None)
