"""Regression checks for large-graph interaction and background layout lifecycle."""
import os
from threading import Event
from time import monotonic

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtCore import QPointF, QTimer, Qt
from PyQt5.QtTest import QSignalSpy, QTest
from PyQt5.QtWidgets import QApplication

from investigation_rag.gui.knowledge_graph_batch import GraphBatchItem
from investigation_rag.gui.knowledge_graph_view import KGNodeItem, KnowledgeGraphView
from test_knowledge_graph_layout import claims


@pytest.fixture
def view(graph_app):
    app = graph_app
    view = KnowledgeGraphView()
    view.resize(1000, 700)
    view.show()
    app.processEvents()
    yield view, app
    view.cancel_pending()
    wait_until(lambda: view._task is None)
    view.close()
    view.deleteLater()
    app.processEvents()


def wait_until(condition):
    deadline = monotonic() + 10
    while not condition() and monotonic() < deadline:
        QTest.qWait(10)
    assert condition()


def test_large_batch_keeps_all_edges_and_supports_picking_dragging_and_zoom(view):
    widget, app = view
    data = claims(1100)
    # Parallel properties and a qualified self-loop must remain independently selectable.
    data += [{**data[0], "id": 2001, "attribute": "height"},
             {**data[0], "id": 2002, "object_id": 1, "object": "Node 1", "polarity": "negated"}]
    assert widget.draw_claims(data) == (1101, 1102)
    batch = widget.scene().items()[0]
    assert isinstance(batch, GraphBatchItem) and len(widget.scene().items()) == 1
    widget.resetTransform()
    point = batch.locations[1]
    assert batch.node_at(point) == 1
    for claim_id in (2001, 2002):
        record = next(record for record in batch.edges if record[0]["id"] == claim_id)
        assert batch.edge_at(record[1].pointAtPercent(.5))["id"] == claim_id
    widget.centerOn(point)
    app.processEvents()
    start = widget.mapFromScene(point)
    end = start + widget.mapFromScene(QPointF(100, 100)) - widget.mapFromScene(QPointF())
    QTest.mousePress(widget.viewport(), Qt.LeftButton, pos=start)
    QTest.mouseMove(widget.viewport(), end)
    QTest.mouseRelease(widget.viewport(), Qt.LeftButton, pos=end)
    assert widget.positions[1] == point + QPointF(100, 100)
    # A redraw after dragging/clearing positions must not reuse stale scene coordinates.
    widget.draw_claims(data)
    assert widget.scene().items()[0].locations[1] == point + QPointF(100, 100)
    widget.positions.clear()
    widget.draw_claims(data)
    assert widget.scene().items()[0].locations[1] == point
    widget.fit_graph()
    app.processEvents()


def test_redraw_reuses_scene_and_layout_but_review_and_labels_stay_current(view, monkeypatch):
    import investigation_rag.gui.knowledge_graph_view as module
    widget, app = view
    calls = []
    original = module.graph_positions
    def layout(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "graph_positions", layout)
    data = claims(1100)
    widget.draw_claims(data)
    batch = widget.scene().items()[0]
    widget.draw_claims([dict(claim) for claim in data])
    assert widget.scene().items()[0] is batch and len(calls) == 1
    data[0]["review_status"] = "accepted"
    data[0]["quote"] = "Updated evidence"
    widget.draw_claims(data)
    assert len(calls) == 1
    batch = widget.scene().items()[0]
    assert (True, False) in batch.paths and batch.claims[0]["quote"] == "Updated evidence"


def test_background_layout_keeps_events_running_and_discards_obsolete_results(view, monkeypatch):
    import investigation_rag.gui.knowledge_graph_view as module
    widget, app = view
    started, release = Event(), Event()
    original = module.graph_positions
    def delayed_layout(*args, **kwargs):
        if len(args[0]) > 1000:
            started.set()
            assert release.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "graph_positions", delayed_layout)
    data = claims(1100)
    spy = QSignalSpy(widget.drawn)
    try:
        widget.request_claims(data)
        wait_until(started.is_set)
        assert not spy
        events = []
        QTimer.singleShot(0, lambda: events.append("UI responsive"))
        wait_until(lambda: bool(events))
        # Switch to a different case while the old worker is deliberately blocked.
        widget.reset_graph()
        widget.request_claims([], extra_nodes=[{"id": 9999, "name": "New case", "node_type": "person"}])
        assert list(spy[-1]) == [1, 0]
    finally:
        release.set()
    wait_until(lambda: widget._task is None)
    nodes = [item for item in widget.scene().items() if isinstance(item, KGNodeItem)]
    assert len(nodes) == 1 and nodes[0].node_id == 9999
    assert len(spy) == 1


def test_background_layout_uses_latest_requested_scope_and_reports_errors(view, monkeypatch):
    import investigation_rag.gui.knowledge_graph_view as module
    widget, app = view
    started, release = Event(), Event()
    original = module.graph_positions
    def delayed_layout(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "graph_positions", delayed_layout)
    spy = QSignalSpy(widget.drawn)
    try:
        widget.request_claims(claims(1100))
        wait_until(started.is_set)
        widget.request_claims(claims(1200))
    finally:
        release.set()
    wait_until(lambda: bool(spy))
    assert len(spy) == 1 and list(spy[0]) == [1201, 1200]
    widget.reset_graph()
    def failure(*args, **kwargs):
        raise ValueError("Synthetic layout failure")
    monkeypatch.setattr(module, "graph_positions", failure)
    errors = QSignalSpy(widget.layout_failed)
    widget.request_claims(claims(1100))
    wait_until(lambda: bool(errors))
    assert list(errors[0]) == ["Synthetic layout failure"]
    assert not widget.scene().items()
