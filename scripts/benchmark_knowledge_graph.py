"""Offline synthetic renderer benchmark: python scripts/benchmark_knowledge_graph.py.

Run with the project's Python environment. Timings include Qt item creation and
painting, not source loading, and do not predict performance on every GPU/display.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont, QFontDatabase
from investigation_rag.gui.knowledge_graph_view import KnowledgeGraphView


def synthetic_graph(node_count=25000, edge_count=9600):
    claims = [dict(id=i + 1, subject_id=i * 2, object_id=i * 2 + 1,
                   subject=f"Person {i}", object=f"Organization {i}",
                   subject_type="person", object_type="organization",
                   predicate="works_for", attribute="", polarity="affirmed",
                   attribution="", time_text="", quote="Synthetic evidence.",
                   review_status="suggested", path="synthetic.txt")
              for i in range(edge_count)]
    nodes = [dict(id=i, name=f"Isolated {i}", node_type="concept")
             for i in range(edge_count * 2, node_count)]
    return claims, nodes


def benchmark_panel(app, claims, nodes, screenshot_dir=None):
    from dataclasses import replace
    from investigation_rag.config import AppConfig
    from investigation_rag.db.sqlite_db import SQLiteDB
    from investigation_rag.gui.knowledge_graph_panel import KnowledgeGraphPanel

    # Keep all temporary case data inside the workspace, never the real user case.
    scratch = Path(__file__).resolve().parents[1] / ".pytest_cache"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="kg-benchmark-", dir=scratch) as directory:
        assert Path(directory).resolve().is_relative_to(scratch.resolve())
        db = SQLiteDB(Path(directory) / "synthetic.sqlite3")
        db.initialize()
        config = replace(AppConfig.from_env(), app_data_dir=Path(directory))
        panel = KnowledgeGraphPanel(config, db)
        panel.resize(1500, 1000)
        panel.show()
        app.processEvents()
        start = perf_counter()
        panel._claims, panel._orphan_nodes = claims, nodes
        panel.apply_filters()
        indexed = perf_counter()
        panel.views.setCurrentWidget(panel.graph.parentWidget())
        app.processEvents()
        overview = perf_counter()
        panel.focus.search.setText("Person")
        panel.focus.find_matches()
        searched = perf_counter()
        matches = panel.focus.results.rowCount()
        if screenshot_dir:
            screenshot_dir.mkdir(parents=True, exist_ok=True)
            panel.grab().save(str(screenshot_dir / "kg-overview.png"))
        panel.focus.search.clear()
        panel.graph_mode.setCurrentIndex(panel.graph_mode.findData("all"))
        deadline = perf_counter() + 30
        while panel.graph._task is not None and perf_counter() < deadline:
            app.processEvents()
        app.processEvents()
        if panel.graph._task is not None:
            raise RuntimeError("Layout did not finish within 30 seconds")
        if screenshot_dir:
            panel.grab().save(str(screenshot_dir / "kg-full-graph.png"))
        start_filter = perf_counter()
        panel.search.setText("Person 125")
        panel.apply_filters()  # Measure the filter work separately from its debounce.
        app.processEvents()
        filtered = perf_counter()
        result = dict(index_and_table_seconds=round(indexed - start, 4),
                      overview_seconds=round(overview - indexed, 4),
                      node_lookup_seconds=round(searched - overview, 4),
                      popup_results=matches,
                      filter_and_paint_seconds=round(filtered - start_filter, 4),
                      filtered_table_rows=panel.claim_model.rowCount())
        panel.shutdown()
        panel.close()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=25000)
    parser.add_argument("--edges", type=int, default=9600)
    parser.add_argument("--panel", action="store_true", help="Also measure table, overview, and node search")
    parser.add_argument("--screenshots", type=Path, help="Write synthetic panel screenshots to this directory")
    parser.add_argument("--font", type=Path, help="Load a font when the offscreen platform has no system fonts")
    args = parser.parse_args()
    if not 0 <= 2 * args.edges <= args.nodes:
        parser.error("This fixture needs at least two nodes per edge.")
    app = QApplication.instance() or QApplication([])
    if args.font:
        font_id = QFontDatabase.addApplicationFont(str(args.font))
        families = QFontDatabase.applicationFontFamilies(font_id)
        if not families:
            parser.error("Could not load the requested font")
        app.setFont(QFont(families[0], 9))
    view = KnowledgeGraphView()
    view.resize(1000, 700)
    view.show()
    app.processEvents()
    claims, nodes = synthetic_graph(args.nodes, args.edges)
    start = perf_counter()
    drawn = view.draw_claims(claims, extra_nodes=nodes)
    built = perf_counter()
    view.fit_graph()
    app.processEvents()
    painted = perf_counter()
    start_redraw = perf_counter()
    view.draw_claims(claims, extra_nodes=nodes)
    redraw = perf_counter() - start_redraw
    results = dict(nodes=drawn[0], edges=drawn[1],
                          build_seconds=round(built - start, 4),
                          fit_and_paint_seconds=round(painted - built, 4),
                          unchanged_redraw_seconds=round(redraw, 4),
                   scene_items=len(view.scene().items()))
    view.close()
    if args.panel or args.screenshots:
        results["panel"] = benchmark_panel(app, claims, nodes, args.screenshots)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
