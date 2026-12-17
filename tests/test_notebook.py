from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "e0.ipynb"
TIMEOUT_SECONDS = 120


def test_e0_notebook_runs_and_shows_the_paper_head_table() -> None:
    assert NOTEBOOK.is_file(), f"missing {NOTEBOOK}"
    notebook = nbformat.read(NOTEBOOK, as_version=4)

    NotebookClient(notebook, timeout=TIMEOUT_SECONDS,
                   resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()

    outputs = [o for cell in notebook.cells if cell.cell_type == "code" for o in cell.outputs]
    tables = [o["data"]["text/markdown"] for o in outputs
              if "text/markdown" in o.get("data", {})]
    assert any("| Paper head |" in t for t in tables)
    assert any("image/png" in o.get("data", {}) for o in outputs)
