"""Execute every cell in fresh project kernels and preserve outputs on failure."""
from pathlib import Path
import json
import os
import sys
import tempfile
import time

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    paths = sorted(ROOT.glob("2.*.ipynb"))
    if len(sys.argv) > 1:
        paths = [p for p in paths if any(p.name.startswith(prefix) for prefix in sys.argv[1:])]
    results = []
    with tempfile.TemporaryDirectory(prefix="coursework_jupyter_") as td:
        for key, subdir in [("IPYTHONDIR", "ipython"), ("MPLCONFIGDIR", "matplotlib"), ("JUPYTER_RUNTIME_DIR", "runtime")]:
            path = Path(td) / subdir; path.mkdir(); os.environ[key] = str(path)
        os.environ["PYTHONUNBUFFERED"] = "1"
        for path in paths:
            notebook = nbformat.read(path, as_version=4)
            for cell in notebook.cells:
                if cell.cell_type == "code":
                    cell.outputs = []; cell.execution_count = None
            print(f"START {path.name}", flush=True)
            def progress(cell, cell_index, **kwargs):
                print(f"  executing cell {cell_index+1}/{len(notebook.cells)}", flush=True)
            start = time.perf_counter()
            client = NotebookClient(notebook, timeout=1800, iopub_timeout=180,
                                    kernel_name="kr_tobd", allow_errors=False,
                                    resources={"metadata": {"path": str(ROOT)}},
                                    on_cell_execute=progress)
            try:
                client.execute()
            finally:
                nbformat.write(notebook, path)
            errors = [o for c in notebook.cells for o in c.get("outputs", []) if o.output_type == "error"]
            counts = [c.execution_count for c in notebook.cells if c.cell_type == "code"]
            assert not errors and all(x is not None for x in counts)
            result = {"notebook": path.name, "code_cells": len(counts), "errors": len(errors),
                      "execution_counts": counts, "elapsed_seconds": round(time.perf_counter() - start, 3)}
            results.append(result)
            print("SUCCESS", json.dumps(result, ensure_ascii=False), flush=True)
    output = ROOT / "data/quality/notebook_execution.json"
    existing = json.loads(output.read_text()) if output.exists() else []
    names = {r["notebook"] for r in results}
    output.write_text(json.dumps([r for r in existing if r["notebook"] not in names] + results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
