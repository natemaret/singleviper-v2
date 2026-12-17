"""Execute the standalone notebook with a Python kernel in a separate directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import os
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
import json


def execute_inprocess(notebook, destination):
    """Run real IPython cells without a TCP kernel, including rich display outputs."""
    from IPython.terminal.interactiveshell import TerminalInteractiveShell
    from IPython.utils.capture import capture_output
    shell = TerminalInteractiveShell.instance()
    shell.display_formatter.active_types = ["text/plain", "text/markdown", "text/html", "image/png", "image/svg+xml", "application/json"]
    shell.enable_matplotlib("inline")
    from matplotlib_inline.backend_inline import InlineBackend
    InlineBackend.instance().figure_formats = {"png"}
    count = 0
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        count += 1
        print(f"Running code cell {count} (notebook cell {index + 1})", flush=True)
        cell.execution_count = count
        cell.outputs = []
        with capture_output(stdout=True, stderr=True, display=True) as captured:
            result = shell.run_cell(cell.source, store_history=False)
        if captured.stdout:
            cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=captured.stdout))
        if captured.stderr:
            cell.outputs.append(nbformat.v4.new_output("stream", name="stderr", text=captured.stderr))
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output("display_data", data=output.data, metadata=output.metadata))
        error = result.error_before_exec or result.error_in_exec
        nbformat.write(notebook, destination)
        if error:
            raise RuntimeError(f"Notebook cell {index + 1} failed: {type(error).__name__}: {error}") from error
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=Path("/private/tmp/singleviper-standalone-notebook"))
    parser.add_argument("--dependency-dir", type=Path)
    parser.add_argument("--notebook", type=Path, help="Notebook to execute; defaults to the original comparison")
    parser.add_argument("--engine", choices=["inprocess", "kernel"], default="inprocess")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    notebook_path = args.notebook.resolve() if args.notebook else here / "SingleViper_vs_SingleR.ipynb"
    args.work_dir.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(notebook_path, as_version=4)
    environment = os.environ.copy()
    if args.dependency_dir:
        environment["PYTHONPATH"] = str(args.dependency_dir.resolve())
    else:
        environment.pop("PYTHONPATH", None)
    environment["MPLCONFIGDIR"] = str(args.work_dir / ".matplotlib")
    environment["IPYTHONDIR"] = str(args.work_dir / ".ipython")
    environment["JUPYTER_PLATFORM_DIRS"] = "1"
    if args.engine == "inprocess":
        # Spawn a clean interpreter, so PYTHONPATH takes effect before library imports.
        import subprocess
        command = [sys.executable, "-c",
                   "import importlib.util,nbformat; "
                   f"s=importlib.util.spec_from_file_location('runner',{str(Path(__file__).resolve())!r}); "
                   "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                   f"p={str(notebook_path)!r}; n=nbformat.read(p,as_version=4); "
                   "m.execute_inprocess(n,p); print('All notebook code cells completed.')"]
        subprocess.run(command, cwd=args.work_dir, env=environment, check=True)
        print(f"Saved executed notebook: {notebook_path}")
        print(f"Execution directory: {args.work_dir}")
        return
    with TemporaryDirectory(prefix="singleviper-kernel-") as directory:
        kernel_dir = Path(directory) / "singleviper-test"
        kernel_dir.mkdir()
        (kernel_dir / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "SingleViper test kernel", "language": "python",
        }))
        manager = KernelManager(kernel_name="singleviper-test",
                                kernel_spec_manager=KernelSpecManager(kernel_dirs=[directory]))
        client = NotebookClient(notebook, timeout=600, km=manager,
                                resources={"metadata": {"path": str(args.work_dir.resolve())}})
        try:
            client.execute(env=environment)
        finally:
            nbformat.write(notebook, notebook_path)
    errors = [output for cell in notebook.cells if cell.cell_type == "code"
              for output in cell.get("outputs", []) if output.output_type == "error"]
    if errors:
        raise RuntimeError(f"Notebook contains {len(errors)} errors")
    print(f"Executed {sum(cell.cell_type == 'code' for cell in notebook.cells)} code cells without errors")
    print(f"Saved executed notebook: {notebook_path}")
    print(f"Result files: {args.work_dir / 'SingleViper_vs_SingleR_results'}")


if __name__ == "__main__":
    main()
