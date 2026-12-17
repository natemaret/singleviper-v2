"""Read-only checks of release checksums and embedded notebook payloads."""
from pathlib import Path
import ast
import base64
import hashlib
import io
import json
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def validate():
    counts = {}
    for kind in ["CODE", "DATA"]:
        p = ROOT / f"SHA256SUMS_{kind}.json"
        if not p.exists():
            p = ROOT / "reports/final_report/reproducibility" / p.name
        if not p.exists():
            print(f"No {kind} checksum manifest found. Extract both release archives first.")
            continue
        mapping = json.loads(p.read_text())
        for name, sha in mapping.items():
            candidate = ROOT / name
            # Before extraction, release-root docs live in the local build folder.
            if not candidate.exists():
                candidate = ROOT / "reports/final_report/reproducibility" / name
            assert candidate.is_file(), str(candidate)
            assert hashlib.sha256(candidate.read_bytes()).hexdigest() == sha, str(candidate)
        counts[kind] = len(mapping)
    payloads = {}
    for name in ["Proposal_expression_activity_combined.ipynb", "RNA_TF_activity_vs_ATAC_motifs.ipynb"]:
        notebook = json.loads((ROOT / "python/notebooks" / name).read_text())
        variables = {}
        for cell in notebook["cells"]:
            source = "".join(cell.get("source", []))
            if cell["cell_type"] != "code" or "DATA_B64=" not in source.replace(" ", ""):
                continue
            for node in ast.parse(source).body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    variables[node.targets[0].id] = ast.literal_eval(node.value)
        assert "MANIFEST" in variables and "CODE_B64" in variables, name
        manifest = variables["MANIFEST"]
        for key, variable in [("data_sha256", "DATA_B64"), ("code_sha256", "CODE_B64"),
                              ("network_cache_sha256", "NETWORKS_B64"),
                              ("network_sha256", "NETWORK_B64")]:
            if key not in manifest:
                continue
            assert hashlib.sha256(base64.b64decode(variables[variable])).hexdigest() == manifest[key], (name, key)
        code = zipfile.ZipFile(io.BytesIO(base64.b64decode(variables["CODE_B64"])))
        for path, sha in manifest["source_hashes"].items():
            assert hashlib.sha256(code.read(path)).hexdigest() == sha, (name, path)
        # This validates payloads without executing code or fitting a model.
        payloads[name] = {"embedded_files": len(code.namelist()), "payload_hashes": "passed"}
    print(json.dumps({"checksums": counts, "notebooks": payloads, "model_refits": 0}, indent=2))


if __name__ == "__main__":
    validate()
