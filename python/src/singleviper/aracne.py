"""Checked subprocess interface to the same ARACNe3 used by the R Runner."""
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping, Sequence
import json
import os
import re
import shutil
import subprocess
from .io import write_matrix


@dataclass
class ARACNeRunner:
    executable: str | Path
    regulator_files: Mapping[str, str | Path]
    threads: int = 4
    seed: int = 42
    extra_args: Sequence[str] = ()

    def __post_init__(self):
        executable = Path(self.executable).expanduser()
        found = shutil.which(str(self.executable))
        if not executable.is_file() and found:
            executable = Path(found)
        self.executable = executable.resolve()
        if not self.executable.is_file() or not os.access(self.executable, os.X_OK):
            raise FileNotFoundError(f"ARACNe3 executable is missing or not executable: {self.executable}")
        if self.threads < 1 or not self.regulator_files:
            raise ValueError("ARACNe needs positive threads and at least one regulator file")
        self.regulator_files = {str(name): Path(path).expanduser().resolve() for name, path in self.regulator_files.items()}
        for name, path in self.regulator_files.items():
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in {".", ".."}:
                raise ValueError("Regulator group names must be safe directory names")
            if not path.is_file():
                raise FileNotFoundError(path)
        forbidden = {"-e", "-r", "-o", "--runid", "--noConsolidate", "--threads", "--seed"}
        if any(str(arg).split("=")[0] in forbidden for arg in self.extra_args):
            raise ValueError("extra_args cannot override inputs, output, seed, threads, runid, or disable consolidation")

    def run(self, matrices, output_dir):
        """One run per cluster/regulator class; never consume unrelated old outputs."""
        if not matrices:
            raise ValueError("No metacell matrices were supplied")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        networks, manifest = [], []
        for index, (cluster, matrix) in enumerate(matrices.items(), 1):
            expression = output_dir / f"metacell_{index}_for_aracne.tsv"
            if expression.exists():
                raise FileExistsError(f"Use a new ARACNe output directory: {expression}")
            write_matrix(matrix, expression)
            for name, regulators in self.regulator_files.items():
                destination = output_dir / f"{name}_cluster_{index}"
                destination.mkdir(exist_ok=False)
                command = [str(self.executable), "-e", str(expression.resolve()), "-r", str(regulators),
                           "-o", str(destination.resolve()), "--threads", str(self.threads), "--seed", str(self.seed),
                           *map(str, self.extra_args)]
                with (destination / "process.log").open("w") as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=destination.resolve())
                if result.returncode:
                    raise RuntimeError(f"ARACNe3 exited {result.returncode}; see {destination / 'process.log'}")
                files = sorted(destination.glob("consolidated-net*.tsv"))
                if not files:
                    raise RuntimeError(f"ARACNe3 produced no consolidated network; see {destination / 'process.log'}")
                networks.extend(files)
                manifest.append({"cluster": str(cluster), "group": name, "command": command,
                                 "cwd": str(destination.resolve()), "networks": [str(f) for f in files]})
                (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return networks
