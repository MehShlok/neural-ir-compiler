from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .adapters import JavaAdapter, PythonAdapter
from .demo import JAVA_SOURCE, PYTHON_SOURCE
from .ir import NIRInterpreter


@dataclass(frozen=True)
class ParityReport:
    python_source_matches_nir: bool
    java_source_matches_nir: bool
    python_source_stdout: str
    java_source_stdout: str
    python_nir_stdout: str
    java_nir_stdout: str


def _jdk_executable(name: str, jdk_bin: Path | None) -> str:
    executable = name + (".exe" if os.name == "nt" else "")
    if jdk_bin is not None:
        candidate = jdk_bin / executable
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(f"Could not find {candidate}")
    java_home = os.environ.get("JAVA_HOME")
    if java_home:
        candidate = Path(java_home) / "bin" / executable
        if candidate.is_file():
            return str(candidate)
    resolved = shutil.which(executable)
    if resolved is None:
        raise FileNotFoundError(
            f"Could not find {executable}; pass --jdk-bin or set JAVA_HOME"
        )
    return resolved


def run_python_source(source: str, timeout_seconds: float = 10.0) -> str:
    completed = subprocess.run(
        [sys.executable, "-I", "-S", "-c", source],
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=True,
    )
    return completed.stdout


def run_java_source(
    source: str,
    *,
    jdk_bin: Path | None = None,
    scratch_dir: Path = Path("work/java-validation"),
    timeout_seconds: float = 15.0,
) -> str:
    class_match = re.search(r"\bclass\s+([A-Za-z_$][\w$]*)", source)
    if not class_match:
        raise ValueError("Java validation requires a source class")
    class_name = class_match.group(1)
    javac = _jdk_executable("javac", jdk_bin)
    java = _jdk_executable("java", jdk_bin)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nir-java-", dir=scratch_dir) as temp_name:
        work = Path(temp_name)
        source_file = work / f"{class_name}.java"
        source_file.write_text(source, encoding="utf-8")
        subprocess.run(
            [javac, "-d", str(work), str(source_file)],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=True,
            cwd=work,
        )
        completed = subprocess.run(
            [java, "-cp", str(work), class_name],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=True,
            cwd=work,
        )
        return completed.stdout


def compare_pair(
    python_source: str,
    java_source: str,
    *,
    jdk_bin: Path | None = None,
    python_adapter: PythonAdapter | None = None,
    java_adapter: JavaAdapter | None = None,
) -> ParityReport:
    python_adapter = python_adapter or PythonAdapter()
    java_adapter = java_adapter or JavaAdapter()
    interpreter = NIRInterpreter()
    python_nir = python_adapter.adapt(python_source)
    java_nir = java_adapter.adapt(java_source)
    python_source_stdout = run_python_source(python_source)
    java_source_stdout = run_java_source(java_source, jdk_bin=jdk_bin)
    python_nir_stdout = interpreter.execute(python_nir.program).stdout
    java_nir_stdout = interpreter.execute(java_nir.program).stdout
    return ParityReport(
        python_source_matches_nir=python_source_stdout == python_nir_stdout,
        java_source_matches_nir=java_source_stdout == java_nir_stdout,
        python_source_stdout=python_source_stdout,
        java_source_stdout=java_source_stdout,
        python_nir_stdout=python_nir_stdout,
        java_nir_stdout=java_nir_stdout,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare source-runtime output with the shared NIR interpreter."
    )
    parser.add_argument(
        "--jdk-bin",
        type=Path,
        help="Path to the JDK bin directory when java/javac on PATH are unavailable.",
    )
    args = parser.parse_args()
    report = compare_pair(PYTHON_SOURCE, JAVA_SOURCE, jdk_bin=args.jdk_bin)
    print(f"Python source matches NIR: {report.python_source_matches_nir}")
    print(f"Java source matches NIR: {report.java_source_matches_nir}")
    print(
        "Cross-language outputs match: "
        f"{report.python_source_stdout == report.java_source_stdout}"
    )
    if not report.python_source_matches_nir or not report.java_source_matches_nir:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
