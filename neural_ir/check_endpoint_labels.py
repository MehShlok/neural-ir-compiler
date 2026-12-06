"""Check the endpoint labels against source runtimes after fixing the probe suite."""
from pathlib import Path
from tempfile import TemporaryDirectory

from neural_ir.endpoint_experiment import probes
from neural_ir.validation import run_java_source, run_python_source


def main():
    pairs = list(probes())
    python_lines = []
    java_lines = ["public class Endpoints {public static void main(String[] args) {"]
    expected = []
    for py, ja in pairs:
        for k, header in enumerate(py):
            start = int(header.split("range(")[1].split(",")[0])
            bound = header.split(", ")[1].split(")")[0].split()[0]
            py_var = header.split()[1]
            java_var = ja[k].split("int ")[1].split()[0]
            for value in (start-1, start, start+1, start+4):
                python_lines.extend([f"{bound} = {value}", header, f"    print({py_var})", "print('|')"])
                java_lines.extend(["{", f"int {bound} = {value};", ja[k], f"System.out.println({java_var});", "}", 'System.out.println("|");', "}"])
                expected.extend(map(str, range(start, value+k)))
                expected.append("|")
    java_lines.append("}}")
    with TemporaryDirectory(dir="work") as temp:
        output = run_java_source("\n".join(java_lines), jdk_bin=Path("C:/Program Files/Java/jdk-24/bin"), scratch_dir=Path(temp).resolve())
    assert output.splitlines() == expected == run_python_source("\n".join(python_lines)).splitlines()
    print("Both runtimes matched all 192 labeled inputs.")

if __name__ == "__main__":
    main()
