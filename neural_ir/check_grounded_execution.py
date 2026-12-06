"""Differential execution of previously unprobed signed affine offsets."""
import json
from pathlib import Path
from .grounded_endpoints import OUT,adapt
from .validation import run_java_source, run_python_source
from .ir import counted_print_loop, NIRInterpreter


def suffix(k):
    return (" + " if k>=0 else " - ")+str(abs(k))

def main():
    origins=json.loads((OUT/"endpoint-grounded-result.json").read_text())["origins"]
    py=[]; ja=["public class AffineCheck { public static void main(String[] args) {"]
    expected=[]; count=0
    vm=NIRInterpreter()
    for start in (-3,2,7):
        for offset in (-4,-2,2,5):
            for bound in (-3,0,4,12):
                ph=f"for ix in range({start}, width{suffix(offset)}):"
                op="<=" if count%2 else "<"
                joff=offset-int(op=="<=")
                jh=f"for (int jj = {start}; jj {op} width{suffix(joff)}; jj++) {{"
                a,b=adapt(ph,origins),adapt(jh,origins)
                assert a==b
                py.extend([f"width={bound}",ph,"    print(ix)","print('|')"])
                ja.extend(["{",f"int width={bound};",jh,"System.out.println(jj);","}",'System.out.println("|");',"}"])
                program=counted_print_loop(a.start,bound+a.stop_offset,"counter")
                expected.extend(vm.execute(program).stdout.splitlines()+["|"])
                count+=1
    ja.append("}}")
    assert run_python_source("\n".join(py)).splitlines()==expected
    assert run_java_source("\n".join(ja),jdk_bin=Path("C:/Program Files/Java/jdk-24/bin")).splitlines()==expected
    print(count,"signed-offset inputs matched Python, Java and NIR.")
if __name__=="__main__":
    main()
