"""Mine local allocation -> counted loop -> direct access in Java source."""
import json
import re
from collections import Counter
from .endpoint_followup import documents,OUT
from .index_evidence import NAME,SHIFT,shift

ALLOC=re.compile(rf"\b({NAME})\s*=\s*new\s+[\w.<>]+\s*\[\s*({NAME}){SHIFT}\s*\]")
LOOP=re.compile(rf"^(\s*)for\s*\(\s*int\s+({NAME})\s*=\s*(?:0|1)\s*;\s*\2\s*(<=|<)\s*({NAME}){SHIFT}\s*;\s*(?:\2\s*\+\+|\+\+\s*\2)\s*\)\s*\{{")
def main():
    records={}
    for file,doc in enumerate(documents(1)):
        lines=doc.splitlines()
        for i,line in enumerate(lines):
            m=LOOP.match(line)
            if not m: continue
            indent,var,op,bound,bsg,bnum=m.groups()
            for pos in range(max(0,i-12),i):
                alloc=ALLOC.search(lines[pos])
                if not alloc or alloc[2]!=bound: continue
                array=alloc[1]
                between="\n".join(lines[pos+1:i])
                if re.search(rf"\b(?:{array}|{bound})\s*(?:=(?!=)|\+\+|--|\+=|-=)",between):continue
                access=re.compile(rf"\b{array}\s*\[\s*{var}{SHIFT}\s*\]")
                for row in lines[i+1:i+9]:
                    if not row.strip():continue
                    if len(row)-len(row.lstrip())<=len(indent) or row.lstrip().startswith(("if","for","while","try","switch","//","#","/*","*")):break
                    for hit in access.finditer(row):
                        delta=shift(bsg,bnum)+shift(*hit.groups())-shift(alloc[3],alloc[4])
                        records[lines[pos].strip(),line.strip(),row.strip()]=dict(file=file,line=i+1,allocation=lines[pos].strip(),header=line.strip(),access=row.strip(),op=op,delta=delta)
    rows=list(records.values())
    (OUT/"endpoint-allocation-evidence.json").write_text(json.dumps(rows,indent=2))
    print(Counter((x["op"],x["delta"]) for x in rows))
if __name__=="__main__":
    main()
