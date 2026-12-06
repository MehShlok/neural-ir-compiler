"use strict";
function integer(value) {
  if (!Number.isInteger(value) || value < -2147483648 || value > 2147483647) throw Error("Outside the shared integer domain.");
  return value;
}
function blockValue(block, args) {
  const values = [...args];
  for (const [kind, operand, left, right] of block.ops) {
    if (kind === "const") {values.push(integer(operand)); continue;}
    const x = values[left], y = values[right];
    const features = [1, x, y, x*y];
    const coefficients = features.map((_, j) => Math.round(operand.reduce((s,v,k) => s + v*compositionData.decoder[k][j], 0)));
    values.push(integer(coefficients.reduce((s,c,j) => s+c*features[j], 0)));
  }
  return values[block.result];
}
function executePlan(plan,n) {
  const start=blockValue(plan.start,[n]), stop=integer(blockValue(plan.stop,[n])+plan.delta);
  let total=blockValue(plan.init,[n]);
  const lines=["initial value = "+total];
  for(let i=start;i<stop;i++) {
    const next=blockValue(plan.body,[n,i,total]);
    lines.push("i = "+i+"    "+total+" → "+next);
    total=next;
  }
  return {lines,total};
}
const field=id=>document.getElementById(id);
function render() {
  const p=compositionData.programs[Number(field("family").value)];
  const lang=field("lang").value;
  const plan=p.plans[lang];
  field("source").textContent=p.source[lang];
  const lines=["%0 = n, %1 = counter, %2 = carried"];
  plan.body.ops.forEach(([kind,v,a,b],i)=>{
    const description=kind==="const"?"constant "+v:"apply ["+v.map(x=>x.toFixed(2)).join(", ")+"] to %"+a+", %"+b;
    lines.push("%"+(3+i)+" = "+description);
  });
  lines.push("yield %"+plan.body.result);
  field("ir").textContent=lines.join("\n");
  try {
    const n=field("n").valueAsNumber;
    if(!Number.isInteger(n)||n < -5||n > 9) throw Error("Choose an integer from −5 to 9.");
    const {lines,total}=executePlan(plan,n);
    field("trace").textContent=lines.join("\n");field("printed").textContent="Printed output: "+total;
  } catch(error) { field("trace").textContent=error.message;field("printed").textContent=""; }
}
compositionData.programs.forEach((p,i)=>field("family").add(new Option(p.name,i)));
for(const id of ["family","lang","n"]) field(id).addEventListener("input",render);
render();
