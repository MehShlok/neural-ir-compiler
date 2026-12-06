"use strict";
const data = operatorData;
const get = id => document.getElementById(id);
const dotProduct = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
const dimension = data.groups.Python[0].features.length;
const functions = [(x,y)=>x+y,(x,y)=>x-y,(x,y)=>x*y,(x,y)=>x&y,(x,y)=>x|y,(x,y)=>x<<y,(x,y)=>x>>y,(x,y)=>x%y];
let inverse, readout, stages, learned;
function clearModel() {
  inverse = Array.from({length:dimension}, (_,i)=>Array.from({length:dimension},(_,j)=>i===j?100:0));
  readout = Array.from({length:data.ops.length},()=>Array(dimension).fill(0));
  stages = Object.keys(data.groups);
  if(get("order").value === "Reverse") stages.reverse();
  learned = [];
  display();
}
function teach(row) {
  const key = row.features;
  const operator = row.source.match(/\bx (<<|>>|[+*%&|\-]) y\b/)[1];
  const target = data.ops.indexOf(operator);
  const p = inverse.map(vector=>dotProduct(vector,key));
  const denominator = 1 + dotProduct(key,p);
  const gain = p.map(value=>value/denominator);
  readout.forEach((vector,i)=>{
    const residual = Number(i===target) - dotProduct(vector,key);
    for(let j=0;j<dimension;j++) vector[j] += residual*gain[j];
  });
  for(let i=0;i<dimension;i++) for(let j=0;j<dimension;j++) inverse[i][j] -= gain[i]*p[j];
}
function predict(row) {
  const values = readout.map(vector=>dotProduct(vector,row.features));
  return values.indexOf(Math.max(...values));
}
function inspect() {
  const row = learned.flatMap(lang=>data.groups[lang]).find(row=>row.name===get("helper").value);
  if(!row) return;
  const i = Number(get("probe").value), op = predict(row);
  get("source").textContent=row.source;
  get("prediction").textContent="Learned operator "+data.ops[op]+" · predicted output "+functions[op](...data.inputs[i])+" · native output "+row.outputs[i];
}
function display() {
  const next=stages[learned.length];
  get("teach").disabled=!next;
  get("teach").textContent=next?"Teach "+next:"All languages trained";
  get("progress").textContent=learned.length+" of 4 languages learned";
  const bars=get("bars");
  bars.replaceChildren();
  const previous=get("helper").value;
  get("helper").replaceChildren();
  for(const lang of stages) {
    const active=learned.includes(lang), rows=data.groups[lang];
    const hits=active ? rows.filter(row=>data.inputs.every((args,i)=>functions[predict(row)](...args)===row.outputs[i])).length : 0;
    const card=document.createElement("article"), bar=document.createElement("progress");
    card.textContent=lang+" · "+(active?hits+"/8":"unseen");
    bar.max=8; bar.value=hits; bar.setAttribute("aria-label",card.textContent);
    card.append(bar); bars.append(card);
    if(active) for(const row of rows) get("helper").add(new Option(lang+" · "+row.name,row.name));
  }
  if(previous) get("helper").value=previous;
  get("inspect").hidden=!learned.length;
  inspect();
}
const labels={sequential:"Sequential updates",edit:"Single-pass rank-one edits",replay4:"Replay · 4 bindings",replay16:"Replay · 16 bindings",merge:"Model merging",project8:"Projection · rank 8",project32:"Projection · rank 32",table:"Exact lookup",ridge16:"Recursive ridge · 16 features",ridge32:"Recursive ridge · 32 features",ridge64:"Recursive ridge · 64 features"};
for(const [key,mean] of Object.entries(data.means)){
  const row=get("methods").insertRow(); row.insertCell().textContent=labels[key];row.insertCell().textContent=mean;
}
data.inputs.forEach((xy,i)=>get("probe").add(new Option(xy.join(", "),i)));
get("teach").onclick=()=>{const lang=stages[learned.length];data.groups[lang].forEach(teach);learned.push(lang);display();};
get("reset").onclick=clearModel;
get("order").onchange=clearModel;
get("helper").onchange=inspect;
get("probe").onchange=inspect;
clearModel();
