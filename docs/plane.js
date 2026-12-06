"use strict";
let lastBound = 10;
const examples = [];
for (const form of ["range", "<", "<="]) {
  for (let start = -3; start <= 3; start++) {
    for (let shift = -3; shift <= 3; shift++) {
      examples.push({point: coordinates(encode(form, start, shift)), form});
    }
  }
}
function drawPlane(runs, bound) {
  lastBound = bound;
  const canvas = document.getElementById("cloud");
  const ctx = canvas.getContext("2d");
  const step = Number(document.getElementById("move").value);
  document.getElementById("distance").textContent = step + " steps";
  const message = document.getElementById("intervention");
  message.textContent = "";
  const points = {};
  for (const [lang, run] of Object.entries(runs)) points[lang] = coordinates(run.z);
  if (runs.Java) {
    const displaced = runs.Java.z.map((v, i) => v + step * weights.directions[i][1]);
    points.probe = coordinates(displaced);
    try {
      const trace = execute(displaced, bound).output;
      message.textContent = trace.length ? "Intervention output · " + trace.length + " values, from " + trace[0] + " through " + trace.at(-1) : "Intervention output · empty";
    } catch (error) { message.textContent = error.message; }
  }
  const width = canvas.clientWidth || 900;
  const height = 300;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = height * scale;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  const extent = axis => Math.max(5, ...Object.values(points).map(p => Math.ceil(Math.abs(p[axis])) + 1));
  const xmax = extent(0), ymax = extent(1);
  const x = v => width / 2 + v / xmax * (width / 2 - 26);
  const y = v => height / 2 - v / ymax * (height / 2 - 26);
  ctx.strokeStyle = "#41605d"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(16,y(0)); ctx.lineTo(width-16,y(0)); ctx.moveTo(x(0),16); ctx.lineTo(x(0),height-16); ctx.stroke();
  ctx.font = "13px system-ui"; ctx.fillStyle = "#dce8de";
  ctx.fillText("offset",x(0)+7,18); ctx.fillText("start",width-42,y(0)+20);
  function mark(p, kind, radius, color) {
    const a=x(p[0]), b=y(p[1]);
    ctx.beginPath(); ctx.strokeStyle=color; ctx.lineWidth=radius>5?2.4:1;
    if(kind==="Java") {ctx.moveTo(a,b-radius);ctx.lineTo(a+radius,b);ctx.lineTo(a,b+radius);ctx.lineTo(a-radius,b);ctx.closePath();}
    else if(kind==="probe") {ctx.moveTo(a-radius,b);ctx.lineTo(a+radius,b);ctx.moveTo(a,b-radius);ctx.lineTo(a,b+radius);}
    else ctx.arc(a,b,radius,0,2*Math.PI);
    ctx.stroke();
  }
  for(const {point,form} of examples) mark(point,form==="range"?"Python":"Java",form==="range"?4:2,"#6a9387");
  if(points.Python) mark(points.Python,"Python",13,"#92edc6");
  if(points.Java) mark(points.Java,"Java",9,"#ffc384");
  if(points.probe) mark(points.probe,"probe",5,"#fff");
}
