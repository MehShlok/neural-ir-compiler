"use strict";
// Frozen fit from outputs/endpoint-grounded-result.json.
const origins = {range: 0, "<": 0, "<=": -1};
function runLoop(language, source, n) {
  const python = /^for[ \t]+([a-zA-Z_]\w*)[ \t]+in[ \t]+range\(\s*(-?\d+)\s*,\s*n\s*([+-])?\s*(\d*)\s*\)\s*:[ \t]*\r?\n[ \t]+print\(\s*\1\s*\)$/;
  const java = /^for\s*\(\s*int\s+([a-zA-Z_]\w*)\s*=\s*(-?\d+)\s*;\s*\1\s*(<=|<)\s*n\s*([+-])?\s*(\d*)\s*;\s*\1\+\+\s*\)\s*\{\s*System\.out\.println\(\s*\1\s*\);\s*\}$/;
  const match = (language === "Python" ? python : java).exec(source.trim());
  if (!match || match[1] === "n") throw Error("Use the example loop shape with a separate counter and bound n.");
  const [sign, digits] = match.slice(-2);
  if (Boolean(sign) !== Boolean(digits)) throw Error("Use n or n followed by a signed integer offset.");
  const start = Number(match[2]);
  const shift = Number((sign || "") + digits);
  if (![start, n, shift].every(x => Number.isInteger(x) && Math.abs(x) <= 1000000)) throw Error("Use integers between −1,000,000 and 1,000,000.");
  const form = language === "Python" ? "range" : match[3];
  const offset = shift - origins[form];
  const stop = n + offset;
  if (stop - start > 1000) throw Error("This demo displays up to 1,000 iterations.");
  const output = [];
  let counter = start;
  while (counter < stop) {
    output.push(counter);
    counter += 1;
  }
  return {start, offset, stop, output};
}
if (typeof module !== "undefined") module.exports = {runLoop, origins};
