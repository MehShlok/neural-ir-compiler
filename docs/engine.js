"use strict";
const weights = typeof module === "undefined" ? neuralWeights : require("./weights.js");
function dot(a, b) {
  return a.reduce((sum, value, index) => sum + value * b[index], 0);
}
function encode(form, start, shift) {
  const chars = Array.from({length: weights.width}, (_, i) =>
    Array.from(weights.alphabet, char => Number(form[i] === char))).flat();
  let activation = chars;
  for (const [i, layer] of weights.layers.entries()) {
    activation = layer.weight.map((row, j) => {
      const value = dot(row, activation) + layer.bias[j];
      return i === 0 ? Math.tanh(value) : value;
    });
  }
  return activation.map((v, i) => v + dot(weights.directions[i], [start, shift]));
}
function coordinates(z) {
  return [0, 1].map(axis => dot(z, weights.directions.map(row => row[axis])));
}
function execute(z, n) {
  const [start, offset] = coordinates(z).map(Math.round);
  const stop = n + offset;
  if (stop - start > 1000) throw Error("This demo displays up to 1,000 iterations.");
  const output = [];
  for (let counter = start; counter < stop; counter++) output.push(counter);
  return {z, start, offset, stop, output};
}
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
  return execute(encode(form, start, shift), n);
}
if (typeof module !== "undefined") module.exports = {runLoop, encode, coordinates, execute};
