import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { score } from "../demo/score.js";

const bundle = JSON.parse(readFileSync(process.argv[2]));
const fixtures = JSON.parse(readFileSync(process.argv[3]));
assert.ok(fixtures.length >= Object.keys(bundle.presets).length);
for (const expected of fixtures) {
    const result = score(bundle, expected.preset, expected.inputs);
    for (const field of ["raw", "probability"]) {
        assert.ok(Math.abs(result[field] - expected[field]) <= 1e-10,
            `${expected.preset} ${field}: ${result[field]} vs ${expected[field]} for ${JSON.stringify(expected.inputs)}`);
    }
}
console.log(`Matched native LightGBM and isotonic calibration on ${fixtures.length} cases.`);
