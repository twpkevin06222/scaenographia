// Run with: pnpm test (node --test, native TypeScript; no test framework needed)
import assert from "node:assert/strict";
import { test } from "node:test";
import { formatArea, formatLength } from "./units.ts";

test("lengths show as metres or feet and inches to the nearest half inch", () => {
  assert.equal(formatLength(3.25, "metric"), "3.25 m");
  assert.equal(formatLength(0.9144, "imperial"), "3′ 0″");
  assert.equal(formatLength(3.25, "imperial"), "10′ 8″"); // 127.95 in
  assert.equal(formatLength(0.0127 * 3, "imperial"), "1½″");
  assert.equal(formatLength(0.3048 * 2 - 0.001, "imperial"), "2′ 0″"); // rounds up across the foot
});

test("areas show as m² or ft²", () => {
  assert.equal(formatArea(12.34, "metric"), "12.3 m²");
  assert.equal(formatArea(10, "imperial"), "108 ft²");
});
