import assert from "node:assert/strict";
import { test } from "node:test";
import { renderSize } from "./renderSize.ts";

test("render size keeps the long side and rounds the short side to 16", () => {
  assert.deepEqual(renderSize(16 / 9, 1024), [1024, 576]);
  assert.deepEqual(renderSize(1.5, 1328), [1328, 880]); // 885.3 -> 880
  assert.deepEqual(renderSize(0.75, 1024), [768, 1024]);
  for (const aspect of [0.3, 1, 1.37, 2.4]) {
    const [w, h] = renderSize(aspect, 1328);
    assert.equal(Math.max(w, h), 1328);
    assert.equal(w % 16, 0);
    assert.equal(h % 16, 0);
  }
});
