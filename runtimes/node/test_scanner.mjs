import assert from "node:assert/strict";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { scanToBlueprint } from "./session-org-brain-scan.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SAMPLE_DIR = path.resolve(__dirname, "..", "..", "examples", "sample_exports");

test("Node.js zero-dependency scanner emits deterministic abstract Org Brain Blueprint", () => {
  const bpA = scanToBlueprint({ includeLocal: false, exports: [SAMPLE_DIR] });
  const bpB = scanToBlueprint({ includeLocal: false, exports: [SAMPLE_DIR] });

  assert.equal(bpA.schema_id, "universal.org_brain_blueprint.v1");
  assert.equal(bpA.privacy_tier, "tier_1_abstract_blueprint");
  assert.equal(bpA.privacy_guarantee.includes_raw_text, false);
  assert.equal(bpA.privacy_guarantee.includes_paths, false);
  assert.equal(bpA.blueprint_sha256, bpB.blueprint_sha256);
  assert.equal(bpA.org_profile_summary.source_files_scanned, 3);
  assert.ok(bpA.org_profile_summary.turn_count >= 6);
  assert.ok(bpA.recommended_bit_packs.length >= 1);
});
