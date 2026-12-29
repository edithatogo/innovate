'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const test = require('node:test');

test('local maintenance requires the public owner and previews by default', () => {
  const caller = fs.readFileSync('.github/workflows/local-agent-maintenance.yml', 'utf8');
  assert.match(caller, /^on:\n  workflow_dispatch:/m);
  assert.doesNotMatch(caller, /^  (schedule|push|pull_request|pull_request_target|workflow_run):/m);
  assert.ok(caller.includes('github.event.repository.private == false &&'));
  assert.ok(caller.includes('github.actor_id == github.repository_owner_id &&'));
  assert.ok(caller.includes('github.triggering_actor == github.repository_owner &&'));
  assert.ok(caller.includes("github.ref == format('refs/heads/{0}', github.event.repository.default_branch)"));
  assert.match(caller, /dry_run:\n(?:        .+\n)*?        default: true\n/);
  assert.match(caller, /allow_write_branch:\n(?:        .+\n)*?        default: false\n/);
  assert.ok(caller.includes('dry_run: ${{ inputs.dry_run != false }}'));
  assert.ok(caller.includes('allow_write_branch: ${{ inputs.allow_write_branch == true }}'));
  assert.doesNotMatch(caller, /^\s*(secrets|allow_write_pr):/m);
  const pin = caller.match(/local-agent-maintenance\.yml@([0-9a-f]{40})$/m);
  assert.ok(pin, 'the shared workflow must have an immutable revision');
  assert.ok(caller.includes("standards_ref: '" + pin[1] + "'"));
  assert.ok(caller.includes('python3 -I -B scripts/check_repository_policy.py && git diff --check'));
});
