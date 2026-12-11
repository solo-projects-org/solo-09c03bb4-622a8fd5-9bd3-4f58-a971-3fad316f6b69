'use strict';

// Draft-forest semantics: out-of-order batches, 0-mask skipping, chain-only
// verification, pruning, clearing, committing a chain into a shard and the
// conflict rules that protect a live forest.

const assert = require('node:assert');
const { Gateway } = require('../lib/gateway');

let passed = 0;
const failures = [];
function test(name, fn) {
  try {
    fn();
    passed += 1;
    console.log('ok   ' + name);
  } catch (e) {
    failures.push({ name, e });
    console.log('FAIL ' + name + '\n     ' + (e && e.stack ? e.stack.split('\n').slice(0, 6).join('\n     ') : e));
  }
}

function near(actual, expected, tol, label) {
  if (!(Math.abs(actual - expected) <= tol)) {
    throw new Error((label || 'value') + ': ' + actual + ' != ' + expected + ' (tol ' + tol + ')');
  }
}

function vecNear(a, b, tol, label) {
  assert.strictEqual(a.length, b.length, (label || '') + ' length');
  for (let i = 0; i < a.length; i++) near(a[i], b[i], tol, (label || 'vec') + '[' + i + ']');
}

function errorCode(fn) {
  try {
    fn();
  } catch (e) {
    return e.code;
  }
  return null;
}

function newGw() {
  return new Gateway({ stateFile: null });
}

// 1-D prefix from the specification: one mask-1 position (key 1000, value 1)
// plus three mask-0 positions parking the poison value 1e9.
function oneDSetup(gw) {
  gw.publishPrefix({
    prefix: 'p',
    keys: [1000, 1e9, 1e9, 1e9],
    vals: [1, 0, 0, 0],
    mask: [1, 0, 0, 0],
  });
  gw.openSession({ session: 's', prefix: 'p' });
}

// ---------------------------------------------------------------------------
// Specification example
// ---------------------------------------------------------------------------

test('spec 1-D example: depth 2, 3 steps, logZ 1002.2395, weighted 4.6154; commit then evaluate matches', () => {
  const gw = newGw();
  oneDSetup(gw);

  // Columnar, out of order: the child 'a' arrives before its parent 'r'.
  const res = gw.addDrafts('s', {
    ids: ['a', 'r', 'b', 'z'],
    parents: ['r', null, 'r', 'r'],
    mask: [1, 1, 1, 0],
    keys: [1002, 1000, 1900, 1e9],
    vals: [6, -2, -9, 1e9],
  });
  assert.deepStrictEqual({ accepted: res.accepted, skipped: res.skipped }, { accepted: 3, skipped: 1 });

  const q = gw.queryDraft('s', 'a');
  assert.strictEqual(q.depth, 2);
  assert.strictEqual(q.steps, 3);
  assert.deepStrictEqual(q.chain, ['r', 'a']);
  near(q.logPartition, 1002.2395, 1e-4, 'logPartition');
  near(q.output[0], 4.6154, 1e-4, 'weighted value');

  // Side branch 'b' never participates in 'a''s chain.
  const qb = gw.queryDraft('s', 'b');
  assert.deepStrictEqual(qb.chain, ['r', 'b']);
  assert.strictEqual(qb.steps, 3);

  // Commit the root->a chain into shard 1; the node subtree ('a') is pruned
  // while its ancestors and the sibling branch stay in the forest.
  const c = gw.commitDraft('s', { node: 'a', shard: 1 });
  assert.strictEqual(c.shard, 1);
  assert.strictEqual(c.length, 2);
  assert.deepStrictEqual(gw.listDrafts('s').nodes.map((n) => n.node).sort(), ['b', 'r']);
  gw.clearDrafts('s');

  // The committed shard reproduces the same attention with the same query
  // (the draft node's implicit all-ones query is [1] in 1-D).
  const r = gw.evaluate('s', { q: [1] });
  near(r.logPartition, q.logPartition, 1e-9, 'commit/query logPartition');
  near(r.output[0], q.output[0], 1e-9, 'commit/query output');
  near(r.logPartition, 1002.2395, 1e-4, 'committed logPartition');
  near(r.output[0], 4.6154, 1e-4, 'committed output');
});

// ---------------------------------------------------------------------------
// Batch splitting / reordering / mask-0 tampering invariance
// ---------------------------------------------------------------------------

function fourDSetup(gw) {
  gw.publishPrefix({ prefix: 'p', keys: [7, 0, 0, 0], vals: [2, 0, 0, 0], mask: [1] });
  gw.openSession({ session: 's', prefix: 'p' });
  gw.addQuery('s', { query: 'q', q: [1, 0, 0, 0] });
}

function nodeVectors(seed) {
  // Deterministic, moderate-size 4-D vectors.
  const k = [], v = [];
  let x = seed >>> 0;
  const rand = () => { x ^= x << 13; x >>>= 0; x ^= x >> 17; x ^= x << 5; x >>>= 0; return x / 0x100000000; };
  for (let i = 0; i < 4; i++) { k.push(Math.round((rand() * 2 - 1) * 200) / 10); v.push(Math.round((rand() * 2 - 1) * 100) / 10); }
  return { k, v };
}

test('split batches, out-of-order edges and 0-mask rows give identical verification', () => {
  const dim = 4;
  const ids = ['n0', 'n1', 'n2', 'n3', 'n4'];
  const parents = [null, 'n0', 'n1', 'n2', 'n3'];
  const vecs = ids.map((_, i) => nodeVectors(0x9e3779b9 + i));
  const items = ids.map((id, i) => ({ node: id, parent: parents[i], keys: vecs[i].k, vals: vecs[i].v }));

  function build(rows, qid) {
    const gw = newGw();
    fourDSetup(gw);
    gw.addDrafts('s', { items: rows });
    return gw.queryDraft('s', 'n4', { query: qid });
  }

  const oneShot = build(items, 'q');

  // Same rows split across three batches.  A batch may only reference parents
  // already resident (or present in the same batch); inside a batch rows may
  // still arrive out of order (n2 listed before its parent n1).
  let gw = newGw();
  fourDSetup(gw);
  gw.addDrafts('s', { items: [items[0]] });                 // n0 root
  gw.addDrafts('s', { items: [items[2], items[1]] });       // n2 first, parent n1 after -> in-batch reorder
  gw.addDrafts('s', { items: [items[4], items[3]] });       // n4 first, parent n3 after -> in-batch reorder
  let split = gw.queryDraft('s', 'n4', { query: 'q' });
  near(split.logPartition, oneShot.logPartition, 1e-9, 'split logZ');
  vecNear(split.output, oneShot.output, 1e-9, 'split output');
  assert.strictEqual(split.depth, 5);

  // Every row interleaved with 0-mask rows carrying finite dirty values and
  // even duplicate ids: they must be skipped before validation.
  gw = newGw();
  fourDSetup(gw);
  const noisy = [];
  for (const it of items) {
    noisy.push({ node: 'n0', parent: 'n4', keys: [1e9, NaN, Infinity, -1e9], vals: [1e9, 1e9, 1e9, 1e9], mask: 0 });
    noisy.push(Object.assign({}, it));
  }
  gw.addDrafts('s', { items: noisy });
  assert.strictEqual(gw.listDrafts('s').size, 5);
  const noisyRes = gw.queryDraft('s', 'n4', { query: 'q' });
  near(noisyRes.logPartition, oneShot.logPartition, 1e-9, 'noisy logZ');
  vecNear(noisyRes.output, oneShot.output, 1e-9, 'noisy output');

  // Reordering rows inside one batch changes nothing.
  const shuffled = items.slice().reverse();
  const rev = build(shuffled, 'q');
  near(rev.logPartition, oneShot.logPartition, 1e-9, 'reorder logZ');
  vecNear(rev.output, oneShot.output, 1e-9, 'reorder output');
});

// ---------------------------------------------------------------------------
// Rejection rules: state must stay untouched
// ---------------------------------------------------------------------------

test('duplicate valid ids, unknown / mask-0 parents, cycles and all-zero batches are rejected atomically', () => {
  let gw = newGw();
  fourDSetup(gw);
  gw.addDrafts('s', { items: [{ node: 'r', keys: [1, 0, 0, 0], vals: [1, 0, 0, 0] }] });
  const before = gw.listDrafts('s');

  // Duplicate of a stored id.
  assert.strictEqual(errorCode(() => gw.addDrafts('s', { items: [{ node: 'r', keys: [2, 0, 0, 0], vals: [1, 0, 0, 0] }] })), 'duplicate_node');
  // Duplicate inside one batch.
  assert.strictEqual(errorCode(() => gw.addDrafts('s', { items: [
    { node: 'x', parent: 'r', keys: [1, 0, 0, 0], vals: [1, 0, 0, 0] },
    { node: 'x', parent: 'r', keys: [2, 0, 0, 0], vals: [1, 0, 0, 0] },
  ] })), 'duplicate_node');
  // Unknown parent.
  assert.strictEqual(errorCode(() => gw.addDrafts('s', { items: [{ node: 'x', parent: 'ghost', keys: [1, 0, 0, 0], vals: [1, 0, 0, 0] }] })), 'unknown_parent');
  // Parent parked behind mask 0 does not exist.
  assert.strictEqual(errorCode(() => gw.addDrafts('s', { items: [
    { node: 'p0', mask: 0, keys: [1e9, NaN, 1, 1], vals: [1, 1, 1, 1] },
    { node: 'x', parent: 'p0', keys: [1, 0, 0, 0], vals: [1, 0, 0, 0] },
  ] })), 'unknown_parent');
  // Self-parent cycle.
  assert.strictEqual(errorCode(() => gw.addDrafts('s', { items: [{ node: 'c', parent: 'c', keys: [1, 0, 0, 0], vals: [1, 0, 0, 0] }] })), 'cycle_detected');
  // Multi-node cycle through a stored node.
  assert.strictEqual(errorCode(() => gw.addDrafts('s', { items: [
    { node: 'a', parent: 'b', keys: [1, 0, 0, 0], vals: [1, 0, 0, 0] },
    { node: 'b', parent: 'a', keys: [1, 0, 0, 0], vals: [1, 0, 0, 0] },
  ] })), 'cycle_detected');
  // All-zero batch (including one with a dirty finite value).
  assert.strictEqual(errorCode(() => gw.addDrafts('s', { items: [{ node: 'z', mask: 0, keys: [1e9, 1e9, 1e9, 1e9], vals: [1e9, 1e9, 1e9, 1e9] }] })), 'all_zero_batch');
  assert.strictEqual(errorCode(() => gw.addDrafts('s', { ids: ['z'], mask: [0], parents: [null], keys: [[1e9]], vals: [[1e9]] })), 'all_zero_batch');

  // Nothing landed.
  assert.deepStrictEqual(gw.listDrafts('s').nodes.map((n) => n.node), before.nodes.map((n) => n.node));

  // Numeric / shape problems on mask-1 rows.
  assert.strictEqual(errorCode(() => gw.addDrafts('s', { items: [{ node: 'bad', parent: 'r', keys: [NaN, 0, 0, 0], vals: [1, 0, 0, 0] }] })), 'invalid_keys');
  assert.strictEqual(errorCode(() => gw.addDrafts('s', { items: [{ node: 'bad', parent: 'r', keys: [1, 0, 0], vals: [1, 0, 0, 0] }] })), 'dim_mismatch');
  assert.strictEqual(errorCode(() => gw.addDrafts('s', { items: [{ node: 'bad', parent: 'r', keys: [1, 0, 0, 0], vals: [1, 0, 0, 0], mask: 2 }] })), 'invalid_mask');
  assert.strictEqual(gw.listDrafts('s').size, 1);
});

test('unknown node lookups and prunes are 404s', () => {
  const gw = newGw();
  fourDSetup(gw);
  assert.strictEqual(errorCode(() => gw.queryDraft('s', 'ghost')), 'unknown_node');
  assert.strictEqual(errorCode(() => gw.pruneDraft('s', 'ghost')), 'unknown_node');
  assert.strictEqual(errorCode(() => gw.commitDraft('s', { node: 'ghost', shard: 1 })), 'unknown_node');
});

// ---------------------------------------------------------------------------
// Prune / clear / commit
// ---------------------------------------------------------------------------

test('prune removes the whole subtree but leaves sibling branches intact', () => {
  const gw = newGw();
  fourDSetup(gw);
  gw.addDrafts('s', { items: [
    { node: 'r', keys: [1, 0, 0, 0], vals: [1, 0, 0, 0] },
    { node: 'a', parent: 'r', keys: [2, 0, 0, 0], vals: [1, 0, 0, 0] },
    { node: 'a1', parent: 'a', keys: [3, 0, 0, 0], vals: [1, 0, 0, 0] },
    { node: 'b', parent: 'r', keys: [4, 0, 0, 0], vals: [1, 0, 0, 0] },
  ] });
  const removed = gw.pruneDraft('s', 'a').removed.sort();
  assert.deepStrictEqual(removed, ['a', 'a1']);
  assert.deepStrictEqual(gw.listDrafts('s').nodes.map((n) => n.node).sort(), ['b', 'r']);
  // 'b' is still verifiable.
  assert.deepStrictEqual(gw.queryDraft('s', 'b').chain, ['r', 'b']);

  const cleared = gw.clearDrafts('s');
  assert.strictEqual(cleared.cleared, 2);
  assert.strictEqual(gw.listDrafts('s').size, 0);
});

test('commit into an existing shard conflicts and keeps the forest; invalid shard numbers are rejected', () => {
  const gw = newGw();
  fourDSetup(gw);
  gw.addShard('s', { shard: 3, keys: [9, 0, 0, 0], vals: [1, 0, 0, 0], mask: [1] });
  // Adding that shard required an empty forest; now populate it.
  gw.addDrafts('s', { items: [
    { node: 'r', keys: [1, 0, 0, 0], vals: [1, 0, 0, 0] },
    { node: 'a', parent: 'r', keys: [2, 0, 0, 0], vals: [1, 0, 0, 0] },
  ] });
  assert.strictEqual(errorCode(() => gw.commitDraft('s', { node: 'a', shard: 3 })), 'duplicate_shard');
  assert.strictEqual(gw.listDrafts('s').size, 2);
  assert.strictEqual(errorCode(() => gw.commitDraft('s', { node: 'a', shard: -1 })), 'invalid_shard');
  assert.strictEqual(gw.listDrafts('s').size, 2);
});

test('shard add/remove conflicts while the forest is non-empty; clearing unblocks both', () => {
  const gw = newGw();
  fourDSetup(gw);
  gw.addShard('s', { shard: 1, keys: [1, 0, 0, 0], vals: [1, 0, 0, 0], mask: [1] });
  gw.addDrafts('s', { items: [{ node: 'r', keys: [1, 0, 0, 0], vals: [1, 0, 0, 0] }] });

  assert.strictEqual(errorCode(() => gw.addShard('s', { shard: 2, keys: [1, 0, 0, 0], vals: [1, 0, 0, 0], mask: [1] })), 'forest_active');
  assert.strictEqual(errorCode(() => gw.removeShard('s', '1')), 'forest_active');
  assert.strictEqual(gw.listShards('s').shards.length, 1);

  gw.clearDrafts('s');
  gw.addShard('s', { shard: 2, keys: [1, 0, 0, 0], vals: [1, 0, 0, 0], mask: [1] });
  gw.removeShard('s', '2');
  assert.strictEqual(gw.listShards('s').shards.length, 1);
});

test('committing one chain does not bring side branches into the shard', () => {
  const gw = newGw();
  oneDSetup(gw);
  gw.addDrafts('s', { items: [
    { node: 'r', keys: [1000], vals: [-2] },
    { node: 'a', parent: 'r', keys: [1002], vals: [6] },
    { node: 'big', parent: 'r', keys: [1900], vals: [-9] },
  ] });
  gw.commitDraft('s', { node: 'a', shard: 7 });
  const shard = gw.listShards('s').shards[0];
  assert.strictEqual(shard.shard, 7);
  assert.strictEqual(shard.length, 2);
  assert.strictEqual(shard.steps, 2);
});

// ---------------------------------------------------------------------------
// Tolerance against shard removal (restore) and persistence
// ---------------------------------------------------------------------------

test('removing a shard restores pre-shard attention to within 1e-12 and drafts round-trip', () => {
  const os = require('node:os');
  const fs = require('node:fs');
  const path = require('node:path');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sag-draft-'));
  const file = path.join(dir, 'state.json');

  let gw = new Gateway({ stateFile: file });
  fourDSetup(gw);
  const base = gw.evaluate('s', { query: 'q' });
  gw.addShard('s', { shard: 1, keys: [3, 0, 0, 0], vals: [5, 0, 0, 0], mask: [1] });
  gw.removeShard('s', '1');
  const restored = gw.evaluate('s', { query: 'q' });
  near(restored.logPartition, base.logPartition, 1e-12, 'restore logZ');
  vecNear(restored.output, base.output, 1e-12, 'restore output');

  gw.addDrafts('s', { items: [
    { node: 'r', keys: [1, 2, 0, 0], vals: [1, -1, 0, 0], q: [1, 0, 0, 0] },
    { node: 'a', parent: 'r', keys: [2, -1, 0, 0], vals: [3, 1, 0, 0] },
  ] });
  const before = gw.queryDraft('s', 'a');
  gw.flushSync();

  const gw2 = new Gateway({ stateFile: file });
  const after = gw2.queryDraft('s', 'a');
  assert.deepStrictEqual(after.chain, before.chain);
  near(after.logPartition, before.logPartition, 1e-12, 'persisted logZ');
  vecNear(after.output, before.output, 1e-12, 'persisted output');
  assert.strictEqual(gw2.listDrafts('s').size, 2);
  fs.rmSync(dir, { recursive: true, force: true });
});

// ---------------------------------------------------------------------------
// Branch-scaling and memory
// ---------------------------------------------------------------------------

test('verification cost does not grow with the number of side branches', () => {
  const gw = newGw();
  fourDSetup(gw);
  // A fixed depth-8 spine...
  const spine = [];
  for (let i = 0; i < 8; i++) {
    spine.push({ node: 's' + i, parent: i === 0 ? null : 's' + (i - 1), keys: [1, 0, 0, 0], vals: [1, 0, 0, 0] });
  }
  gw.addDrafts('s', { items: spine });

  function timeQuery() {
    const t0 = process.hrtime.bigint();
    for (let k = 0; k < 50; k++) gw.queryDraft('s', 's7', { query: 'q' });
    return Number(process.hrtime.bigint() - t0) / 1e6;
  }
  timeQuery(); // warm-up
  const small = Math.min(timeQuery(), timeQuery(), timeQuery());

  // ...plus many side branches off the root that the spine query never walks.
  const side = [];
  for (let b = 0; b < 4000; b++) {
    side.push({ node: 'b' + b, parent: 's0', keys: [1, 0, 0, 0], vals: [1, 0, 0, 0] });
  }
  gw.addDrafts('s', { items: side });
  assert.strictEqual(gw.listDrafts('s').size, 4008);
  const large = Math.min(timeQuery(), timeQuery(), timeQuery());
  console.log('     spine query: 0 branches=' + small.toFixed(3) + 'ms 4000 branches=' + large.toFixed(3) + 'ms');
  assert.ok(large < Math.max(2, small * 4 + 1), 'query time scaled with branch count');
});

test('committing one chain drops only its subtree; disjoint trees survive', () => {
  const gw = newGw();
  oneDSetup(gw);
  gw.addDrafts('s', { items: [
    { node: 'r', keys: [1000], vals: [-2] },
    { node: 'a', parent: 'r', keys: [1002], vals: [6] },
    { node: 'big', parent: 'r', keys: [1900], vals: [-9] },
  ] });
  // A second, disjoint root tree that must be completely untouched.
  gw.addDrafts('s', { items: [
    { node: 't', keys: [500], vals: [1] },
    { node: 't1', parent: 't', keys: [501], vals: [2] },
  ] });
  const c = gw.commitDraft('s', { node: 'a', shard: 7 });
  assert.strictEqual(c.cleared, 1); // only the committed node's subtree
  const left = gw.listDrafts('s').nodes.map((n) => n.node).sort();
  assert.deepStrictEqual(left, ['big', 'r', 't', 't1']);
  // The surviving side node is still verifiable through its own chain.
  assert.deepStrictEqual(gw.queryDraft('s', 'big').chain, ['r', 'big']);
  assert.deepStrictEqual(gw.queryDraft('s', 't1').chain, ['t', 't1']);
  // Forest still active -> shard mutation stays blocked until it is cleared.
  assert.strictEqual(errorCode(() => gw.removeShard('s', '7')), 'forest_active');
  gw.clearDrafts('s');
  gw.removeShard('s', '7');
  assert.strictEqual(gw.listShards('s').shards.length, 0);
});

test('64-D, 256 shards, 128-entry batches building 512-deep chains stay within the memory budget', () => {
  const dim = 64;
  const nShards = 256;
  const batchLen = 128;
  const depth = 512;
  const gw = newGw();

  const pk = new Array(dim).fill(0).map((_, i) => Math.sin(i) * 0.01);
  const pv = new Array(dim).fill(0).map((_, i) => Math.cos(i) * 0.01);
  gw.publishPrefix({ prefix: 'P', keys: pk, vals: pv, mask: [1] });
  gw.openSession({ session: 'S', prefix: 'P' });
  gw.addQuery('S', { query: 'q', q: new Array(dim).fill(0).map((_, i) => (i === 0 ? 1 : 0)) });

  // 256 resident shards give the stored-step baseline the task names.
  for (let s = 0; s < nShards; s++) {
    const k = new Array(batchLen * dim).fill(0.001);
    const v = new Array(batchLen * dim).fill(0.001);
    gw.addShard('S', { shard: s, keys: k, vals: v, mask: new Array(batchLen).fill(1) });
  }

  if (global.gc) global.gc();
  const before = process.memoryUsage().rss;

  // Four chains of depth 512, delivered as 128-row batches whose rows are
  // reversed (out of order).  Cross-batch parents are already resident, while
  // each batch itself links through rows appearing in reverse order; 0-mask
  // poison rows are interleaved.
  const chains = 4;
  for (let c = 0; c < chains; c++) {
    let prev = null;
    for (let batch = 0; batch < depth / batchLen; batch++) {
      const base = batch * batchLen;
      const items = [];
      for (let i = batchLen - 1; i >= 0; i--) {
        const idx = base + i;
        // First node of a batch hangs off the previous batch's tip (already
        // resident); later nodes resolve their parent inside this batch.
        const parent = i === 0 ? (batch === 0 ? null : 'c' + c + '_' + (base - 1)) : 'c' + c + '_' + (idx - 1);
        items.push({
          node: 'c' + c + '_' + idx,
          parent,
          keys: new Array(dim).fill(0.002),
          vals: new Array(dim).fill(0.003),
        });
        items.push({ node: 'junk', mask: 0, keys: new Array(dim).fill(1e9), vals: new Array(dim).fill(1e9) });
      }
      gw.addDrafts('S', { items });
      prev = 'c' + c + '_' + (base + batchLen - 1);
    }
    assert.strictEqual(gw.queryDraft('S', prev).depth, depth);
  }

  if (global.gc) global.gc();
  const deltaMiB = (process.memoryUsage().rss - before) / (1024 * 1024);
  console.log('     forest rss delta (4 chains x depth ' + depth + ', D=' + dim + '): ' + deltaMiB.toFixed(1) + ' MiB (budget 64 MiB)');
  assert.ok(deltaMiB <= 64, 'forest memory grew by ' + deltaMiB + ' MiB');

  // Prune one whole chain in one call (it is its own rooted subtree).
  const pruneRes = gw.pruneDraft('S', 'c0_0');
  assert.strictEqual(pruneRes.removedCount, depth);
  assert.strictEqual(gw.listDrafts('S').size, depth * (chains - 1));

  // Commit the tip of another chain: its chain payload lands in a new shard
  // and the committed node's subtree (itself) is removed; the other two
  // chains stay intact.
  const tip = 'c1_' + (depth - 1);
  const committed = gw.commitDraft('S', { node: tip, shard: nShards + 1 });
  assert.strictEqual(committed.length, depth);
  assert.strictEqual(gw.listDrafts('S').size, depth * (chains - 1) - 1);
  // The remaining two chains survive; closeSession cleans everything.
  gw.closeSession('S');
  assert.strictEqual(errorCode(() => gw.queryDraft('S', 'c2_0')), 'unknown_session');
});

console.log('\n' + passed + ' passed, ' + failures.length + ' failed');
if (failures.length) process.exit(1);
