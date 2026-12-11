'use strict';

// HTTP-level conformance for the draft-forest routes, against an embedded
// server (same harness as test/http.js).

const assert = require('node:assert');
const http = require('node:http');
const { Gateway } = require('../lib/gateway');
const { createServer } = require('../lib/server');

let failures = 0;

function request(port, method, p, body) {
  return new Promise((resolve, reject) => {
    const payload = body === undefined ? null : Buffer.from(JSON.stringify(body));
    const req = http.request(
      { host: '127.0.0.1', port, method, path: p, headers: payload ? { 'content-type': 'application/json', 'content-length': payload.length } : {} },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const text = Buffer.concat(chunks).toString('utf8');
          let json = null;
          try { json = text ? JSON.parse(text) : null; } catch (e) { json = { raw: text }; }
          resolve({ status: res.statusCode, body: json });
        });
      }
    );
    req.on('error', reject);
    if (payload) req.write(payload);
    req.end();
  });
}

async function main() {
  const gw = new Gateway({ stateFile: null });
  const server = createServer(gw);
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;

  const checks = [];
  function check(name, cond, extra) {
    checks.push(name);
    if (cond) console.log('ok   ' + name);
    else {
      failures += 1;
      console.log('FAIL ' + name + (extra ? ' :: ' + JSON.stringify(extra) : ''));
    }
  }

  try {
    let r = await request(port, 'POST', '/prefixes', {
      prefix: 'p',
      keys: [1000, 1e9, 1e9, 1e9],
      vals: [1, 0, 0, 0],
      mask: [1, 0, 0, 0],
    });
    check('publish 1-D prefix', r.status === 201 && r.body.dim === 1, r.body);
    r = await request(port, 'POST', '/sessions', { session: 's', prefix: 'p' });
    check('open session', r.status === 201, r.body);

    // Columnar, out-of-order batch with a 0-mask poison/duplicate row.
    r = await request(port, 'POST', '/sessions/s/drafts', {
      ids: ['a', 'r', 'b', 'r'],
      parents: ['r', null, 'r', 'r'],
      mask: [1, 1, 1, 0],
      keys: [1002, 1000, 1900, 1e9],
      vals: [6, -2, -9, 1e9],
    });
    check('draft batch accepted 3 / skipped 1', r.status === 201 && r.body.accepted === 3 && r.body.skipped === 1, r.body);

    r = await request(port, 'GET', '/sessions/s/drafts');
    check('list drafts', r.status === 200 && r.body.size === 3 && r.body.roots.length === 1, r.body);

    r = await request(port, 'GET', '/sessions/s/drafts/a');
    check('verify node a: depth 2, 3 steps', r.status === 200 && r.body.depth === 2 && r.body.steps === 3, r.body);
    assert.ok(Math.abs(r.body.logPartition - 1002.2395) <= 1e-4, 'logZ ' + r.body.logPartition);
    assert.ok(Math.abs(r.body.output[0] - 4.6154) <= 1e-4, 'output ' + r.body.output[0]);
    check('spec numbers over HTTP', true);

    // Rejections leave state intact.
    r = await request(port, 'POST', '/sessions/s/drafts', {
      ids: ['x'], parents: ['ghost'], mask: [1], keys: [1], vals: [1],
    });
    check('unknown parent -> 400', r.status === 400 && r.body.error === 'unknown_parent', r.body);
    r = await request(port, 'POST', '/sessions/s/drafts', {
      ids: ['z'], parents: [null], mask: [0], keys: [1e9], vals: [1e9],
    });
    check('all-zero batch -> 400', r.status === 400 && r.body.error === 'all_zero_batch', r.body);
    r = await request(port, 'POST', '/sessions/s/drafts', {
      ids: ['c'], parents: ['c'], mask: [1], keys: [1], vals: [1],
    });
    check('self cycle -> 400', r.status === 400 && r.body.error === 'cycle_detected', r.body);
    r = await request(port, 'GET', '/sessions/s/drafts/nope');
    check('unknown node -> 404', r.status === 404 && r.body.error === 'unknown_node', r.body);

    // Live forest blocks shard mutation.
    r = await request(port, 'POST', '/sessions/s/shards', { shard: 9, keys: [1], vals: [1], mask: [1] });
    check('shard add blocked while forest active', r.status === 409 && r.body.error === 'forest_active', r.body);
    r = await request(port, 'DELETE', '/sessions/s/shards/9');
    check('shard remove blocked while forest active', r.status === 409 && r.body.error === 'forest_active', r.body);

    // Prune a side branch.
    r = await request(port, 'DELETE', '/sessions/s/drafts/b');
    check('prune b', r.status === 200 && r.body.removedCount === 1 && r.body.size === 2, r.body);

    // Commit the a-chain into shard 1, then reproduce its attention through
    // the legacy evaluate route with an inline query vector.
    r = await request(port, 'POST', '/sessions/s/drafts/a/commit', { shard: 1 });
    check('commit a into shard 1', r.status === 200 && r.body.length === 2 && r.body.shard === 1, r.body);
    const committed = r.body;
    r = await request(port, 'POST', '/sessions/s/evaluate', { q: [1] });
    check('evaluate reproduces committed chain', r.status === 200 && Math.abs(r.body.logPartition - committed.logPartition) <= 1e-9, r.body);
    check('output reproduces committed chain', Math.abs(r.body.output[0] - committed.output[0]) <= 1e-9);

    // Forest still holds the shared root; clear it, then shard removal works.
    r = await request(port, 'GET', '/sessions/s/drafts');
    check('root remains after commit', r.status === 200 && r.body.size === 1, r.body);
    r = await request(port, 'DELETE', '/sessions/s/drafts');
    check('clear forest', r.status === 200 && r.body.cleared === 1, r.body);
    r = await request(port, 'DELETE', '/sessions/s/shards/1');
    check('shard removable once forest empty', r.status === 200 && r.body.removed === true, r.body);

    // /v1 prefix alias works too.
    r = await request(port, 'POST', '/v1/sessions/s/drafts', {
      items: [{ node: 'solo', keys: [7], vals: [2] }],
    });
    check('v1 alias batch', r.status === 201 && r.body.accepted === 1, r.body);
    r = await request(port, 'POST', '/v1/sessions/s/drafts/solo/prune');
    check('v1 alias prune', r.status === 200 && r.body.removedCount === 1, r.body);

    // Malformed JSON still handled by the generic body parser.
    r = await new Promise((resolve) => {
      const req = http.request({ host: '127.0.0.1', port, method: 'POST', path: '/sessions/s/drafts', headers: { 'content-type': 'application/json' } }, (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => resolve({ status: res.statusCode, body: JSON.parse(Buffer.concat(chunks).toString()) }));
      });
      req.end('{not json');
    });
    check('invalid JSON -> 400', r.status === 400 && r.body.error === 'invalid_json', r.body);
  } finally {
    await new Promise((r) => server.close(r));
  }

  console.log('\nHTTP drafts: ' + (failures === 0 ? 'all ' + checks.length + ' checks passed' : failures + ' failed'));
  if (failures) process.exit(1);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
