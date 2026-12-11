'use strict';

// Draft forest for speculative-decoding verification.
//
// A session owns one forest.  Every accepted (mask-1) batch row becomes a
// draft node carrying its D-dimensional key/value (and optionally its own
// query vector).  Nodes are linked by nullable parent ids, so the forest is a
// set of rooted trees; batch rows may arrive out of order and may reference
// parents accepted in an earlier batch.
//
// The only structural operation that needs the ancestors of a node is
// verification (attention over the locked prefix, the stored shards and the
// root -> node chain).  Parent pointers make that walk O(chain depth): side
// branches are never touched, so query / commit cost never grows with the
// number of branches.  Child sets make subtree pruning proportional to the
// removed subtree rather than to the whole forest.
//
// Graph rules enforced here (all checks happen before any mutation, so a
// rejected batch leaves the stored forest byte-identical):
//   * a batch with no mask-1 row is rejected;
//   * mask-1 ids must be unique among stored nodes and the batch;
//   * every non-null parent must resolve to a stored or batch mask-1 node
//     (mask-0 rows are skipped first and can therefore never be parents);
//   * the merged graph must stay acyclic.

const { badRequest, conflict, notFound } = require('./errors');

class DraftNode {
  constructor(id, parent, dim, keys, vals, q) {
    this.id = id;
    this.parent = parent; // string id, or null for a root
    this.dim = dim;
    this.keys = keys;     // Float64Array(D)
    this.vals = vals;     // Float64Array(D)
    this.q = q;           // Float64Array(D), shared default when omitted
    this.children = new Set();
  }
}

class DraftForest {
  constructor(dim) {
    this.dim = dim;
    this.nodes = new Map(); // id -> DraftNode
    this.roots = new Set();
    this.defaultQ = new Float64Array(dim);
    this.defaultQ.fill(1);
  }

  get size() {
    return this.nodes.size;
  }

  has(id) {
    return this.nodes.has(id);
  }

  get(id) {
    return this.nodes.get(id);
  }

  // rows: [{id, parent, mask, keys, vals, q}, ...].  Mask-0 rows are ignored
  // before any validation (dirty finite values and duplicate ids included).
  // Returns {accepted, skipped}.  Throws HttpError without mutating on any
  // structural problem.
  addBatch(rows) {
    const valid = [];
    let skipped = 0;
    for (const row of rows) {
      if (row && row.mask === 1) valid.push(row);
      else skipped += 1;
    }
    if (valid.length === 0) {
      throw badRequest('all_zero_batch', 'a draft batch must contain at least one mask-1 position');
    }

    const batchIds = new Set();
    for (const row of valid) {
      if (this.nodes.has(row.id)) {
        throw conflict('duplicate_node', 'draft node ' + row.id + ' already exists in the forest');
      }
      if (batchIds.has(row.id)) {
        throw conflict('duplicate_node', 'draft node ' + row.id + ' appears more than once in the batch');
      }
      batchIds.add(row.id);
    }

    const known = (id) => this.nodes.has(id) || batchIds.has(id);
    for (const row of valid) {
      if (row.parent !== null && !known(row.parent)) {
        throw badRequest('unknown_parent', 'parent ' + row.parent + ' of node ' + row.id + ' is not a known mask-1 node');
      }
    }

    // Cycle check on the provisional (stored + batch) graph.  The stored part
    // is acyclic by construction, so walking parent links from every new node
    // with a per-walk seen set detects any cycle involving batch nodes
    // (including a self-parent).  Cost is O(batch size * chain depth).
    const provisional = new Map();
    for (const row of valid) provisional.set(row.id, row.parent);
    const parentOf = (id) => {
      if (provisional.has(id)) return provisional.get(id);
      const node = this.nodes.get(id);
      return node ? node.parent : null;
    };
    for (const start of batchIds) {
      const seen = new Set();
      let cur = start;
      while (cur !== null) {
        if (seen.has(cur)) {
          throw badRequest('cycle_detected', 'draft edges form a cycle at node ' + cur);
        }
        seen.add(cur);
        cur = parentOf(cur);
      }
    }

    // All checks passed: create first, link afterwards so out-of-order rows
    // (child before parent inside one batch) work identically.
    const created = new Map();
    for (const row of valid) {
      const q = row.q || this.defaultQ;
      const node = new DraftNode(row.id, row.parent, this.dim, row.keys, row.vals, q);
      this.nodes.set(row.id, node);
      created.set(row.id, node);
      if (row.parent === null) this.roots.add(row.id);
    }
    for (const row of valid) {
      if (row.parent === null) continue;
      const parent = this.nodes.get(row.parent);
      parent.children.add(row.id);
    }
    return { accepted: valid.length, skipped };
  }

  // Remove the subtree rooted at `id` (the node itself plus every descendant).
  // Cost is proportional to the removed subtree, never to the whole forest.
  prune(id) {
    if (!this.nodes.has(id)) {
      throw notFound('unknown_node', 'draft node ' + id + ' is not in the forest');
    }
    const removed = [];
    const stack = [id];
    while (stack.length) {
      const cur = stack.pop();
      const node = this.nodes.get(cur);
      if (!node) continue;
      removed.push(cur);
      for (const child of node.children) stack.push(child);
    }
    for (const cur of removed) {
      const node = this.nodes.get(cur);
      if (node.parent !== null) {
        const parent = this.nodes.get(node.parent);
        if (parent) parent.children.delete(cur);
      }
      this.nodes.delete(cur);
      this.roots.delete(cur);
    }
    return removed;
  }

  clear() {
    const n = this.nodes.size;
    this.nodes.clear();
    this.roots.clear();
    return n;
  }

  // Root -> node chain.  O(depth), independent of side branches.
  chainOf(id) {
    const chain = [];
    const seen = new Set();
    let cur = id;
    while (cur !== null && cur !== undefined) {
      if (seen.has(cur)) {
        throw badRequest('cycle_detected', 'draft edges form a cycle at node ' + cur);
      }
      seen.add(cur);
      const node = this.nodes.get(cur);
      if (!node) {
        throw notFound('unknown_node', 'draft node ' + cur + ' is not in the forest');
      }
      chain.push(node);
      cur = node.parent;
    }
    chain.reverse();
    return chain;
  }

  // ---- persistence -------------------------------------------------------

  exportNodes() {
    const out = [];
    for (const node of this.nodes.values()) {
      out.push({
        id: node.id,
        parent: node.parent,
        keys: Array.from(node.keys),
        vals: Array.from(node.vals),
        q: node.q === this.defaultQ ? null : Array.from(node.q),
      });
    }
    return out;
  }

  // Rebuild from a snapshot.  Snapshots are produced by exportNodes, so the
  // graph is trusted; nodes are still created before linking to tolerate any
  // ordering in the persisted array.
  importNodes(list) {
    const all = list || [];
    for (const rec of all) {
      const keys = Float64Array.from(rec.keys || []);
      const vals = Float64Array.from(rec.vals || rec.keys || []);
      const q = rec.q ? Float64Array.from(rec.q) : this.defaultQ;
      const node = new DraftNode(rec.id, rec.parent === undefined ? null : rec.parent, this.dim, keys, vals, q);
      this.nodes.set(rec.id, node);
      if (node.parent === null) this.roots.add(rec.id);
    }
    for (const node of this.nodes.values()) {
      if (node.parent !== null) {
        const parent = this.nodes.get(node.parent);
        if (parent) parent.children.add(node.id);
      }
    }
  }
}

module.exports = { DraftForest, DraftNode };
