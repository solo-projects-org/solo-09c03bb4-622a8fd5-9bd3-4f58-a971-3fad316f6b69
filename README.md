# Sharded-attention gateway

A small HTTP service that evaluates masked key/value attention across a
versioned prefix and a set of variable-length, independently-masked shards.

## Run

```bash
docker compose up -d --build
curl -s localhost:8300/healthz
```

or directly:

```bash
node lib/main.js          # PORT=8300 by default
```

Environment:

| variable | default | meaning |
| --- | --- | --- |
| `PORT` | `8300` | listen port |
| `SAG_STATE_FILE` | unset (no persistence) | path of the JSON state file |
| `SAG_PERSIST` | `1` | set `0` to force persistence off |

## Semantics

* **Prefix versions.** `POST /prefixes` publishes a new immutable version of a
  named prefix and returns its version number.  `GET /prefixes/:id/versions`
  lists the versions together with the live, resident and reference counts.
* **Retirement.** `POST /prefixes/:id/versions/:ver/retire` stops the version
  from accepting new sessions.  Sessions already bound to it — including
  queries registered after the retirement — keep working unchanged.  The
  payload is released once the last session referencing it is closed.
* **Sessions.** `POST /sessions` locks a prefix version: the requested one, or
  the latest live version when `version` is omitted.  Every query, shard write
  and evaluation in that session uses the locked version, so publishing a new
  version never disturbs work in progress.  `DELETE /sessions/:id` drops the
  session's shards and releases its references.
* **Queries.** `POST /sessions/:id/queries` registers a D-dimensional query
  vector; more queries may be added at any time while the session is open.
* **Shards.** `POST /sessions/:id/shards` stores a masked, variable-length
  key/value block under a session-local integer number.  `DELETE
  /sessions/:id/shards/:n` removes it.  All-zero shards are accepted but
  contribute no steps.

### Evaluation

`POST /sessions/:id/evaluate` with `{"query": id}` (or `{"queries": [...]}`, or
`{}` for every registered query) returns

* `steps` — number of participating steps,
* `logPartition` — log-sum-exp of the scaled dot products,
* `output` — the exponential-normalised, weighted value vector.

For a query `q`, every position `i` whose **prefix** (or shard) mask is 1 and
whose **query** position is valid contributes

```
s_i = (q · k_i) / sqrt(D)
```

Positions masked 0 are skipped *before* the dot product, so a huge value parked
behind a 0 mask (e.g. `1e9`) can never overflow or bias the result.  Logits are
combined with a streaming log-sum-exp, so the QK^T matrix is never
materialised; memory stays proportional to the stored key/value data rather
than to `queries × steps`.

The accumulator visits prefix positions first and then shards in ascending
shard-number order.  This makes the result independent of how the same steps
are split or merged across shards, and of the order in which shards were
inserted.  Removal is a single map delete, so its cost does not grow with shard
length.

### Validation

Malformed input is rejected with a 4xx status and a stable `error` code, and
leaves the gateway state untouched.  This covers masks containing anything but
0/1, non-finite numbers, dimension or length mismatches, duplicate shard
numbers and removals of unknown shard numbers.

## Draft forest (speculative decoding)

Every session additionally owns a **draft forest**: a set of rooted trees of
draft nodes.  A node carries D-dimensional key/value vectors (and optionally
its own D-dimensional query vector, defaulting to all-ones) plus a nullable
parent id.  Batches may arrive split and out of order, as long as every parent
is a known mask-1 node or another mask-1 node in the same batch.

* **Add a batch** — `POST /sessions/:id/drafts`.  Three body shapes work:
  `{"items":[{node, parent, mask, keys, vals, q?}, ...]}`, a single
  `{"item":{...}}`, or columnar `{"ids":[...], "parents":[...], "mask":[...],
  "keys":[...], "vals":[...], "qs":[...]}`.  Mask-0 rows are discarded
  *before* any numeric validation, so finite dirty values (e.g. `1e9`, `NaN`)
  and duplicate ids parked behind a 0 mask are simply counted as `skipped`.
* **Verify a node** — `GET|POST /sessions/:id/drafts/:node`.  Attention runs
  over the locked prefix mask-1 steps, the stored shards (ascending shard
  number) and the root→node chain only.  Side branches are never walked, so
  the cost is independent of the number of branches.  Returns `depth`
  (chain length), `steps`, `logPartition`, the normalised `output`, and the
  `chain` of node ids.  A registered query id (`{"query": "..."}`) or an
  inline vector (`{"q": [...]}`) may override the node's stored query.
* **Prune** — `DELETE /sessions/:id/drafts/:node` (or `.../prune`) removes the
  node's whole subtree.
* **Clear** — `DELETE /sessions/:id/drafts` empties the forest.
* **Commit** — `POST /sessions/:id/drafts/:node/commit` with `{"shard": n}`
  writes the root→node chain (in order, every position mask-1) into a new
  shard, returns the same numbers as verification, and prunes the committed
  node's subtree.  Ancestors and disjoint trees remain.

### Forest integrity rules

A rejected request leaves the forest byte-identical.  The rejected cases are:
duplicate mask-1 ids (stored or within a batch), an unknown parent, a parent
that is a mask-0 row, a cycle (including a self-parent), an all-zero batch,
and any non-finite value or dimension mismatch on a mask-1 row.

While a forest holds nodes, `POST`/`DELETE` shards return `409 forest_active`
so a computed chain can never be invalidated; committing or clearing the
forest unblocks shard mutation again.  Closing a session drops its forest
along with its shards, and the forest round-trips through `SAG_STATE_FILE`.

Splitting a batch, reordering rows, or changing which rows sit behind a 0 mask
does not move verification results (agreement within `1e-9`); removing and
re-adding a shard restores the prior result within `1e-12`.  Verification,
pruning and commit never scale linearly with the number of side branches, and
a 64-D workload of four 512-deep chains built from 128-row batches on top of
256 shards grows RSS by well under 64 MiB.

### Draft specification example

A 1-D prefix `(1000, 1)` with three mask-0 `1e9` positions, then the batch

```json
{"ids":["a","r","b","r"],
 "parents":["r",null,"r","r"],
 "mask":[1,1,1,0],
 "keys":[1002,1000,1900,1e9],
 "vals":[6,-2,-9,1e9]}
```

accepts `a`, `r`, `b` and skips the mask-0 duplicate.  Verifying `a` gives
depth 2, 3 steps, `logPartition = 1002.2395` and weighted value `4.6154`.
Committing `a` into shard 1 and evaluating with the same query reproduces both
numbers within `1e-4` (and within `1e-9` of the verification response).

## Tests

```bash
npm test                 # unit/semantic + draft-forest + HTTP suites
node test/http.js        # HTTP conformance against an embedded server
node test/drafts-http.js # draft-forest HTTP conformance
```

The semantic suite includes the specification example: a 4-D prefix with one
mask-1 position `(key 1000, value 1)` and three mask-0 positions holding
`1e9`; adding shards `1 = (key 1002, value 3)` and `2 = (key 1900, value -5)`
and then removing shard 2 gives 2 steps, `logPartition = 1002.126928` and
first output coordinate `2.761594`.
