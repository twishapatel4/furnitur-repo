# Server cost reduction: chat record

Session: "server instance reduce costing". Project: `furniture-bot-demo`.

**Caveats that apply throughout**
- Server prices come from `docs/GPU_AND_MODELS.md` (AWS list prices, us-east-1, fetched 2026-12-16). `t3.micro`, `t3.small` and `t3.medium` prices are from memory.
- Gemini prices are from memory and unverified (about $0.30 per 1M input tokens and $2.50 per 1M output tokens for 2.5 Flash). Confirm current rates before committing.
- Accuracy ratings are qualitative judgements. The project has no Recall@10 benchmark yet.
- The code was not read in detail (`graph.py`, `vector_store.py`, `search.py`). `.env` was deliberately not opened.

---

## 1. User: initial goal

> We will buy a server with minimum RAM and move to the lowest cost with good accuracy. Use open source, but if server cost increases we can switch to Gemini API calls for each. Need a comparison of what is affordable, considering accuracy.

### Assistant: framework and questions

Three facts were needed: the task, the volume, and latency/privacy needs.

| | Self-host open source | Gemini API |
|---|---|---|
| Fixed cost | Server rent 24/7, even when idle | $0 |
| Variable cost | ~0 per request | Per token (Flash-class is the cheap tier) |
| RAM/GPU | Small quantized model on CPU needs ~4-16 GB RAM. Good accuracy needs a GPU, which costs much more. | None |
| Accuracy | Small models are weaker | Best, especially Flash/Pro |
| Ops work | You patch, monitor, scale | None |

Rule of thumb:
- Low volume (under ~10-50k requests/month): Gemini Flash is almost always cheaper.
- High, steady volume: self-hosting wins once monthly API spend exceeds server rent. Break-even is roughly `server $/month / Gemini $/request`.
- Hybrid: a small open-source model for easy requests, Gemini for hard ones.

---

## 2. User: "check @furniture-bot-demo/"

### Assistant: project review

**What it is:** a FastAPI app doing catalogue search over 5 PDFs. Search is local: SigLIP 2 embeddings, Qdrant vectors, Neo4j for source links. Gemini 2.5 Flash is optional and does three jobs: chat reply text, describing an uploaded image, and one-off batch description of catalogue images. `GEMINI_ENABLED` (`app/flags.py`) switches all three off at once.

**Server numbers (from the project's GPU doc)**

| Component | RAM (measured) |
|---|---|
| App + embedding model | ~0.8 GB |
| Neo4j | ~0.85 GB |
| Qdrant | ~0.15 GB |
| **Total** | **~1.8 GB** |

Options in the doc: `m6i.large` (2 vCPU / 8 GB, ~$70/month), `m6i.xlarge` (4 vCPU / 16 GB, ~$140/month), `g4dn.xlarge` GPU (~$384/month), `g6.xlarge` (~$588/month, only for local vision).

**Cost comparison for this stack**

| Option | Monthly cost | Accuracy | Notes |
|---|---|---|---|
| Search only, Gemini off | Server only: ~$70, or ~$30-35 if RAM drops to 4 GB | Visual similarity only, weaker colour/category, template replies | Stack uses ~1.8 GB RAM |
| Gemini on, light use | Server + ~$0.0015-0.003 per image search (2 calls) | Best | ~$15-30 per 10k image searches, $150-300 per 100k |
| Local LLM replies (Ollama `qwen3:4b`) | +~$70 (needs the 16 GB box) | OK | Slow on CPU; cheaper than Gemini only above ~70k replies/month |
| Local vision | ~$588 | Comparable | Break-even needs ~590k image calls/month. Not worth it. |

One-off: describing the remaining ~1,080 images with Gemini is roughly $1-3.

**Recommendation at that point**
1. Gemini once at index time for image descriptions.
2. Search stays local and free; Gemini for uploaded-image understanding.
3. Template replies by default; Gemini replies only if the client asks.
4. Cache Gemini results by image hash, rate-limit at the proxy, try `gemini-2.5-flash-lite`.
5. Start on `m6i.large`. Consider dropping Neo4j (0.85 GB) so a 4 GB box can run everything.

**Issues found**
- Numbers differ across docs: ARCHITECTURE says 523 images and 1,510 vectors; the GPU doc says 1,189 images and ~2,300 vectors.
- The GPU doc plans to replace SigLIP 2 with CLIP + EmbeddingGemma, but ARCHITECTURE and README describe SigLIP 2 only. CLIP may score lower; no benchmark exists.
- Demo password `furniture-demo-password` is hardcoded in `docker-compose.yml` and in both docs. Change before deploy.
- Keep Gemini concurrency at 3 (503 errors measured at 6-12 parallel calls).
- EC2 speed is unverified (CPU numbers come from a faster local machine).
- Confirm `.env` is gitignored.

---

## 3. User: minimise server cost

> Need to minimise server cost. Can we switch to Gemini completely with no models? Also only one DB instead of two? And if RAM drops to 2 GB, will it cost less than Gemini calls?

### Assistant

**All Gemini, no local models?** Possible but poor value.
- Gemini embeddings (as far as known) are text-only. Image-to-image search would need Gemini to describe every image (index time and each upload), then embed the text. A Vertex AI multimodal embedding API exists but was not verified.
- Accuracy is lower for "find a sofa that looks like this".
- Speed: one describe call took ~6 s (measured in the doc) versus 0.24-0.5 s for local image search.
- RAM saved is only ~0.8 GB (the SigLIP model). Indexing tools (OCR, PyMuPDF) can run on the dev machine.

**One DB instead of two?** Yes, and it is the best saving. Per ARCHITECTURE.md, Neo4j only resolves Qdrant hits to catalogue, page and image links, and uses ~0.85 GB (nearly half of 1.8 GB).

| Option | RAM | Effort |
|---|---|---|
| Qdrant only (page/source link in each vector payload) | ~0.15 GB | Smallest change |
| PostgreSQL + pgvector (the doc's recommended target) | ~0.3-0.5 GB | Bigger migration, better if prices/stock/dimensions arrive |
| SQLite + numpy | ~0 | Works at ~2,300 vectors; weak if you grow or add filters |

**2 GB server: does it cost less than Gemini?** Dropping Neo4j gets to ~1.0-1.2 GB (app+SigLIP 0.8 GB, Qdrant 0.15 GB), so 2 GB works with the model kept local.

| Setup | RAM | Server | Gemini per request | Search speed |
|---|---|---|---|---|
| Today (Neo4j + Qdrant + SigLIP) | ~1.8 GB, so 8 GB box | ~$70 | $0 with Gemini off | <1 s |
| **Qdrant only + local SigLIP, Gemini off** | ~1.1 GB, so **2 GB box** | **~$15** (`t3.small`) | **$0** | <1 s |
| Qdrant only + all Gemini | ~0.4 GB, so 1 GB box | ~$8 (`t3.micro`) | ~$0.002 per image search | ~6 s+ |

- Full Gemini saves only ~$7/month of server. That equals ~3,500 image searches of Gemini cost. Above that volume the 2 GB local-model setup is cheaper, faster and better for image matching.
- 2 GB is tight: add swap. `t3` is burstable and slows under steady load. Fallback is `t3.medium` (4 GB, ~$30).
- Do not add EmbeddingGemma (1.2 GB); it would not fit.

**Plan:** remove Neo4j, run `t3.small` with local SigLIP and `GEMINI_ENABLED=false` at runtime, run Gemini once for the remaining ~1,080 image descriptions (~$1-3), enable Gemini at runtime only for features the client needs, with caching and rate limits.

---

## 4. User: could Neo4j replace Qdrant instead?

> Keep the one that is more useful. If Neo4j can provide what Qdrant helps with, Qdrant can be dropped and Neo4j kept. Consider accuracy and good results too.

### Assistant

Yes, Neo4j 5.11+ has native vector indexes (the project runs 5.26), so Neo4j can replace Qdrant technically. Keeping Neo4j alone is less efficient unless graph features are coming.

**Accuracy: no difference.** Quality comes from the embedding model (SigLIP 2) and the query logic (65/35 image-text blend, category adjustment). Both databases only run nearest-neighbour search on the same vectors. At ~2,300 vectors even approximate search is almost exact. Verify by running the same queries on both and comparing top-10 (also your first benchmark).

| | Qdrant alone | Neo4j alone |
|---|---|---|
| Vector search | Purpose-built, filtered search | Works (768 dims fine); weaker filtering, not needed at this size |
| Source links | Store in payload | Native |
| Item/room relationships (future) | Cannot do | **Strength** |
| RAM | ~0.15 GB | ~0.85 GB now; maybe ~0.5 GB tuned (guess) |
| Fits 2 GB box with local SigLIP | Comfortable (~1.1 GB) | Tight or fails (~1.4-1.7 GB) |
| Smallest safe server | `t3.small` ~$15 | `t3.medium` ~$30 |
| Code change | Remove Neo4j lookups, move links into payload | Rewrite `vector_store.py` (91 lines) |

**Decision rule**
- Recommended: Qdrant only. Same accuracy, ~$15/month cheaper, less RAM pressure.
- Neo4j only if recommendations like "matching table for this sofa" or room sets are a committed requirement. Budget the 4 GB box.
- Third path: PostgreSQL + pgvector, best if product data arrives.

---

## 5. User: what do graph features improve, and what must be used?

### Assistant

Graph features only help once individual products exist as records with attributes. Today only page and image matches exist.

| Feature | Example | Graph needed? |
|---|---|---|
| Matching pieces | "Table that goes with this sofa" | Helps (compatibility edges) |
| Room sets | Photo shows sofa + table + rug, recommend the rest | Helps (room contains items) |
| Same collection | Other pieces from the same line | Light; a Postgres column is enough |
| Multi-hop recommendations | A pairs with B pairs with C | Strong fit |
| Explainable results | "Because: same oak material, modern style, same collection" | Helps (show the path) |
| Hard constraints plus relationships | "Modern, under budget, fits my table" | Partly |
| Plain similarity | "10 sofas", "like this image" | **No** (vectors do this) |
| Price, stock, dimension filters | Budget and size | **No** (relational columns) |

**Not fixed by a graph:** visual-matching accuracy (still the embedding model) and wrong relationships (a graph holds only the edges you give it).

**Must have first**
1. Product records: dedupe images into real items, with crops from room scenes (Grounding DINO + SAM 2).
2. Verified attributes: category, style, colour, material, collection, dimensions. Gemini can draft; verify before showing as fact.
3. A source for edges: same room photo, same catalogue page/collection, rules, reviewed Gemini pairings, or client-curated sets.
4. Labelled test queries (Recall@10 / nDCG@10).

**What to use**

| Need | Use |
|---|---|
| Vector similarity | Qdrant (or pgvector) |
| Product facts and filters | PostgreSQL |
| 1-hop relationships | PostgreSQL join tables |
| 2+ hop relationships, path explanations | Neo4j |
| Extracting edges from images/text | Gemini (batch, one-off) |

**Recommendation:** do not add or keep Neo4j for graph features yet. Build product records first and store relationships in plain tables. Move to Neo4j when 2+ hop queries or path explanations become the product. If graph features are committed now, use the 4 GB `t3.medium` (~$30/month) or larger.

---

## 6. User: compare four setups on cost and accuracy

> Compare: one with just Qdrant, one with Qdrant + graph, one with an open-source model, one with total Gemini. Consider cost and accuracy in all.

### Assistant

**Setups**
- **A. Qdrant only:** local SigLIP embeddings; Gemini once at index time, off at runtime.
- **B. Qdrant + Neo4j graph:** A plus relationship edges.
- **C. Open-source models:** local embeddings plus local LLM/vision (Ollama, Qwen). No Gemini.
- **D. Total Gemini:** no local models; Gemini describes and embeds; Qdrant stores vectors.

**Cost**

| | Server | Per image search | Monthly at 10k searches | Monthly at 100k searches |
|---|---|---|---|---|
| A | t3.small 2 GB, ~$15 | $0 | ~$15 | ~$15-30 (CPU may need an upgrade) |
| B | t3.medium 4 GB ~$30 (up to m6i.large $70) | $0 | ~$30-70 | ~$30-70 |
| C, text LLM only | m6i.xlarge 16 GB, ~$140 | $0 | ~$140 | ~$140 |
| C, with local vision | g6.xlarge GPU, ~$588 | $0 | ~$588 | ~$588 |
| D | t3.micro 1 GB, ~$8 | ~$0.002-0.004 | ~$28-48 | ~$210-410 |

One-off: image descriptions with Gemini ~$1-3 (A, B); building edges is staff time (B); C local vision on the dev GPU was not viable (44-158 s per image).

**Accuracy (qualitative)**

| | Visual similarity | Colour/category understanding | Recommendations | Reply quality | Speed |
|---|---|---|---|---|---|
| A | Strong (SigLIP) | Good after Gemini index-time descriptions | None | Template | <1 s |
| B | Same as A | Same as A | Only if edges are built and correct | Template or optional Gemini | <1 s |
| C | Strong (same embeddings) | Weaker (small local vision) | None | Okay, slow on CPU | <1 s search, 15-30 s reply (estimate) |
| D | Weaker for "looks like this" | Best | None | Best | ~6 s+, 503 errors above 3 parallel calls |

**Verdict**
- Best cost/accuracy balance now: **A**. D is cheaper than A only below ~3.5k searches/month.
- B costs ~$15-55/month more than A for the same search results; worth it only if edges are real, reviewed and tested.
- C is rarely worth it. Without GPU vision it gives the same search results as A for $125+ more per month. With GPU vision it costs ~$588 and describes images less accurately than Gemini. Choose it only if data must not leave your server.
- D is best at understanding images, worst at exact visual match, and the most expensive above ~25k searches/month.
- Practical upgrade: A with Gemini on only for uploaded-image understanding, about +$0.001 per image search (~$10 at 10k, ~$100 at 100k).

**Recommendation:** start with A, move to B when product records and verified relationship edges exist, keep Gemini as the runtime switch.

---

## Final recommendation

1. Drop Neo4j for now; run **Qdrant only** with local SigLIP on a **2 GB `t3.small` (~$15/month)**, with swap.
2. Keep `GEMINI_ENABLED=false` at runtime by default. Run Gemini once to describe the remaining ~1,080 images (~$1-3).
3. Turn Gemini on at runtime only for uploaded-image understanding (and replies if the client asks), with caching by image hash and rate limits.
4. Build product records and verified attributes before any graph work; add Neo4j or PostgreSQL relationship tables when relationship features are committed.
5. Before any model or DB swap, build a small labelled query set and measure Recall@10.

## Open items
- Verify current Gemini and AWS prices.
- Read `graph.py`, `vector_store.py`, `search.py` to confirm what depends on Neo4j and size the Qdrant-only migration.
- Measure real search time and RAM on the target instance.
- Reconcile the stale image/vector counts across docs.
- Change the demo Neo4j password and confirm `.env` is gitignored.
