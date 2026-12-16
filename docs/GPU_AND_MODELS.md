# Hardware and Deployment Plan: GPU vs CPU

How to read the numbers:
- **(measured)** = measured on the dev machine (16-core CPU, 31 GB RAM, NVIDIA T1200 GPU with 4 GB VRAM).
- **(estimate)** = taken from model cards or reasoning; not run here. Re-measure before buying.
- **(price)** = AWS list price, Linux on-demand, from a public AWS price dataset
  (instances.vantage.sh, which republishes the AWS price list), fetched 2026-12-16.
  Monthly = hourly x 730 h. Excludes disk, data transfer and tax. Confirm on the
  AWS pricing page before purchase.

---

## 1. Decision

1. **Deploy on a CPU-only EC2 instance first: `m6i.xlarge` (4 vCPU, 16 GB RAM), about $140/month.**
   A smaller `m6i.large` (2 vCPU, 8 GB RAM, about $70/month) also works for a light demo.
2. **No GPU is required.** Search takes under 1 second on CPU (measured).
3. **If a GPU is used, it needs at least 2 GB VRAM (4 GB recommended).**
   On EC2 the smallest NVIDIA option is `g4dn.xlarge` (16 GB VRAM, about $384-423/month).
4. **Move to the GPU instance only if** the CPU becomes the bottleneck: many users at
   once, frequent re-embedding of the catalogue, or a larger embedding model.
5. **Gemini stays** for image description and chat replies. It runs on Google's
   servers, so it needs no GPU and no extra server memory.
6. **SigLIP2 (current embedding model) will be replaced by CLIP + EmbeddingGemma.**
   The three do not run together. This does not change the decision above.

| Scenario | GPU | VRAM | EC2 instance | Monthly (price) |
|---|---|---|---|---|
| **Recommended start:** CPU only | none | 0 | m6i.xlarge | ~$140 |
| Light demo, CPU only | none | 0 | m6i.large | ~$70 |
| Upgrade: GPU for speed | NVIDIA T4 | 16 GB (2 GB needed) | g4dn.xlarge | ~$384 |
| Only if the vision model runs in-house | NVIDIA L4 | 24 GB | g6.xlarge | ~$588 |

All monthly figures are us-east-1. Mumbai (ap-south-1) is about 5-10% higher.

---

## 2. Terms

- **GPU:** a graphics processor that runs AI models much faster than a CPU for some workloads.
- **VRAM:** the GPU's own memory. The model has to fit in it. RAM is the normal server memory.
- **Embedding model:** turns text or an image into a list of numbers so similar items can be found. This is what search uses.
- **Vision model:** looks at an image and describes it in words. Here that is Gemini.
- **vCPU:** one virtual CPU thread on EC2.

---

## 3. Components and what each needs

### 3.1 What runs on our server

| Component | Purpose | Memory (measured) | Needs GPU? |
|---|---|---|---|
| App (API + embedding model) | Serves the website and runs search | ~0.8 GB | No |
| Neo4j (graph database) | Stores rooms, furniture, colours, relations | ~0.85 GB | No |
| Qdrant (vector database) | Similarity search over ~2,300 vectors | ~0.15 GB | No |
| **Total today** | | **~1.8 GB** | **No** |

### 3.2 Models

| Model | Job | RAM on CPU | VRAM on GPU | Status |
|---|---|---|---|---|
| SigLIP2-base | Embeds images and text for search | ~0.8 GB (measured) | ~1-1.5 GB (estimate) | In use; to be replaced |
| CLIP ViT-B/32 | Same job, smaller | ~0.6 GB | ~0.3 GB | Replacement candidate |
| CLIP ViT-L/14 | Same job, higher quality | ~1.8 GB | ~0.9 GB | Replacement candidate |
| EmbeddingGemma | Embeds **text only**: image descriptions, OCR text, long queries | ~1.2 GB | ~0.6 GB | New; cannot read images, so CLIP is still needed |
| Gemini (`gemini-2.5-flash`) | Describes images; writes chat replies | none | none | In use (Google's servers) |
| Qwen2.5-VL 3B / 7B | Local alternative to Gemini | n/a | ~8 GB / ~16-20 GB (estimate) | Not used |

Sizes other than SigLIP2 are estimates.

### 3.3 Total after the CLIP + EmbeddingGemma swap (estimate)

| Setup | Total RAM | VRAM if on a GPU |
|---|---|---|
| Today: SigLIP2 | ~1.8 GB (measured) | ~1-1.5 GB |
| CLIP B/32 + EmbeddingGemma | ~2.5-3 GB | ~1 GB |
| CLIP L/14 + EmbeddingGemma | ~3.5-4 GB | ~1.5 GB |

Both fit an 8 GB machine and fit in 2 GB of VRAM, which is where the "2 GB VRAM minimum" comes from.

---

## 4. Option A: CPU only (recommended start)

### 4.1 Evidence

The app container was limited to fewer CPUs on the dev machine to imitate smaller
servers (measured; 24 results per search; averages of 5 runs):

| CPUs available | Text search | Image search | Image + text | 8 searches at once |
|---|---|---|---|---|
| 16 (no limit) | 0.75 s | 0.24 s | 0.41 s | 1.5 s total |
| 4 | 0.78 s | 0.28 s | 0.42 s | 2.0 s total |
| 2 | 0.86 s | 0.51 s | 0.72 s | 2.9 s total |

**Caveat:** an EC2 vCPU is a hyperthread and is usually slower than these local
cores. Expect somewhat worse numbers and re-measure on the real instance.

### 4.2 Instances and prices (price)

| Instance | vCPU / RAM | us-east-1 | ap-south-1 (Mumbai) |
|---|---|---|---|
| m6i.large | 2 / 8 GB | $0.096/h = ~$70/mo | $0.101/h = ~$74/mo |
| **m6i.xlarge (recommended)** | 4 / 16 GB | $0.192/h = ~$140/mo | $0.202/h = ~$147/mo |
| m6i.xlarge, 1-year Savings Plan | 4 / 16 GB | $0.127/h = ~$93/mo | $0.133/h = ~$97/mo |
| c6i.xlarge | 4 / 8 GB | $0.170/h = ~$124/mo | $0.170/h = ~$124/mo |
| t3.large (light demo only) | 2 / 8 GB | $0.083/h = ~$61/mo | $0.090/h = ~$65/mo |

`t3` instances are burstable: they slow down when their CPU credits run out, so
do not use them for steady traffic.

### 4.3 What this option means

- About **$310/month cheaper** than the GPU instance (m6i.large vs g4dn.xlarge).
- A single search is not meaningfully slower. A GPU mainly speeds up re-embedding
  and many simultaneous users.
- **Indexing does not have to run on the server.** Embed images on the dev
  machine (its GPU can help) and describe them with Gemini, then deploy the
  finished Qdrant and Neo4j data.

---

## 5. Option B: GPU (upgrade path)

### 5.1 Requirement

**Minimum 2 GB VRAM, 4 GB recommended.** The embedding models use ~1-1.5 GB, so
2 GB covers them with headroom. The dev machine's 4 GB T1200 meets this.
2 GB is **not** enough for a local vision model (section 6).

### 5.2 EC2 choice (price)

EC2 has no 2 GB GPU. The smallest NVIDIA instance is **g4dn.xlarge**: one T4 GPU
with 16 GB VRAM, 4 vCPU, 16 GB RAM. It meets the requirement with a wide margin.

| Instance | vCPU / RAM / GPU | us-east-1 | ap-south-1 (Mumbai) |
|---|---|---|---|
| **g4dn.xlarge** | 4 / 16 GB / T4 16 GB | $0.526/h = ~$384/mo | $0.579/h = ~$423/mo |
| g4dn.xlarge, 1-year Savings Plan | same | $0.331/h = ~$242/mo | $0.400/h = ~$292/mo |
| g4dn.xlarge, spot | same | ~$0.280/h = ~$204/mo | ~$0.424/h = ~$309/mo |
| g4dn.2xlarge | 8 / 32 GB / T4 16 GB | $0.752/h = ~$549/mo | $0.828/h = ~$604/mo |

Spot instances can be interrupted (10-15% in the dataset). Use them only for the
one-off indexing job, not for serving. Do not use `g4ad` (AMD GPU): the plan
assumes NVIDIA CUDA.

### 5.3 What the GPU speeds up (estimate, not measured)

- Re-embedding the whole catalogue: ~10-20 min on CPU, likely a few minutes on GPU.
- Many users searching at once.
- A single search gets only a modest gain: ~0.9 s today, and much of that is
  database and graph lookups, not the model.

### 5.4 Work needed to actually use the GPU

The app image installs the **CPU build** of PyTorch today, so a GPU is ignored
until these are done:

1. NVIDIA driver and NVIDIA Container Toolkit on the host (already on the dev machine).
2. `docker-compose.yml`: reserve the GPU for the `app` service
   (`deploy.resources.reservations.devices`, driver `nvidia`, capability `gpu`).
3. `Dockerfile`: install the CUDA build of PyTorch.
4. Load the embedding models in fp16 and move inputs to `cuda`.

---

## 6. Local vision model instead of Gemini (not planned)

Recorded so the decision is traceable. A local vision model is the only workload
in this project that really needs a big GPU: **16 GB VRAM minimum, 24 GB
recommended**, for example EC2 g6.xlarge (L4, 24 GB, ~$588/mo us-east-1) (price).

Tested on the 4 GB T1200 (measured):

| Test | Result |
|---|---|
| Qwen2.5-VL 3B | 44-158 s per image; about 40% of the model ran on CPU because it did not fit. About 20 hours for the catalogue. Not viable. |
| Granite 3.2 Vision 2B | Fits on GPU, but one image becomes ~7,400 tokens and exceeds a 2.5k context. Needs an 8k context; not tested further. |

Gemini behaviour (measured): one call ~6 s. At 6-12 parallel calls it returned
"503 high demand" errors and got slower; 3 parallel calls worked.

---

## 7. EC2 deployment configuration

Applies to either option unless stated.

| Item | Setting |
|---|---|
| OS | Ubuntu 24.04. GPU option also needs the NVIDIA driver (or an AWS Deep Learning Base GPU AMI). |
| Disk | EBS gp3, 50-100 GB. Data is ~0.5 GB, models ~3 GB, Docker images several GB. **Keep all data on EBS**: any local instance disk is wiped on stop. |
| Runtime | Docker + Docker Compose. GPU option also needs the NVIDIA Container Toolkit. |
| Start | `docker compose up -d` (app, neo4j, qdrant). The `ollama` profile is not needed. |
| Public ports | 443 (and 80 to redirect). SSH (22) from your IP only. |
| Private ports | 8000, 7474, 7687, 6333. The compose file already binds them to 127.0.0.1. |
| HTTPS | Reverse proxy (Caddy or nginx + Let's Encrypt) on the instance, or an ALB with a certificate. |
| Address | Elastic IP + DNS name. |
| Secrets | `GEMINI_API_KEY` in AWS SSM Parameter Store or Secrets Manager, not in git. Change the demo Neo4j password (`furniture-demo-password`). |
| Backups | Daily EBS snapshots of the volume holding `neo4j_data`, `qdrant_data`, `catalog_data`. |
| Rate limiting | At the proxy. Each uncached image search can trigger a Gemini call. |
| Switch | `GEMINI_ENABLED=true` turns on Gemini replies, image understanding and batch description. Off by default. |
| GPU quota | GPU option only. New AWS accounts often have 0 vCPU quota for G instances: check "Running On-Demand G and VT instances" in Service Quotas and request 4+ vCPU first. |
| Cost saving | For a demo, stop the instance when idle; a stopped instance costs only its disk. |

---

## 8. Plan

1. **Finish the Gemini image descriptions.** About 1,080 of 1,189 images are still
   undescribed, which limits colour and category accuracy today. Roughly 1-2 hours
   and a few dollars (estimate; check Gemini pricing). Run at concurrency 3 and
   do not rebuild the `app` container while it runs, because that kills the job.

   ```bash
   GEMINI_ENABLED=true python -m app.enrich_catalogs --concurrency 3 --retry-failed
   ```
2. **Compare before switching models.** Run SigLIP2 and CLIP + EmbeddingGemma on
   20-30 real queries and measure Recall@10 (how many expected results appear in
   the top 10). Switch only if the new pair is at least as good. CLIP may be a
   little weaker than SigLIP2 on image similarity; EmbeddingGemma is the likelier gain.
3. **If switching:**
   - create new Qdrant collections (vector sizes differ) and re-embed everything;
   - delete the SigLIP2 collection and its ~2.6 GB cache;
   - update the code that uses the SigLIP encoder (category labels at ingest, text
     chunking, the image + text blend);
   - add `sentence-transformers` for EmbeddingGemma.
4. **Deploy** on m6i.xlarge per section 7, and measure search time on that instance.
5. **Upgrade to g4dn.xlarge** only if measurements show the CPU is the bottleneck.

### When the VRAM need changes

| Trigger | VRAM |
|---|---|
| Embedding models only (the plan above) | 2 GB minimum, 4 GB recommended |
| Much larger embedding model (OpenCLIP ViT-H, SigLIP2 so400m) | 8 GB |
| Many concurrent users | The models still fit in 2-4 GB; a bigger card only adds throughput |
| Stop using Gemini, run vision in-house | 24 GB (16 GB minimum) |

---

## 9. Risks and open items

- **No retrieval benchmark yet.** The model swap is not proven better; CLIP may
  score below SigLIP2 on image similarity.
- **EC2 speed is unverified.** The CPU numbers come from a faster local machine.
- **CLIP and EmbeddingGemma sizes are estimates** from model cards.
- **Gemma licence:** confirm that EmbeddingGemma's terms allow commercial use.
- **Gemini cost and limits:** confirm current pricing; keep parallel calls at 3.
- **Prices change:** re-check the AWS pricing page before purchase.
