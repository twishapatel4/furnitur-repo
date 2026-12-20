# Furniture Search Assistant: Estimated Monthly Running Cost

All figures are in USD, before taxes. They are estimates for planning, not a quote.

## 1. What you are paying for

| Part | What it does | Cost model |
|---|---|---|
| Server | Hosts the website, the search engine and the catalogue data | Fixed monthly fee |
| Gemini AI (Google) | Looks at photos that users upload so the search understands the furniture, colour and style. It can also write chat replies. | Pay per use |

Search itself runs on your server and has no per-search fee. Typed text searches cost nothing in AI fees.

## 2. Server specification

| Item | Specification |
|---|---|
| Memory (RAM) | 2 GB |
| Processor | 2 vCPU |
| Storage | 30 GB SSD |
| GPU | Not needed |
| Operating system | Linux |
| Expected use | Internal team, up to 4 searches at the same time |

30 GB holds roughly 400-500 catalogue PDFs. Catalogue size is the main thing that grows over time, and it affects storage only, not memory.

## 3. Fixed monthly cost

| Item | Monthly |
|---|---|
| Server (2 GB RAM, 30 GB SSD) | ~$12-18 |
| Public IP address | $0-4 |
| Backups | $1-3 |
| Domain name (optional) | ~$1 |
| Security certificate (HTTPS) | $0 |
| Search database | $0 (runs on the same server) |
| **Total fixed** | **~$14-26** |

## 4. AI (Gemini) cost per search

| Search type | AI cost per search |
|---|---:|
| Text search | $0 |
| Furniture photo search | ~$0.0009 |
| Room photo search | ~$0.0028 |
| Optional AI-written chat reply (added to any search) | ~$0.0015 |

Notes:
- Without AI-written replies, the assistant shows the matching products with standard text. This is the default and costs nothing extra.
- Each uploaded photo is analysed once. Browsing more results for the same photo costs nothing.

## 5. Estimated monthly total

Assumes a typical mix of 70% text searches, 15% furniture photo searches and 15% room photo searches. Your actual mix may differ.

| Searches per month | Without AI replies | With AI replies |
|---:|---:|---:|
| 1,000 | ~$15-27 | ~$16-28 |
| 5,000 | ~$17-29 | ~$24-36 |
| 10,000 | ~$20-32 | ~$35-47 |
| 50,000 | ~$42-54 | ~$117-129 |
| 100,000 | ~$70-82 | ~$220-232 |

**Suggested starting budget: about $20-30 per month** for up to 5,000 searches without AI replies.

## 6. One-time cost to add a catalogue PDF

| Item | Cost |
|---|---|
| Searchable index of the PDF's images (visual similarity search) | $0 |
| **Optional:** AI understanding of each image | ~$0.15-0.50 per PDF |

The range is based on an 85-page PDF with about 170 images. Cost depends on how many images a PDF contains. This is paid once per PDF.

**What the optional AI understanding adds**

The visual index lets the search find images that look alike. It does not know what an image shows. With the optional step, the AI reads each image once and records what it is, its colour, style, material and room type.

| | Without it | With it |
|---|---|---|
| Searching "green velvet sofa" | Returns visually similar items, which may include a green chair or a beige sofa | Returns only sofas that are green, ranked by how closely they match |
| Filtering by category and colour | Not reliable | Exact |
| Style, material and room preferences | Not used | Used to rank results higher |
| Cost | $0 | ~$0.15-0.50 per PDF, once |

It is safe to skip for a first trial. You can run it later, and only for PDFs that have not been described yet.

## 7. How costs grow

- **More PDFs:** more storage is needed. Extra storage is about $0.08-0.10 per GB per month, so 50 GB more is roughly $4-5.
- **More searches:** the AI cost grows in proportion to photo searches. Text searches stay free.
- **Heavier use or a much larger catalogue:** the server may need a 4 GB plan, which is roughly $10-15 more per month.

## 8. Assumptions and exclusions

- AI prices are Google's published rates ($0.30 per million input tokens, $2.50 per million output tokens). Google can change them. Source: https://ai.google.dev/gemini-api/docs/pricing
- AI costs per search come from test measurements on a small sample, priced at Google's published rates. Real usage can differ, for example when a request is retried or an image is large.
- The AI-written reply cost is an estimate, not a measurement.
- The 2 GB server size is the target configuration. A load test with your real catalogue and users should confirm it before go-live.
- Server prices vary by provider and region.
- Not included: taxes, development and support time, and any cost for your own network or office systems.
- A monthly spending limit can be set on the AI account to cap the pay-per-use portion.
