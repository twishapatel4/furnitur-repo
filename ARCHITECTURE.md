# Furniture Finder: Project Overview and Architecture

## What this project does

A user describes furniture they want, such as **“show me 10 sofas,”** or uploads a reference image. The app searches furniture catalogue PDFs and returns matching images with links to the original PDF pages. A chatbot then summarizes the retrieved matches. This is a working **catalogue search demo**: its results are catalogue pages or extracted images, not yet verified individual product listings.

The current demo runs locally at **http://127.0.0.1:8000**. Five PDFs have been indexed: **270 pages, 523 extracted images and 1,510 search records**. Uploading the grey sofa image from `JFUNHOME 5Floor.pdf` retrieves its image on page 6 first.

## One flow diagram: data to answer

```mermaid
flowchart LR
    subgraph Indexing[1. Prepare the catalogues]
        PDF["5 catalogue PDFs"] --> EX["PyMuPDF<br/>Extract page images, placed images and text"]
        EX --> OCR["RapidOCR + ONNX Runtime<br/>Read text printed in scanned pages"]
        EX --> MEDIA["Local files<br/>Original PDFs and image previews"]
        OCR --> CHUNKS["Text chunks"]
        EX --> PICTURES["Page and extracted images"]
        EX --> N["Neo4j<br/>Catalogue → page → image<br/>Text and source links"]
    end

    subgraph Search[2. Find matches]
        USER["User<br/>Text query + optional uploaded image"] --> API["FastAPI web app<br/>Parse request and basic filters"]
        API --> MODEL["SigLIP 2<br/>Text and image embedding model"]
        CHUNKS --> MODEL
        PICTURES --> MODEL
        MODEL --> Q["Qdrant<br/>Text and image vectors<br/>Similarity search"]
        Q --> CAND["Candidate pages and images"]
        CAND --> N
        N --> RESULTS["Ranked cards<br/>Preview + source PDF page"]
        MEDIA --> RESULTS
    end

    subgraph Reply[3. Explain results]
        RESULTS --> GEM["Gemini 2.5 Flash<br/>Grounded short reply"]
        GEM --> UI["Browser<br/>Answer + result cards"]
        RESULTS --> UI
    end
```

**RAG** means *retrieval-augmented generation*: retrieve evidence from the catalogues first, then let the language model describe only those results. Gemini does not search the PDFs itself or supply product facts. If Gemini is unavailable, the app returns a fixed summary with the same search results.

## What runs where

| Component | Technology / model | Job in this demo |
| --- | --- | --- |
| Web UI and API | FastAPI + Python | Accept text and image uploads; return result cards and a chat reply. |
| PDF extraction | PyMuPDF | Render every page and extract embedded text and placed images. |
| OCR | RapidOCR with ONNX Runtime | Read text from pages whose text is part of an image. |
| Text and image embeddings | `google/siglip2-base-patch16-224` through Hugging Face Transformers | Convert queries, text chunks and images into vectors. The same model supports both text and image inputs. It also estimates broad image categories, such as “sofa.” |
| Vector database | Qdrant | Search the indexed vectors for visually or semantically similar content. This does the main similarity matching. |
| Graph database | Neo4j | Store catalogue, page and extracted-image relationships and fetch source details for Qdrant hits. The separate fictional sample catalogue also has category, style, colour and material links. |
| Answer model | Gemini 2.5 Flash | Write a brief answer using retrieved source records. A template is the fallback. |
| File storage | Local `sample data/` and `catalog_data/` folders | Keep the original PDFs and generated previews; the databases store records and vectors, not the PDF files themselves. |
| Deployment | Docker Compose | Run the app, Neo4j and Qdrant on the same machine with persistent database volumes. |

**Currently optional:** Ollama with `qwen3:4b` can replace Gemini for local replies, but its container is not part of the default startup. Onton has a text-search adapter in the code; **the running demo uses local SigLIP 2 + Qdrant search, not Onton**. PostgreSQL, Grounding DINO, SAM 2, Next.js and NestJS are not running in this demo.

## What happens for each request

1. **Before users search:** the importer reads each PDF, renders its pages, extracts placed images, runs OCR and splits text into small chunks. SigLIP 2 embeds pages, images and text. Qdrant stores their vectors; Neo4j stores their catalogue and page links.
2. **Text query:** FastAPI parses simple terms such as category, colour, style, requested count and budget. SigLIP 2 embeds the query. Qdrant searches image and text vectors; the app removes weak text-only matches, applies a small inferred-category adjustment and fetches source details from Neo4j.
3. **Image query:** the user uploads a saved reference image. SigLIP 2 embeds it and Qdrant searches image vectors. If text accompanies the image, the current search vector combines **65% image and 35% text**. This finds similar catalogue imagery; it does not identify an exact product automatically.
4. **Answer:** FastAPI returns image cards with a source PDF and page number. Gemini receives only the retrieved facts and writes a short reply. Prices, stock, dimensions and materials are left unknown when the PDFs do not provide verified values.

## Is Neo4j actually helping?

**Yes, for provenance:** Qdrant finds similar vectors; Neo4j resolves those matches to catalogue pages and images so the UI can show a real source. The active PDF search is **not** using Neo4j to reason about which furniture pieces match each other, and Neo4j does not improve visual similarity scores. The main client search requirement can also be built with PostgreSQL and pgvector alone. Neo4j becomes more valuable if we add item-to-room, item-to-item and compatible-set relationships.

## Database decision: keep the client system small

**The running demo has two databases, Qdrant and Neo4j. PostgreSQL is not running.** The FastAPI container and local PDF/image folders are not databases. We should not add PostgreSQL alongside both existing databases as a permanent third service.

| Option | Databases | Assessment |
| --- | --- | --- |
| Current demo | Qdrant + Neo4j | Already working. Qdrant performs similarity search; Neo4j supplies page provenance. Keep it stable for the demonstration. |
| Recommended client MVP | **PostgreSQL + pgvector only** | One database can hold verified products, catalogue/page relationships, filters and the current 1,510 vectors. This is the simplest target for the present catalogue size. Keep original PDFs and images in file or object storage. |
| If vector volume or search needs grow | PostgreSQL + Qdrant | PostgreSQL remains the product source of truth; Qdrant specializes in vector retrieval. This is a two-database upgrade, not the starting requirement. |
| Neo4j as an extra service | PostgreSQL + Qdrant + Neo4j | Justified only if we demonstrate a real need for complex, maintained product/room relationship queries. The current client requirements do not establish that need. |

The one-database move is a **migration**, not a configuration toggle: copy catalogue/page records and vectors into PostgreSQL, change ingestion and search code, compare results against the current demo, and only then stop Neo4j and Qdrant. No running data or database volume has been removed.

## What the client can see now, and what remains

| Client need | Current status | Needed for a client-ready version |
| --- | --- | --- |
| “Show me 10 sofas” | Returns 10 sofa-labelled catalogue images/pages. | Identify and deduplicate actual products; evaluate ranking quality. |
| “Find furniture like this Pinterest image” | Works when the user saves and uploads the image. | Add Pinterest URL ingestion if the client requires direct links, subject to access and usage rules. |
| Find one sofa inside a full room photo | Can match the whole room image or a placed PDF image. | Detect and crop each furniture object, then index each object separately; Grounding DINO and SAM 2 are candidate tools. |
| Filter by price, stock or dimensions | Not available for the PDF records; budget searches return no matches. | Obtain verified product data and map each product to its catalogue image/page. A relational store such as PostgreSQL is a possible source of truth. |
| Recommend a matching sofa and table | Not implemented. | Add verified product attributes and relationship rules; use Neo4j if room sets and compatibility links justify it. |
| Natural follow-up conversation | Single request and grounded reply only. | Add session history and query planning. |

**Decision for the next phase:** first turn page/image matches into individual product records, including crops from room scenes and verified attributes. Then measure search quality on client-approved example queries. The current demo proves that the catalogue ingestion, visual retrieval, source linking and grounded reply pipeline works; it does not yet prove reliable product-level recommendations.

## Open and inspect the demo

| Service | Local address |
| --- | --- |
| App | `http://127.0.0.1:8000` |
| API documentation | `http://127.0.0.1:8000/docs` |
| Neo4j Browser | `http://127.0.0.1:7474` |
| Qdrant dashboard | `http://127.0.0.1:6333/dashboard` |

For Neo4j Browser, use `bolt://localhost:7687`, username `neo4j` and password `furniture-demo-password`. See [README.md](README.md) for startup, import commands and configuration.

The original design discussion is in the [shared planning chat](https://chatgpt.com/share/6b2245a2-f930-83e8-846b-45724fd1cd3b).
