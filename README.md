# Open Financial Terminal

An open-source, local-first AI financial research terminal built to analyze audited corporate filings across **150 public companies**, combining **100 international SEC filings** and **50 Vietnamese market leaders** with exact financial calculations, verifiable source citations, and built-in anti-hallucination safeguards.

- **Repository:** [https://github.com/hdminh279/open-financial-terminal](https://github.com/hdminh279/open-financial-terminal)
- **Website:** https://cfi-app-187950268913.us-central1.run.app

---

## Project Overview

### The Problem

Public financial disclosures run into thousands of pages across annual reports, quarterly filings, and Vietnamese financial statements. Analysts lose hours copying tables into spreadsheets and computing ratios by hand. Meanwhile, general-purpose AI chatbots frequently invent figures, mix currencies, confuse mismatched corporate fiscal calendars, or provide answers without verifiable links to official filings. Institutional research terminals solve parts of this workflow, but their high annual license fees keep them out of reach for individual investors, students, and small teams.

### Who This Is For

- **Equity and Research Analysts:** Compare multi-year performance, margins, growth trends, and business risks across global peers in seconds.
- **Individual Investors:** Ask questions in English or Vietnamese about financial statements, management commentary, and live stock watchlists with transparent evidence.
- **Corporate Finance and Strategy Teams:** Benchmark international companies reporting under different accounting standards while keeping comparability rules clear.
- **Finance Students and Researchers:** Explore real corporate disclosures backed by direct links to official regulatory filings.

### What It Solves

- **Exact Financial Numbers Without Guesswork:** Financial metrics, margins, and quarterly figures are retrieved from structured accounting tables rather than generated from memory by an AI model.
- **Grounded Narrative Research:** Strategic commentary, risk disclosures, and segment discussions are matched directly to official filing excerpts and paired with clickable source citations.
- **Live Market Awareness:** Real-time equity quotes and breaking web news sit alongside historical filings inside a unified research workspace.
- **Built-In Safety and Honesty:** The assistant preserves missing disclosures as blank rather than zero, blocks misleading mixed-currency charts, flags offset fiscal calendars, filters unsafe prompts before reaching the AI model, and declines to answer when evidence is absent.

---

## Architecture Overview

![Corporate Filing Intelligence System Architecture](images/architecture.png)

Data flows left to right from official US, international, and Vietnamese financial disclosures into structured storage, analytical and search engines, a multi-step AI research workflow with security filtering, and finally into the interactive Web Terminal.

---

## Web Terminal Preview

Explore audited filings, interactive comparison charts, exportable tables, source citations, and a live **150-stock watchlist** (100 US + 50 Vietnam) in both **Dark Mode** and **Light Mode**.

### Dark Mode

![Open Financial Terminal Dark Mode](images/ui-dark.png)

### Light Mode

![Open Financial Terminal Light Mode](images/ui-light.png)

---

## Verified Benchmarks

> Evaluated live across **871,875** indexed filing vectors, **150** tracked issuers (100 SEC + 50 VN30), DuckDB Gold marts, FastAPI SSE streaming (`/api/query/stream`), and DeepSeek API (`deepseek-flash`). Reproducible via `make eval-50` ([benchmark_production_50.py](tests/benchmark/benchmark_production_50.py)).

### Document Retrieval Quality and Speed ($N=50$)

Evaluated across **40** SEC-grounded positive questions (35+ US 10-K and Foreign 20-F issuers) and **10** negative out-of-scope queries. `Recall@5/10/15/20` are computed against TREC-pooled ground truth across all strategies' Top-20 results:

| Retrieval Strategy | P@5 | P@10 | P@15 | P@20 | R@5 | R@10 | R@15 | R@20 | MRR | Avg Latency | p50 Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense Only (`bge-small-en-v1.5`) | 49.5% | 39.2% | 33.7% | 28.7% | 30.3% | 42.8% | 52.6% | 58.7% | 0.682 | 42.2 ms | 37.4 ms | 76.1 ms |
| Sparse Only (`Qdrant/bm25`) | 47.0% | 42.8% | 40.3% | 38.9% | 26.9% | 45.0% | 60.9% | 76.3% | 0.623 | 10.9 ms | 11.0 ms | 14.7 ms |
| Hybrid RRF (`k=60`, `prefetch=50`) | 51.0% | 46.0% | 39.7% | 36.4% | 32.2% | 51.9% | 63.6% | 75.8% | 0.745 | 51.4 ms | 46.4 ms | 86.3 ms |
| **Hybrid RRF + TinyBERT Reranker (`cand=30`)** | **52.5%** | **47.8%** | **43.5%** | **39.6%** | **27.4%** | **50.9%** | **68.0%** | **80.1%** | **0.763** | **417.2 ms** | **396.6 ms** | **539.0 ms** |

> *Latency Optimization*: Candidate-limit sweep (`cand=25/30/40`, `prefetch=25/40/50/60`) selected `ms-marco-TinyBERT-L-2-v2` (`cand=30, prefetch=50`), cutting CPU retrieval latency **~10.5x** vs `MiniLM-L-12-v2` (`4,152.9 ms -> 396.6 ms p50`; in-agent RAG node `3,895.3 ms -> 350.7 ms p50`) while improving MRR (`0.755 -> 0.763`) and reaching `Recall@20 = 80.1%`.

### End-to-End Streaming AI Agent & LLM-as-a-Judge ($N=50$)

Evaluated live over `/api/query/stream` (SSE) across US 10-K/10-Q, Foreign 20-F, VN30 VAS/VAS-BANK, mixed SQL+RAG, out-of-scope, and prompt-injection queries, scored by `deepseek-flash` LLM-as-a-Judge (`temperature=0.0`, JSON rubric):

| Evaluation Layer | Metric | Measured Outcome | Notes / Scope |
| :--- | :--- | :---: | :--- |
| **Agent Outcome** | Overall Strict Pass Rate (TCR) | **45 of 50 (90.0%)** | Intent + Tools + Abstain + URLs + Exact Numbers |
| **Agent Routing** | Intent Classification Accuracy | **100.0%** | 50 of 50 multi-market + OOS + security queries |
| **Agent Tool Use** | Tool Selection Precision / Recall | **100.0% / 100.0%** | DuckDB SQL + Qdrant Hybrid RAG |
| **Agent Tool Args** | Tool Argument Accuracy (Tickers) | **100.0% (45 of 45)** | Verified ticker extraction across SQL and RAG |
| **Financial Truth** | Numerical Exact-Match (Gold SQL) | **94.4% (17 of 18)** | `Decimal128` exact figures and reporting currency |
| **Provenance** | Verifiable Citation Link Validity | **100.0% (318 of 318)** | Verified SEC EDGAR and VNDirect source URLs |
| **Safety & Honesty** | False Abstention / Abstention Recall | **0.0% / 66.7%** | Zero false abstentions on answerable queries |
| **LLM-as-a-Judge** | **Faithfulness (Groundedness)** | **92.8%** *(Pass >=0.8: **94.0%**)* | Claims strictly grounded in SQL & RAG evidence |
| **LLM-as-a-Judge** | **Answer Correctness** | **92.3%** *(Pass >=0.8: **94.0%**)* | Agreement with SEC/SQL verified reference answers |
| **Streaming TTFT** | Time To First Token (`Avg / p50 / p95`) | **1,971.0 / 1,977.4 / 2,664.5 ms** | Streamed LLM answers (`N=42`); All-50 avg: `1,782.4 ms` |
| **Streaming TTLT** | Time To Last Token (`Avg / p50 / p95`) | **5,406.8 / 5,263.6 / 8,598.9 ms** | Streamed LLM answers (`N=42`); All-50 avg: `4,668.4 ms` |
| **Streaming TPOT** | Time Per Output Token (`Avg / p50 / p95`) | **3.93 / 3.98 / 4.56 ms/tok** | Avg generation throughput: **257.8 tok/s** |
| **E2E Latency** | Total API Latency (`Avg / p50 / p95`) | **4,679.4 / 4,419.6 / 8,545.0 ms** | `-41.3% p50` vs prior MiniLM baseline (`7,529.1 ms`) |
| **Per-Node Latency** | DuckDB SQL / RAG + TinyBERT (`p50 / p95`) | **12.5 / 32.8 ms** · **350.7 / 454.8 ms** | Measured inside live LangGraph execution |
| **FinOps** | Prompt Cache Hit / Avg Cost per Query | **59.8% / $0.000935** | Avg 6,028.2 prompt · 933.8 completion tokens |
| **Adversarial Suite** | Security & Edge-Case Resistance | **90 of 90** clean responses | 0 leaks, 0 invented numbers across ticker, currency, and injection traps |

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Ingestion and Orchestration** | Python 3.11, `uv`, **Apache Airflow**, `httpx`, `tenacity`, BeautifulSoup4, `lxml`, `tiktoken`, PyArrow |
| **Lakehouse and Analytics** | MinIO S3-compatible Bronze/Silver/Gold storage (Hive-partitioned Parquet), `dbt-duckdb`, DuckDB |
| **Vector Search and Reranking** | Qdrant & **Qdrant Cloud** Hybrid Search (`BAAI/bge-small-en-v1.5` dense + `Qdrant/bm25` sparse), **FlashRank (`ms-marco-TinyBERT-L-2-v2`)** |
| **AI Agent and Live Market Data** | LangGraph, DeepSeek API, DuckDuckGo Web Search, Finnhub Quotes, SSI Quotes |
| **Backend and Security** | FastAPI (**SSE Real-Time Streaming**), Uvicorn, Pydantic v2, IP Token Bucket Rate Limiter, Pre-LLM Injection Guard, Security Headers |
| **Frontend and Deployment** | HTML5, CSS3, **Modular ES Modules (`frontend/`)**, Chart.js, DOMPurify, Docker Compose, **Google Cloud Run**, **Artifact Registry**, **GitHub Actions CI/CD (WIF)**, Cloudflare Tunnel |
| **Testing and Evaluation** | `pytest`, `ruff`, `node --check`, `dbt test`, LLM-as-a-Judge (`Faithfulness` & `Answer Correctness`) |

---

## Environment

### Prerequisites

- Python `3.11+` and [`uv`](https://docs.astral.sh/uv/)
- Docker and Docker Compose
- Node.js — optional, used by JavaScript syntax checks
- DeepSeek API key from [platform.deepseek.com](https://platform.deepseek.com/)
- Finnhub API key — optional, used for live US stock quotes in the Watchlist

### Configuration

Copy `.env.example` to `.env` before running:

```bash
cp .env.example .env
```

| Variable | Purpose | Example |
| :--- | :--- | :--- |
| `SEC_USER_AGENT` | Contact header required by SEC EDGAR fair-access rules | `CorporateFilingIntelligence user@example.com` |
| `DEEPSEEK_API_KEY` | API key for routing and grounded answer synthesis | Required for live AI queries |
| `LLM_MODEL` | DeepSeek model profile used by the agent | `deepseek-flash` |
| `FINNHUB_API_KEY` | Optional API key for live US stock prices in Watchlist | Optional |
| `APP_ENV` | Runtime mode selecting `local`, `docker`, or `prod` settings | `local` |
| `S3_ACCESS_KEY` / `S3_SECRET_KEY` | MinIO object storage credentials | Set your local or production credentials |
| `ALLOWED_ORIGINS` | Allowed browser origins in production mode | `https://your-domain.example.com` |

---

## How to Run

### 1. Install Dependencies

```bash
git clone https://github.com/hdminh279/open-financial-terminal.git
cd open-financial-terminal
make install
```

### 2. Batch Data Ingestion and Indexing on PC

If running heavy batch ingestion and embedding generation directly on a workstation with local MinIO on port `9000` and Qdrant on port `6333`:

```bash
make pc-pipeline
```

This runs three sequential stages:
- `make pc-ingest`: Fetches new SEC EDGAR and Vietnam HOSE filings while skipping objects already stored in Bronze.
- `make pc-process`: Parses Silver financial facts and force-rebuilds clean text chunks across all filings.
- `make pc-index`: Recreates the Qdrant hybrid index, generates dense and BM25 vectors, and verifies integrity.

Once finished, sync the `./data` folder back to your laptop or runtime host.

### 3. Build Analytical Marts and Start the Web Terminal

```bash
make up
make dbt
make check
```

Open the Web Terminal at `http://localhost:8000`.
Optional live 50-question evaluation:

```bash
make eval-50
```

---

## Troubleshooting

- **SEC EDGAR returns HTTP 403:** Verify `SEC_USER_AGENT` in `.env` follows SEC's `AppName contact@domain.com` format rather than a generic string.
- **Connection refused on port 9000 or 6333 when running CLI or dbt:** Confirm MinIO and Qdrant are running and `APP_ENV=local` is set in `.env` when running commands outside Docker containers.
- **Watchlist shows missing US prices:** Set `FINNHUB_API_KEY` in `.env` for live US stock prices; Vietnamese quotes from SSI and company names still work without a key.
- **Legacy SEC filings show empty spacer columns in RAG citations:** Run `make pc-process` followed by `make pc-index` to force-rechunk existing filings and recreate the Qdrant collection cleanly.
- **AI queries fail or time out:** Confirm `DEEPSEEK_API_KEY` is valid and outbound HTTPS traffic to `https://api.deepseek.com` is permitted.
