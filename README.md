# BitFest 2025 - Hackathon Solutions + Complete Learning Guide

> **My first hackathon.** This repo is both a competition submission and a personal learning archive.  
> Goal: Go from zero to hackathon-competitive in 6 months.

---

## Table of Contents

- [What This Project Does](#what-this-project-does)
- [Challenge 1 — Banglish-to-Bengali Transliteration](#challenge-1--banglish-to-bengali-transliteration)
- [Challenge 2 — Mofa's Kitchen Buddy](#challenge-2--mofas-kitchen-buddy)
- [Full API Reference](#full-api-reference)
- [Project Structure](#project-structure)
- [How to Run Everything](#how-to-run-everything)
- [Concepts I Learned (With Resources)](#concepts-i-learned-with-resources)
  - [FastAPI — From Zero to Hero](#1-fastapi--from-zero-to-hero)
  - [PostgreSQL — Database Fundamentals](#2-postgresql--database-fundamentals)
  - [SQLAlchemy ORM — Python + Database](#3-sqlalchemy-orm--python--database)
  - [Docker — Containerization](#4-docker--containerization)
  - [LLMs, RAG & Vector Databases](#5-llms-rag--vector-databases)
  - [Machine Learning / NLP for Seq2Seq](#6-machine-learning--nlp-for-seq2seq)
  - [Git & GitHub for Hackathons](#7-git--github-for-hackathons)
  - [API Design & REST Principles](#8-api-design--rest-principles)
  - [Testing Python APIs](#9-testing-python-apis)
  - [Pydantic — Data Validation](#10-pydantic--data-validation)
- [6-Month Hackathon Roadmap](#6-month-hackathon-roadmap)
- [Hackathon Playbook — Lessons & Strategy](#hackathon-playbook--lessons--strategy)
- [Environment Variables](#environment-variables)

---

## What This Project Does

Two challenges from the BitFest 2025 Hackathon Preliminary Round:

| Challenge | What It Does | Key Tech |
|-----------|-------------|----------|
| **Challenge 1** | Converts "ami tomake bhalobashi" → "আমি তোমাকে ভালোবাসি" | mT5, HuggingFace, PyTorch |
| **Challenge 2** | AI kitchen assistant — manages ingredients, parses recipe files, recommends dishes via chat | FastAPI, PostgreSQL, ChromaDB, Groq LLM |

---

## Challenge 1 — Banglish-to-Bengali Transliteration

📁 **Location:** `Challenge1/`

### What I Built
A sequence-to-sequence neural network that transliterates romanized Bengali (Banglish) into native Bengali script using Google's mT5-small model fine-tuned on transliteration pairs.

### Architecture
```
User Input (Banglish)  →  Tokenizer  →  mT5 Encoder  →  mT5 Decoder  →  Bengali Output
"ami bhalobashi"           SentencePiece    Attention        Beam Search    "আমি ভালোবাসি"
```

### Key Details
- **Base Model:** [google/mt5-small](https://huggingface.co/google/mt5-small) — 300M params, multilingual
- **Dataset:** [SKNahin/bengali-transliteration-data](https://huggingface.co/datasets/SKNahin/bengali-transliteration-data)
- **Training:** Kaggle T4 GPU, 5 epochs, FP16 mixed precision
- **Inference:** FastAPI server at port 8001

### Quick Usage
```bash
# After training on Kaggle, download model to Challenge1/model/
cd Challenge1
pip install -r requirements.txt
uvicorn app.main:app --port 8001 --reload
# Open http://localhost:8001/docs
```

```bash
curl -X POST http://localhost:8001/transliterate \
  -H "Content-Type: application/json" \
  -d '{"text": "ami tomake bhalobashi"}'
# → {"input": "ami tomake bhalobashi", "output": "আমি তোমাকে ভালোবাসি"}
```

---

## Challenge 2 — Mofa's Kitchen Buddy

📁 **Location:** `Challenge2/`

### What I Built
A full backend system that:
1. **Manages kitchen ingredients** — CRUD operations with quantities and expiry tracking
2. **Stores & parses recipes** — from text input or `my_fav_recipes.txt` file
3. **Semantic search** — find recipes using natural language via vector embeddings
4. **AI Chat** — LLM-powered chatbot recommends recipes based on what's in your kitchen

### Architecture
```
┌──────────────┐     ┌──────────────┐     ┌─────────────────┐
│   FastAPI     │────▶│  PostgreSQL  │     │    ChromaDB     │
│   (REST API)  │     │  (Data Store)│     │  (Vector Store) │
└──────┬───────┘     └──────────────┘     └────────┬────────┘
       │                                           │
       │         ┌──────────────────┐              │
       └────────▶│  Groq LLM API   │◀─────────────┘
                 │  (Llama 3.1 70B)│   (RAG: retrieve relevant
                 └──────────────────┘    recipes before asking LLM)
```

### Tech Stack

| Layer | Technology | Why I Chose It |
|-------|-----------|---------------|
| API Framework | FastAPI | Async, auto-docs, type-safe, fastest Python framework |
| Database | PostgreSQL 15 | Industry standard, JSON columns, full-text search |
| ORM | SQLAlchemy 2.0 | Pythonic DB queries, migration support via Alembic |
| Validation | Pydantic v2 | Auto request/response validation from type hints |
| Vector DB | ChromaDB | Lightweight, embedded, perfect for semantic search |
| Embeddings | all-MiniLM-L6-v2 | Fast, 384-dim vectors, runs on CPU |
| LLM | Groq (Llama 3.1 70B) | Free tier, extremely fast inference |
| Container | Docker Compose | One command to run everything |

### Quick Start
```bash
cd Challenge2

# 1. Set up environment
cp .env.example .env
# Edit .env → add your Groq API key from https://console.groq.com

# 2. Run with Docker
docker compose up --build -d

# 3. Open docs
# http://localhost:8000/docs
```

---

## Full API Reference

### Base URL: `http://localhost:8000`

### Ingredients API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/ingredients` | List all ingredients (supports `?search=chicken`) |
| `GET` | `/ingredients/{id}` | Get single ingredient |
| `POST` | `/ingredients` | Add new ingredient |
| `PUT` | `/ingredients/{id}` | Update ingredient |
| `DELETE` | `/ingredients/{id}` | Remove ingredient |
| `POST` | `/ingredients/bulk` | Bulk add (after shopping trip) |

<details>
<summary><b>POST /ingredients — Sample</b></summary>

**Request:**
```json
{
  "name": "Chicken",
  "quantity": 2.0,
  "unit": "kg",
  "expiry_date": "2025-02-15T00:00:00"
}
```
**Response (201):**
```json
{
  "id": 1,
  "name": "Chicken",
  "quantity": 2.0,
  "unit": "kg",
  "expiry_date": "2025-02-15T00:00:00",
  "created_at": "2025-02-07T10:00:00",
  "updated_at": "2025-02-07T10:00:00"
}
```
</details>

<details>
<summary><b>POST /ingredients/bulk — Sample</b></summary>

**Request:**
```json
[
  {"name": "Onion", "quantity": 1, "unit": "kg"},
  {"name": "Tomato", "quantity": 0.5, "unit": "kg"},
  {"name": "Garlic", "quantity": 200, "unit": "g"}
]
```
</details>

---

### Recipes API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/recipes` | List all (filters: `?taste=sweet&cuisine=Bengali&search=biryani`) |
| `GET` | `/recipes/{id}` | Get single recipe |
| `POST` | `/recipes/text` | Add recipe from text |
| `POST` | `/recipes/parse-file` | Parse recipes from `.txt` file |
| `DELETE` | `/recipes/{id}` | Delete recipe |
| `GET` | `/recipes/search/semantic` | Natural language search (`?query=something spicy`) |

<details>
<summary><b>POST /recipes/text — Sample</b></summary>

**Request:**
```json
{
  "name": "Butter Chicken",
  "ingredients_required": [
    {"name": "Chicken", "quantity": "500g"},
    {"name": "Butter", "quantity": "50g"},
    {"name": "Tomato puree", "quantity": "200ml"}
  ],
  "taste": "savory",
  "cuisine": "Indian",
  "prep_time": 45,
  "instructions": "1. Marinate chicken in yogurt and spices...",
  "reviews": 4.5
}
```
</details>

<details>
<summary><b>POST /recipes/parse-file — Sample</b></summary>

**Request:**
```json
{ "file_path": "my_fav_recipes.txt" }
```
**Response:**
```json
{
  "recipes_added": 8,
  "recipe_names": ["Chicken Biryani", "Roshogolla", "Egg Fried Rice", "Chocolate Brownie"],
  "message": "Successfully parsed and added 8 recipes"
}
```
</details>

<details>
<summary><b>GET /recipes/search/semantic — Sample</b></summary>

`/recipes/search/semantic?query=something%20sweet%20with%20chocolate&limit=3`

**Response:**
```json
[
  {
    "id": 4,
    "document": "Recipe: Chocolate Brownie | Taste: sweet | Cuisine: American...",
    "metadata": {"name": "Chocolate Brownie", "taste": "sweet", "cuisine": "American"},
    "distance": 0.234
  }
]
```
</details>

---

### Chatbot API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat` | Chat with Kitchen Buddy (LLM + RAG) |
| `GET` | `/chat/status` | Check LLM and index status |
| `POST` | `/chat/suggest-by-ingredients` | Auto-suggest from your inventory |

<details>
<summary><b>POST /chat — Sample</b></summary>

**Request:**
```json
{ "message": "I want something sweet today" }
```
**Response:**
```json
{
  "response": "Based on your available ingredients, I'd recommend trying Roshogolla!...",
  "suggested_recipes": ["Roshogolla", "Chocolate Brownie", "Mango Lassi"],
  "available_ingredients_used": ["milk", "sugar", "cardamom", "butter"]
}
```
</details>

---

## Project Structure

```
Hackathon-101/
│
├── Challenge1/                          # ML Transliteration
│   ├── notebooks/
│   │   └── train_banglish_to_bengali.ipynb   # Kaggle training notebook
│   ├── app/
│   │   ├── __init__.py
│   │   └── main.py                      # FastAPI inference server
│   ├── data/
│   │   └── sample_transliteration.csv   # Sample training pairs
│   ├── tests/
│   │   └── test_api.py                  # API tests with mock model
│   ├── model/                           # Trained model files (after download)
│   ├── Dockerfile
│   ├── requirements.txt
│   └── README.md
│
├── Challenge2/                          # Kitchen Buddy Backend
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                      # FastAPI app entry point
│   │   ├── config.py                    # Environment settings
│   │   ├── models/
│   │   │   ├── database.py              # SQLAlchemy engine + session
│   │   │   ├── models.py               # Ingredient & Recipe DB models
│   │   │   └── schemas.py              # Pydantic request/response schemas
│   │   ├── routers/
│   │   │   ├── ingredients.py           # CRUD for ingredients
│   │   │   ├── recipes.py              # Recipe CRUD + file parsing + search
│   │   │   └── chatbot.py              # LLM chat + RAG pipeline
│   │   └── services/
│   │       ├── embedding_service.py     # ChromaDB + sentence-transformers
│   │       └── groq_service.py          # Groq LLM integration
│   ├── tests/
│   │   └── test_api.py                  # Pytest suite with in-memory SQLite
│   ├── my_fav_recipes.txt               # 8 sample recipes
│   ├── docker-compose.yml               # PostgreSQL + API containers
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── .env.example
│   └── .env
│
└── README.md                            # This file — you are here
```

---

## How to Run Everything

### Prerequisites
- [Docker Desktop](https://docs.docker.com/desktop/install/windows-install/) (for Challenge 2)
- [Python 3.11+](https://python.org) (for local dev)
- [Groq API Key](https://console.groq.com) (free, for chatbot)
- [Kaggle Account](https://kaggle.com) (for Challenge 1 training)

### Challenge 1
```bash
cd Challenge1
pip install -r requirements.txt

# Option A: Use pre-trained model (if downloaded)
# Place model files in Challenge1/model/
uvicorn app.main:app --port 8001 --reload

# Option B: Train on Kaggle
# Upload notebooks/train_banglish_to_bengali.ipynb to Kaggle
# Enable GPU T4, run all cells, download model
```

### Challenge 2
```bash
cd Challenge2
cp .env.example .env
# Edit .env → set GROQ_API_KEY=gsk_your_key_here

docker compose up --build -d
# API: http://localhost:8000/docs
# PG:  localhost:5433 (user: postgres, pass: postgres)
```

### Run Tests
```bash
# Challenge 1
cd Challenge1 && pytest tests/ -v

# Challenge 2
cd Challenge2 && pytest tests/ -v
```

---

## Concepts I Learned (With Resources)

> Every technology used in this project, explained with the **best free resources** I found.  
> Organized from most important → nice-to-know.

---

### 1. FastAPI — From Zero to Hero

**What it is:** A modern Python web framework for building REST APIs. Auto-generates docs, validates data, and is async by default.

**Why it matters for hackathons:** You can build a complete API in hours, not days. The auto-docs at `/docs` impress judges instantly.

| Resource | Type | Time | Why It's Good |
|----------|------|------|--------------|
| [FastAPI Official Tutorial](https://fastapi.tiangolo.com/tutorial/) | Docs | 4-6 hrs | THE definitive guide. Read this first. Covers everything. |
| [Bitfumes - FastAPI Full Course](https://www.youtube.com/watch?v=7t2alSnE2-I) | YouTube | 3.5 hrs | Best beginner YouTube course. Builds a full project. |
| [ArjanCodes - FastAPI Beyond CRUD](https://www.youtube.com/watch?v=TO4aQ3ghFOc) | YouTube | 4 hrs | Takes you from beginner to production patterns. |
| [freeCodeCamp - FastAPI Course](https://www.youtube.com/watch?v=0sOvCWFmrtA) | YouTube | 19 hrs | Massive, builds a full social media API from scratch. |
| [Sanjeev Thiyagarajan - Python API](https://www.youtube.com/watch?v=0sOvCWFmrtA) | YouTube | 19 hrs | Deep dive: FastAPI + PostgreSQL + Docker + deployment. |
| [TestDriven.io FastAPI Blog Series](https://testdriven.io/blog/topics/fastapi/) | Blog | 2 hrs/post | Best written tutorials, covers testing, async, Docker. |
| [Real Python - FastAPI Tutorial](https://realpython.com/fastapi-python-web-apis/) | Blog | 1 hr | Excellent intro if you know Flask/Django already. |

**Key concepts to master:**
- Path operations (`@app.get`, `@app.post`)
- Dependency injection (`Depends()`)
- Request/response models (Pydantic)
- Middleware (CORS)
- Background tasks
- Lifespan events (startup/shutdown)

**Practice project:** Build a todo API with CRUD in 2 hours. Then add users + auth.

---

### 2. PostgreSQL — Database Fundamentals

**What it is:** The world's most advanced open-source relational database. Used by Instagram, Spotify, Netflix.

**Why it matters:** Every serious hackathon project needs a database. PostgreSQL supports JSON columns, full-text search, and scales to millions of rows.

| Resource | Type | Time | Why It's Good |
|----------|------|------|--------------|
| [PostgreSQL Tutorial](https://www.postgresqltutorial.com/) | Website | 8-10 hrs | Best structured tutorial. Start here. |
| [Programming with Mosh - PostgreSQL](https://www.youtube.com/watch?v=qw--VYLpxG4) | YouTube | 3 hrs | Clean, beginner-friendly, covers all SQL basics. |
| [freeCodeCamp - PostgreSQL Course](https://www.youtube.com/watch?v=SpfIwlAYaKk) | YouTube | 4 hrs | Full course from zero with real examples. |
| [Hussein Nasser - Postgres Internals](https://www.youtube.com/playlist?list=PLQnljOFTspQWGrOqhKSJRjnABmY8kJg3g) | YouTube | Series | Deep dive into how PG actually works. Watch later. |
| [pgexercises.com](https://pgexercises.com/) | Interactive | 3-4 hrs | Practice SQL with real exercises. Addictive. |
| [Use The Index, Luke](https://use-the-index-luke.com/) | Book (free) | 2-3 hrs | Best resource on database indexes and performance. |

**Key concepts to master:**
- CRUD operations (SELECT, INSERT, UPDATE, DELETE)
- JOINs (INNER, LEFT, RIGHT)
- Indexes and query performance
- JSON/JSONB columns (used in this project for recipe ingredients)
- Connection strings and connection pooling
- Docker-based PostgreSQL (no local install needed!)

**Quick practice:**
```sql
-- Connect to our project's DB
docker exec -it kitchen_buddy_db psql -U postgres -d kitchen_buddy

-- See all tables
\dt

-- Query ingredients
SELECT * FROM ingredients WHERE quantity > 0;

-- JSON query on recipes
SELECT name, ingredients_required->0->>'name' as first_ingredient FROM recipes;
```

---

### 3. SQLAlchemy ORM — Python + Database

**What it is:** Python's most popular library for talking to databases. Write Python classes instead of raw SQL.

| Resource | Type | Time | Why It's Good |
|----------|------|------|--------------|
| [SQLAlchemy 2.0 Official Tutorial](https://docs.sqlalchemy.org/en/20/tutorial/) | Docs | 3-4 hrs | Official, comprehensive, updated for v2.0. |
| [Pretty Printed - SQLAlchemy Playlist](https://www.youtube.com/playlist?list=PLXmMXHVSvS-BlLA5beNJojJLlpE0PJgCW) | YouTube | 3 hrs | Short videos, each covering one concept. |
| [ArjanCodes - SQLAlchemy + FastAPI](https://www.youtube.com/watch?v=HP-i3ORWQT4) | YouTube | 30 min | Exactly the pattern used in this project. |
| [Real Python - SQLAlchemy ORM](https://realpython.com/python-sqlite-sqlalchemy/) | Blog | 1 hr | Clear walkthrough of models, sessions, queries. |
| [Alembic Migrations Guide](https://alembic.sqlalchemy.org/en/latest/tutorial.html) | Docs | 1 hr | Database migrations — essential for production. |

**Pattern used in this project (study this):**
```python
# 1. Define model (models.py)
class Ingredient(Base):
    __tablename__ = "ingredients"
    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)

# 2. Create session dependency (database.py)
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# 3. Use in route (routers/ingredients.py)
@router.get("/")
def get_all(db: Session = Depends(get_db)):
    return db.query(Ingredient).all()
```

---

### 4. Docker — Containerization

**What it is:** Package your app + all dependencies into a container that runs identically everywhere.

**Why it matters for hackathons:** Judges can run your project with ONE command. No "it works on my machine" excuses.

| Resource | Type | Time | Why It's Good |
|----------|------|------|--------------|
| [Docker Official Getting Started](https://docs.docker.com/get-started/) | Docs | 2 hrs | Best structured walkthrough. Do the workshop. |
| [TechWorld with Nana - Docker](https://www.youtube.com/watch?v=3c-iBn73dDE) | YouTube | 3 hrs | Most popular Docker course. Excellent animations. |
| [NetworkChuck - Docker](https://www.youtube.com/watch?v=eGz9DS-aIeY) | YouTube | 1 hr | Fun, energetic, great for absolute beginners. |
| [fireship.io - Docker in 100 Seconds](https://www.youtube.com/watch?v=Gjnup-PuquQ) | YouTube | 2 min | Perfect quick mental model. |
| [Docker Compose Tutorial](https://docs.docker.com/compose/gettingstarted/) | Docs | 30 min | Multi-container apps (what we use here). |
| [Awesome Compose](https://github.com/docker/awesome-compose) | GitHub | Browse | 50+ real docker-compose examples to copy from. |

**Key files to understand in this project:**
```dockerfile
# Dockerfile — builds ONE container
FROM python:3.11-slim          # Base image
WORKDIR /app                    # Working directory
COPY requirements.txt .         # Copy deps file
RUN pip install -r requirements.txt  # Install deps
COPY . .                        # Copy source code
CMD ["uvicorn", "app.main:app"] # Start command
```

```yaml
# docker-compose.yml — orchestrates MULTIPLE containers
services:
  db:    # PostgreSQL container
  api:   # Our FastAPI app
    depends_on: db   # Start DB first
```

---

### 5. LLMs, RAG & Vector Databases

**What it is:** Using AI language models to answer questions, with RAG (Retrieval-Augmented Generation) to ground answers in your own data.

**Why it matters:** This is the #1 hackathon trend right now. Every winning project in 2024-2025 uses LLMs.

| Resource | Type | Time | Why It's Good |
|----------|------|------|--------------|
| [Groq Console + Docs](https://console.groq.com/docs/quickstart) | Docs | 30 min | Get API key + learn the API we use. Start here. |
| [IBM - What is RAG?](https://www.youtube.com/watch?v=T-D1OfcDW1M) | YouTube | 8 min | Best explanation of RAG architecture. |
| [freeCodeCamp - LangChain RAG](https://www.youtube.com/watch?v=tcqEUSNCn8I) | YouTube | 2 hrs | Build RAG from scratch. Similar to our approach. |
| [ChromaDB Getting Started](https://docs.trychroma.com/docs/overview/getting-started) | Docs | 30 min | Vector DB we use. Very clear docs. |
| [Sentence Transformers Docs](https://sbert.net/docs/quickstart.html) | Docs | 30 min | How we create embeddings for recipes. |
| [Simon Willison's Blog](https://simonwillison.net/tags/llms/) | Blog | Ongoing | Best blog for practical LLM engineering insights. |
| [Andrej Karpathy - Intro to LLMs](https://www.youtube.com/watch?v=zjkBMFhNj_g) | YouTube | 1 hr | If you want to deeply understand how LLMs work. |
| [Dave Ebbelaar - RAG Tutorial](https://www.youtube.com/watch?v=2TJxpyO3ei4) | YouTube | 1 hr | Practical RAG with Python, very similar to our chatbot. |

**RAG pattern used in this project:**
```
User: "I want something sweet"
  ↓
1. Embed the query using sentence-transformers
2. Search ChromaDB for similar recipe embeddings
3. Retrieve top 5 matching recipes
4. Send matches + ingredients + query to Groq LLM
5. LLM generates personalized recommendation
  ↓
Response: "Try Roshogolla! You have milk and sugar..."
```

---

### 6. Machine Learning / NLP for Seq2Seq

**What it is:** Teaching a neural network to convert one sequence to another (Banglish → Bengali).

| Resource | Type | Time | Why It's Good |
|----------|------|------|--------------|
| [HuggingFace NLP Course](https://huggingface.co/learn/nlp-course) | Course (free) | 15 hrs | THE best NLP course. Covers everything we used. |
| [HuggingFace Seq2Seq Tutorial](https://huggingface.co/docs/transformers/tasks/translation) | Docs | 1 hr | Exactly what our training notebook does. |
| [Kaggle Intro to Deep Learning](https://www.kaggle.com/learn/intro-to-deep-learning) | Course (free) | 4 hrs | If you need ML fundamentals. Hands-on. |
| [3Blue1Brown - Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) | YouTube | 1 hr | Beautiful visual explanation of how NNs work. |
| [Jay Alammar - The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) | Blog | 1 hr | Best visual explanation of the Transformer (mT5's base). |
| [StatQuest - Attention in Transformers](https://www.youtube.com/watch?v=PSs6nxngL6k) | YouTube | 17 min | Clear, no-fluff explanation of the key mechanism. |
| [Weights & Biases - Fine-tuning](https://www.youtube.com/watch?v=Q9zv369Envk) | YouTube | 30 min | Practical guide to fine-tuning HuggingFace models. |

**Key concepts:**
- Tokenization (SentencePiece for multilingual)
- Encoder-Decoder architecture (mT5 = multilingual T5)
- Beam search for decoding
- BLEU score for evaluation
- Transfer learning (fine-tune, don't train from scratch)

---

### 7. Git & GitHub for Hackathons

**What it is:** Version control. Track every change, collaborate, and showcase your work.

| Resource | Type | Time | Why It's Good |
|----------|------|------|--------------|
| [Git & GitHub - freeCodeCamp](https://www.youtube.com/watch?v=RGOj5yH7evk) | YouTube | 1 hr | Best beginner Git course. |
| [Fireship - Git in 100 Seconds](https://www.youtube.com/watch?v=hwP7WQkmECE) | YouTube | 2 min | Quick mental model. |
| [Oh My Git!](https://ohmygit.org/) | Game | 2 hrs | Learn Git by playing a game. Seriously. |
| [Conventional Commits](https://www.conventionalcommits.org/) | Website | 15 min | Write clean commit messages judges will love. |

**Hackathon git workflow:**
```bash
git init
git add -A
git commit -m "feat: initial project structure"
# Work on a feature...
git commit -m "feat: add ingredient CRUD endpoints"
git commit -m "feat: add recipe parsing from text file"
git commit -m "feat: integrate Groq LLM for chat"
```

---

### 8. API Design & REST Principles

| Resource | Type | Time | Why It's Good |
|----------|------|------|--------------|
| [REST API Design Best Practices - Blog](https://stackoverflow.blog/2020/03/02/best-practices-for-rest-api-design/) | Blog | 15 min | Concise, practical, from Stack Overflow. |
| [ByteByteGo - REST API](https://www.youtube.com/watch?v=-mN3VyJuCjM) | YouTube | 8 min | Beautiful animations. |
| [Mozilla HTTP Status Codes](https://developer.mozilla.org/en-US/docs/Web/HTTP/Status) | Reference | Browse | Bookmark this. 200, 201, 400, 404, 422, 500. |
| [Postman Learning Center](https://learning.postman.com/docs/introduction/overview/) | Docs | 2 hrs | Learn to test APIs properly. |

---

### 9. Testing Python APIs

| Resource | Type | Time | Why It's Good |
|----------|------|------|--------------|
| [Pytest Official Docs](https://docs.pytest.org/en/stable/getting-started.html) | Docs | 1 hr | Start here. |
| [FastAPI Testing Guide](https://fastapi.tiangolo.com/tutorial/testing/) | Docs | 30 min | TestClient, dependency overrides. Exactly what we use. |
| [ArjanCodes - Python Testing](https://www.youtube.com/watch?v=cHYq1MRoyI0) | YouTube | 30 min | Practical, modern patterns. |
| [Real Python - Effective Pytest](https://realpython.com/pytest-python-testing/) | Blog | 1 hr | Fixtures, parametrize, best practices. |

---

### 10. Pydantic — Data Validation

| Resource | Type | Time | Why It's Good |
|----------|------|------|--------------|
| [Pydantic v2 Docs](https://docs.pydantic.dev/latest/) | Docs | 2 hrs | Official. Very well written. |
| [ArjanCodes - Pydantic v2](https://www.youtube.com/watch?v=502XOB0u8OY) | YouTube | 20 min | Concise, covers what matters. |
| [Bug Bytes - Pydantic + FastAPI](https://www.youtube.com/watch?v=Vj-iU-8IgRU) | YouTube | 25 min | Shows how they work together. |

---

## 6-Month Hackathon Roadmap

> **Goal:** Go from first-timer to consistently placing in top 3.

### Month 1 — Foundations (You Are Here)
```
Week 1-2: FastAPI tutorial (official docs) + build 2 CRUD APIs
Week 3:   PostgreSQL + SQLAlchemy basics
Week 4:   Docker fundamentals + dockerize your APIs
```
**Build:** A personal expense tracker API (FastAPI + PostgreSQL + Docker)

### Month 2 — Level Up
```
Week 1-2: Authentication (JWT, OAuth2) — every real app needs login
Week 3:   Frontend basics (React or Next.js — pick ONE)
Week 4:   Deploy to cloud (Railway.app or Render — both free)
```
**Build:** A URL shortener with user accounts + analytics dashboard

**Key Resources:**
- [freeCodeCamp - React Course](https://www.youtube.com/watch?v=bMknfKXIFA8) (12 hrs, worth it)
- [FastAPI + Auth](https://fastapi.tiangolo.com/tutorial/security/) (official)
- [Railway.app Quickstart](https://docs.railway.com/quick-start)

### Month 3 — AI Integration
```
Week 1:   LLM APIs (OpenAI, Groq, Anthropic) — learn prompt engineering
Week 2:   RAG pipeline (embeddings + vector DB + LLM)
Week 3:   LangChain or LlamaIndex basics
Week 4:   Build a RAG chatbot for any domain
```
**Build:** A "chat with your PDF" app  

**Key Resources:**
- [LangChain Docs](https://python.langchain.com/docs/get_started/introduction)
- [Full Stack RAG by Dave Ebbelaar](https://www.youtube.com/watch?v=2TJxpyO3ei4)
- [Prompt Engineering Guide](https://www.promptingguide.ai/)

### Month 4 — ML/Data Science
```
Week 1-2: HuggingFace NLP Course (chapters 1-5)
Week 3:   Fine-tune a model on Kaggle
Week 4:   ML model deployment (FastAPI serving)
```
**Build:** Sentiment analysis API trained on Bengali text

### Month 5 — Speed & Polish
```
Week 1:   WebSockets for real-time features
Week 2:   Caching (Redis), background tasks (Celery)
Week 3:   CI/CD (GitHub Actions — auto-test + auto-deploy)
Week 4:   Practice hackathon — give yourself 48 hours to build something
```
**Build:** A real-time collaborative todo app with CI/CD

**Key Resources:**
- [GitHub Actions Quickstart](https://docs.github.com/en/actions/quickstart)
- [Redis University (free)](https://university.redis.io/)

### Month 6 — Competition Mode
```
Week 1:   Study past hackathon winners (Devpost.com)
Week 2:   Practice: 48-hour solo hackathon simulation
Week 3:   Join an online hackathon (MLH, Devpost, etc.)
Week 4:   Review, refine templates, prepare boilerplate repos
```

**Hackathon registries:**
- [MLH (Major League Hacking)](https://mlh.io/seasons/2025/events)
- [Devpost Hackathons](https://devpost.com/hackathons)
- [Hackathons on Devfolio](https://devfolio.co/hackathons)

---

## Hackathon Playbook — Lessons & Strategy

### Before the Hackathon (Preparation)

1. **Have boilerplate repos ready**
   - FastAPI + PostgreSQL + Docker template (like this project's Challenge2)
   - React/Next.js frontend starter
   - ML training notebook template (like Challenge1's notebook)

2. **Know your tools cold**
   - You should be able to set up a FastAPI CRUD API in 30 minutes
   - You should be able to dockerize anything in 10 minutes
   - Practice deploying to Railway/Render until it's muscle memory

3. **Pre-install everything**
   - Docker images pulled
   - Python packages cached
   - API keys ready (Groq, OpenAI, HuggingFace, etc.)

### During the Hackathon (Execution)

4. **Read the problem 3 times** before writing any code
   - Underline scoring criteria
   - Identify what's mandatory vs. stretch goals
   - Time-box: 10% planning, 70% building, 20% polish

5. **Start with the demo**
   - Build the minimum that you can SHOW first
   - A working demo with 3 features beats a broken demo with 10 features
   - Judges spend 3-5 minutes on your project — make those minutes count

6. **Priority order:**
   ```
   Working API > Clean code > Tests > Documentation > Extra features
   ```

7. **Use `/docs` (Swagger) as your demo**
   - FastAPI auto-generates beautiful API docs
   - You can demo directly from the browser — no frontend needed

### After the Hackathon (Learning)

8. **Document EVERYTHING** (like this README)
   - What you built, what you learned, what broke
   - This becomes your portfolio and study material

9. **Review other submissions**
   - Study the winners' code on GitHub
   - Note patterns and technologies you haven't seen

10. **Iterate on your boilerplate**
    - Every hackathon should improve your templates
    - After 3-4 hackathons, you'll have a killer starter kit

### Common Mistakes (I'm Documenting These Early)

| Mistake | Fix |
|---------|-----|
| Spending 2 hrs on perfect folder structure | Use a template. Start coding in 10 minutes. |
| Building everything locally, then "Dockerizing later" | Start with Docker from minute 1. |
| Ignoring the README | Judges read READMEs first. Write it as you build. |
| Trying a brand new framework during the hackathon | Use what you know. Learn new things between hackathons. |
| Not committing code frequently | Commit every 30 minutes. You'll thank yourself. |
| Building without testing endpoints | Use `/docs` to test EVERY endpoint as you build it. |
| Panic-coding the last 2 hours | Stop coding 1 hour before deadline. Polish + demo prep. |

---

## Environment Variables

| Variable | Description | Required | Where to Get |
|----------|-------------|----------|-------------|
| `DATABASE_URL` | PostgreSQL connection string | Yes (C2) | Auto-set by docker-compose |
| `GROQ_API_KEY` | Groq API key for LLM | Yes (C2) | [console.groq.com](https://console.groq.com) |
| `GROQ_MODEL` | LLM model name | No | Default: `llama-3.1-70b-versatile` |
| `CHROMA_PERSIST_DIR` | ChromaDB storage path | No | Default: `./chroma_data` |
| `MODEL_PATH` | Trained mT5 model path | No (C1) | Default: `./model` |
| `HF_MODEL_ID` | HuggingFace model fallback | No (C1) | Default: `google/mt5-small` |

---

## Useful Bookmarks

| What | Link |
|------|------|
| FastAPI Docs | https://fastapi.tiangolo.com |
| PostgreSQL Tutorial | https://www.postgresqltutorial.com |
| SQLAlchemy 2.0 Docs | https://docs.sqlalchemy.org/en/20/ |
| Pydantic v2 Docs | https://docs.pydantic.dev |
| Docker Docs | https://docs.docker.com |
| HuggingFace Course | https://huggingface.co/learn/nlp-course |
| ChromaDB Docs | https://docs.trychroma.com |
| Groq Console | https://console.groq.com |
| Devpost (hackathons) | https://devpost.com/hackathons |
| MLH Events | https://mlh.io/events |

---

## License

MIT License — BitFest 2025

---

> *"The best way to learn is to build. The best way to build fast is to hackathon."*  
> — First hackathon notes, February 2025
