# EZCook — Cook Smart, Eat Better

An AI-powered recipe generation platform built with **Agentic AI**, **RAG (Retrieval-Augmented Generation)**, and a full **DevOps pipeline**.

---

## Architecture

```
User Input → Module 1 (Ingredient Analyzer) → RAG (ChromaDB) → Module 2 (Recipe Generator) → Module 3 (Nutrition Agent) → Output
```

| Component | Technology |
|---|---|
| LLM Inference | Groq API (LLaMA 3) via LangChain |
| Agent Orchestration | LangChain multi-agent pipeline |
| Vector Database | ChromaDB + Sentence Transformers |
| Backend | Python + Flask |
| Frontend | HTML / CSS / JavaScript |
| Containerization | Docker |
| CI/CD | GitHub Actions |

---

## Quick Start

### 1. Clone and set up environment

```bash
git clone https://github.com/your-username/ezcook.git
cd ezcook
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

Get a free Groq API key at: https://console.groq.com

### 2. Run with Docker (recommended)

```bash
docker-compose up --build
```

Then open: http://localhost:5000

### 3. Run locally (without Docker)

```bash
pip install -r requirements.txt
python app.py
```

---

## How It Works

### Module 1 — Ingredient Analyzer Agent
Parses and normalizes the user's ingredients, identifies dish categories, cuisine affinities, dietary flags (Vegetarian, Vegan, Gluten-Free), and missing key ingredients.

### RAG Pipeline — ChromaDB
Converts the ingredient profile into a vector embedding, performs semantic similarity search against 12+ curated recipes in ChromaDB, and retrieves the top-4 most relevant culinary contexts to ground the LLM output.

### Module 2 — Recipe Generation Agent
Uses the RAG-retrieved context + ingredient profile to generate exactly 3 personalized, step-by-step recipes via LLaMA 3 on Groq.

### Module 3 — Nutrition & Chef Tip Agent
Enriches each recipe with calorie estimates, macro breakdown (protein/carbs/fat), dietary compatibility flags, a professional chef tip, and an ingredient substitution suggestion.

### DevOps Pipeline
- **Docker**: Containerizes the full application for consistent deployment
- **GitHub Actions**: On every push to `main`, runs tests → builds Docker image → deploys to server

---

## Project Structure

```
ezcook/
├── app.py                  # Flask API server
├── agents.py               # Module 1, 2, 3 LangChain agents + orchestrator
├── rag_engine.py           # ChromaDB RAG pipeline
├── recipe_data.json        # Curated recipe knowledge base
├── requirements.txt        # Python dependencies
├── Dockerfile              # Docker container setup
├── docker-compose.yml      # Local development setup
├── .env.example            # Environment variable template
├── .github/
│   └── workflows/
│       └── deploy.yml      # GitHub Actions CI/CD pipeline
└── templates/
    └── index.html          # Frontend UI
```

---

## GitHub Actions Secrets Required

| Secret | Description |
|---|---|
| `GROQ_API_KEY` | Your Groq API key |
| `DOCKER_USERNAME` | Docker Hub username |
| `DOCKER_PASSWORD` | Docker Hub password |
| `DEPLOY_HOST` | Your server's IP or hostname |
| `DEPLOY_USER` | SSH username |
| `DEPLOY_SSH_KEY` | Private SSH key for deployment |

---

*EZCook — Major Project, B.Tech CSE, Medi-Caps University, Indore*
python3 app.py for running it 