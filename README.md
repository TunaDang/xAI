# Insights Platform for Twitter Conversations

An AI-powered platform for analyzing Twitter customer support conversations to extract actionable insights including sentiment analysis, topic clustering, knowledge gap detection, and trend identification.

## Features

- **Sentiment Analysis**: Scores from -1.0 (very negative) to 1.0 (very positive)
- **Topic Clustering**: Automatic categorization into themes (product issues, billing, praise, etc.)
- **Knowledge Gap Detection**: Identifies unanswered questions and unresolved issues
- **Trend Detection**: Discovers emerging hashtags and spiking topics
- **Model Evaluation Framework**: Compare multiple prompt/model configurations
- **Human Labeling Interface**: Built-in UI for creating ground truth labels
- **LLM Judge Scoring**: Automated quality assessment of insights

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Frontend (React)                         │
│  Dashboard │ Labeling UI │ Evaluation │ Conversation Browser    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     FastAPI Backend                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────┐ │
│  │ Ingestion│  │ Analysis │  │ Eval     │  │ API Endpoints    │ │
│  │ Service  │  │ Pipeline │  │ Framework│  │                  │ │
│  └──────────┘  └──────────┘  └──────────┘  └──────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐
│   SQLite     │    │   Grok API   │    │   Gemini API         │
│   Database   │    │  (Primary)   │    │   (Ensemble/Judge)   │
└──────────────┘    └──────────────┘    └──────────────────────┘
```

## Tech Stack

- **Backend**: Python 3.11+, FastAPI, SQLAlchemy, asyncio
- **Database**: SQLite with async support (aiosqlite)
- **Frontend**: React 18, Vite, TailwindCSS, Recharts
- **AI Models**: Grok (xAI), Google Gemini
- **Containerization**: Docker, docker-compose

## Quick Start

### Using Docker (Recommended)

1. Clone the repository and navigate to the project directory:
```bash
cd /path/to/xAI
```

2. Copy the example environment file:
```bash
cp .env.example .env
```

3. Start the services:
```bash
docker-compose up --build
```

4. Access the application:
   - Frontend: http://localhost:3000
   - Backend API: http://localhost:8000
   - API Docs: http://localhost:8000/docs

### Local Development

#### Backend Setup

1. Create a virtual environment:
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Start the backend:
```bash
uvicorn app.main:app --reload --port 8000
```

#### Frontend Setup

1. Install dependencies:
```bash
cd frontend
npm install
```

2. Start the development server:
```bash
npm run dev
```

## Usage Guide

### 1. Data Ingestion

From the Dashboard, click "Ingest Data" to load conversations from the CSV dataset. The system will process up to 1,000 conversations by default.

**API endpoint:**
```bash
POST /api/conversations/ingest?file_name=twcs.csv&max_conversations=1000
```

### 2. Running Analysis

Click "Start Analysis" to begin processing conversations with Grok. The analysis runs in the background with progress tracking.

**API endpoint:**
```bash
POST /api/analysis/jobs
{
  "model_used": "grok",
  "prompt_version": "zero_shot"
}
```

**Available models:**
- `grok`: xAI Grok (primary)
- `gemini`: Google Gemini
- `ensemble`: Grok + Gemini combined

**Prompt versions:**
- `zero_shot`: Direct analysis without examples
- `few_shot`: Analysis with demonstration examples
- `chain_of_thought`: Step-by-step reasoning

### 3. Human Labeling

Navigate to the Labeling page to create ground truth labels for evaluation:

1. Select a test split (Normal, Ambiguous, Time Spike, Hard Cases)
2. Review the conversation and AI insight
3. Provide your labels: sentiment, clusters, knowledge gaps, trends
4. Save and proceed to the next conversation

**Target labels:**
- Normal: 50 examples
- Ambiguous: 25 examples
- Time Spike: 25 examples
- Hard Cases: 25 examples

### 4. Running Evaluations

After creating labels, run evaluations from the Evaluation page:

1. Enter a name for the evaluation run
2. Select model and prompt version to evaluate
3. Optionally filter by test split
4. Click "Run Evaluation"

The system computes:
- **Sentiment metrics**: MAE, balanced accuracy, correlation
- **Clustering metrics**: Adjusted Rand Index, V-measure
- **Gap detection metrics**: Precision, recall, F1
- **LLM Judge score**: 1-5 usefulness rating

## API Reference

### Conversations

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/conversations` | GET | List conversations |
| `/api/conversations/{id}` | GET | Get conversation with insights |
| `/api/conversations/ingest` | POST | Ingest CSV data |
| `/api/conversations/count` | GET | Get conversation count |

### Analysis

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/analysis/dashboard` | GET | Get aggregated dashboard data |
| `/api/analysis/insights` | GET | List insights |
| `/api/analysis/jobs` | POST | Create analysis job |
| `/api/analysis/jobs/{id}` | GET | Get job status |

### Evaluation

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/evaluation/labeling/next` | GET | Get next conversation to label |
| `/api/evaluation/labels` | POST | Create/update label |
| `/api/evaluation/labels/stats` | GET | Get labeling progress |
| `/api/evaluation/runs` | POST | Create evaluation run |
| `/api/evaluation/runs/{id}/errors` | GET | Get error breakdown |
| `/api/evaluation/compare` | GET | Compare multiple runs |

## Project Structure

```
xAI/
├── backend/
│   ├── app/
│   │   ├── api/routes/          # API endpoints
│   │   │   ├── conversations.py
│   │   │   ├── analysis.py
│   │   │   └── evaluation.py
│   │   ├── services/            # Business logic
│   │   │   ├── ingestion.py     # CSV ingestion
│   │   │   ├── grok_client.py   # Grok API client
│   │   │   ├── gemini_client.py # Gemini API client
│   │   │   ├── analyzer.py      # Analysis orchestrator
│   │   │   ├── batch_processor.py
│   │   │   ├── evaluation.py    # Metrics calculation
│   │   │   ├── llm_judge.py     # LLM-as-judge scoring
│   │   │   └── prompts.py       # Prompt templates
│   │   ├── models.py            # SQLAlchemy models
│   │   ├── schemas.py           # Pydantic schemas
│   │   ├── database.py          # DB connection
│   │   ├── config.py            # Configuration
│   │   └── main.py              # FastAPI app
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Dashboard.tsx
│   │   │   ├── LabelingInterface.tsx
│   │   │   ├── EvaluationView.tsx
│   │   │   └── ConversationList.tsx
│   │   ├── api/client.ts        # API client
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── package.json
│   └── Dockerfile
├── data/
│   ├── sample.csv               # Sample data
│   └── twcs.csv                 # Full dataset
├── docker-compose.yml
├── .env.example
└── README.md
```

## Evaluation Framework

### Test Splits

1. **Normal** (50 examples): Standard customer support conversations
2. **Ambiguous** (25 examples): Sarcasm, mixed tone, irony
3. **Time Spike** (25 examples): Simulated trending period
4. **Hard Cases** (25 examples): Polite anger, hidden frustration, multilingual

### Metrics

| Category | Metric | Description |
|----------|--------|-------------|
| Sentiment | MAE | Mean Absolute Error |
| Sentiment | Balanced Accuracy | Class-weighted accuracy |
| Sentiment | Correlation | Pearson correlation |
| Clustering | ARI | Adjusted Rand Index |
| Clustering | V-measure | Homogeneity + Completeness |
| Gaps | Precision | Correct gap detections |
| Gaps | Recall | Gap coverage |
| Gaps | F1 | Harmonic mean |
| Judge | Avg Score | 1-5 usefulness rating |
| Judge | Agreement | Cohen's kappa with humans |

### Error Categories

The evaluation framework tracks 8 error types:
1. Sentiment direction wrong
2. Neutral misclassification
3. Cluster mismatch
4. Missing knowledge gaps
5. False positive gaps
6. Trend false positive
7. Trend false negative
8. Low confidence on correct predictions

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GROK_API_KEY` | xAI Grok API key | (required) |
| `GROK_API_BASE` | Grok API base URL | https://api.x.ai/v1 |
| `GROK_MODEL` | Grok model ID | grok-4-1-fast-non-reasoning |
| `GEMINI_API_KEY` | Google Gemini API key | (required) |
| `GEMINI_MODEL` | Gemini model ID | gemini-3-flash-preview |
| `DATABASE_URL` | SQLite database URL | sqlite+aiosqlite:///./insights.db |
| `BATCH_SIZE` | Conversations per batch | 10 |
| `MAX_CONVERSATIONS` | Max ingestion limit | 1000 |

## Troubleshooting

### Common Issues

**API rate limiting:**
The system implements exponential backoff with 3 retries. If you encounter persistent rate limits, increase `RETRY_DELAY` or reduce `BATCH_SIZE`.

**Database locked:**
SQLite doesn't handle high concurrency well. For production, consider PostgreSQL.

**Empty dashboard:**
Ensure you've run both data ingestion and analysis. The dashboard requires analyzed conversations to display metrics.

**LLM JSON parsing errors:**
The system includes JSON repair logic for malformed responses. Check logs for specific parsing failures.

## License

This project was created as a demonstration of AI-powered insights generation using Grok and Gemini.
