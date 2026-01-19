"""Main FastAPI application."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.database import init_db
from app.api.routes import conversations, analysis, evaluation
from app.config import get_settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    logger.info("Starting up Insights Platform...")
    await init_db()
    logger.info("Database initialized")

    yield

    # Shutdown
    logger.info("Shutting down Insights Platform...")


app = FastAPI(
    title="Insights Platform",
    description="AI-powered conversation analysis platform using Grok and Gemini",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(conversations.router, prefix="/api")
app.include_router(analysis.router, prefix="/api")
app.include_router(evaluation.router, prefix="/api")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Insights Platform",
        "version": "1.0.0",
        "description": "AI-powered conversation analysis using Grok and Gemini",
        "docs": "/docs",
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/api/models")
async def list_models():
    """List available models and prompt versions."""
    return {
        "models": [
            {"id": "grok", "name": "Grok", "description": "xAI Grok model"},
            {"id": "gemini", "name": "Gemini", "description": "Google Gemini model"},
            {"id": "ensemble", "name": "Ensemble", "description": "Grok + Gemini ensemble"},
        ],
        "prompt_versions": [
            {"id": "zero_shot", "name": "Zero-shot", "description": "Direct analysis without examples"},
            {"id": "few_shot", "name": "Few-shot", "description": "Analysis with example demonstrations"},
            {"id": "chain_of_thought", "name": "Chain of Thought", "description": "Step-by-step reasoning"},
        ],
    }
