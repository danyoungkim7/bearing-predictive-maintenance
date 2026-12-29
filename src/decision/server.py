"""uvicorn src.decision.server:app"""
from .api import create_app

app = create_app()
