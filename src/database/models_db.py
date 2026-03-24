"""
SQLAlchemy ORM models for prediction logging and analyst feedback.

Two tables:
  predictions — every prediction the API makes, logged for auditing
  feedback    — analyst corrections ("this was wrong, it's actually legitimate")

The feedback table is the foundation of a data flywheel: over time, analyst
corrections accumulate and can be used to retrain the model on real-world
misclassifications, making it better at exactly the cases it gets wrong.
"""

from datetime import datetime

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()


class Prediction(Base):
    """Logs every prediction made by the API."""
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    mode = Column(String(10), nullable=False)        # "url" or "email"
    input_text = Column(Text, nullable=False)         # The raw URL or email
    predicted_label = Column(Integer, nullable=False) # 0=legit, 1=phishing
    confidence = Column(Float, nullable=False)         # Phishing probability
    verdict = Column(String(20), nullable=False)       # "PHISHING" or "LEGITIMATE"
    api_user = Column(String(100), nullable=True)      # JWT subject (who made the request)


class Feedback(Base):
    """Analyst corrections to model predictions."""
    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    prediction_id = Column(Integer, nullable=True)    # FK to predictions.id (optional)
    mode = Column(String(10), nullable=False)          # "url" or "email"
    input_text = Column(Text, nullable=False)
    model_label = Column(Integer, nullable=False)      # What the model said
    correct_label = Column(Integer, nullable=False)    # What the analyst says it should be
    analyst_note = Column(Text, nullable=True)         # Free-text from analyst
    analyst_id = Column(String(100), nullable=True)   # JWT subject


def get_engine(db_url: str = "sqlite:///phishguard.db"):
    """Create and return a SQLAlchemy engine."""
    return create_engine(db_url, connect_args={"check_same_thread": False})


def get_session_factory(engine):
    """Return a session factory bound to the given engine."""
    return sessionmaker(bind=engine)


def init_db(db_url: str = "sqlite:///phishguard.db"):
    """Create all tables if they don't exist."""
    engine = get_engine(db_url)
    Base.metadata.create_all(engine)
    return engine
