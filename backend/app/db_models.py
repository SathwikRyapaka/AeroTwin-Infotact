"""SQLAlchemy ORM models persisted in Supabase PostgreSQL (or local SQLite)."""

from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, Integer, String, Text

from app.database import Base


class SimulationRun(Base):
    """Persisted AeroTwin 3D thermal simulation / PINN inference run."""

    __tablename__ = "simulation_runs"

    id = Column(Integer, primary_key=True, index=True)
    project_name = Column(String(160), nullable=False, default="Inconel 718 HPT Blade (v0.3)")
    mesh_source = Column(String(64), nullable=False, default="dataset_v03")
    inlet_temp_k = Column(Float, nullable=False, default=1250.0)
    conductivity = Column(Float, nullable=False, default=11.4)
    time_sec = Column(Float, nullable=False, default=3.5)
    min_temp_k = Column(Float, nullable=True)
    max_temp_k = Column(Float, nullable=True)
    pde_residual = Column(Float, nullable=True)
    inference_time_ms = Column(Float, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class DatasetUploadRecord(Base):
    """Metadata record for uploaded or registered CSV thermal datasets."""

    __tablename__ = "dataset_uploads"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    source_type = Column(String(64), nullable=False, default="uploaded_csv")
    row_count = Column(Integer, nullable=False, default=0)
    missing_count = Column(Integer, nullable=False, default=0)
    columns_json = Column(Text, nullable=False, default="[]")
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
