"""Wrapper caching Streamlit untuk artefak dan model terbaik."""

from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline
import streamlit as st

from utils.data_pipeline import load_or_build_best_model, load_processed_artifacts


@st.cache_data(show_spinner="Memuat dataset dan hasil evaluasi...")
def get_artifacts() -> tuple[dict[str, pd.DataFrame], bool]:
    """Muat artefak evaluasi tercache dari data/processed/ atau rebuild dari raw."""
    return load_processed_artifacts()


@st.cache_resource(show_spinner="Memuat pipeline model terbaik...")
def get_best_model() -> tuple[Pipeline, bool]:
    """Muat objek Pipeline Decision Tree tercache."""
    artifacts, _ = get_artifacts()
    return load_or_build_best_model(artifacts["dataset"])
