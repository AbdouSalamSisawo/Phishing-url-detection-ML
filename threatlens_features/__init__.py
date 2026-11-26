"""
Vendored copy of the ThreatLens AI backend's feature and explanation modules.

The deployed model is only valid if training and serving compute features with
IDENTICAL code. These two files are copies of
    backend/app/services/feature_extractor.py
    backend/app/services/explanation_service.py
from the ThreatLens AI application repository (feature schema 2.0.0), with
only their internal imports made package-relative.

Rules:
  * Change features in the application backend first, bump
    FEATURE_SCHEMA_VERSION there, then copy both files here again.
  * The notebook compares these copies against the backend when
    THREATLENS_BACKEND points at it, and refuses to deploy if they differ.
"""
