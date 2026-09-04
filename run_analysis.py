"""Run from this directory: python run_analysis.py --demo --output demo_results."""
import os

# Set before importing numerical libraries. This also limits cross-platform BLAS drift.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from survey_analysis.pipeline import main

if __name__ == "__main__":
    main()
