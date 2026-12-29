# AeroTwin `v0.3-alpha` Repository Audit & Milestone Sign-off

**Milestone:** `v0.3-alpha`  
**Lead:** Sathwik R. (Group 37)  
**Date:** 2026-12-29

## 1. Repository Structure Audit
| Directory | Purpose | Status |
| :--- | :--- | :--- |
| `backend/` | FastAPI app, `/api/predict` & `/api/predict/sequence`, `PINNPredictor`, Supabase/SQLite DB, tests | Verified |
| `frontend/` | React + Vite + Three.js + Plotly 9-page Digital Twin UI (`10,932`-vertex v0.3 FEM + live `/api/predict`) | Verified |
| `models/` | PyTorch PINN, `InversePINN`, DeepXDE prototype, autograd derivatives, v0.3 training & physics audit | Verified |
| `datasets/` | `datasetv03` (collocation, surface, IC, sensors, FEM validation, `mesh_surface_viewer.json`), `.pt`/`.npz` bundles, 4 external datasets | Verified |
| `results/` | Checkpoints (`pinn_v03_midreview.pt`, `pinn_v03_lbfgs/pinn_v03_model.pt`), metrics CSV/JSON, parity & audit PNGs | Verified |
| `docs/` | Physics formulations, API contracts, Dataset v0.3 guide, sensor rationale, Mid-Review checklist | Verified |
| `tests/` | Standalone unit/integration tests for derivatives, losses, loaders, baseline & v0.3 PINN | Verified |
| `scripts/` | `dev.mjs` unified launcher (`npm run dev`), `make_midreview_parity.py` | Verified |

## 2. Branch Audit
Active branches on `origin`:
- `main` (integration baseline)
- `Sathwik-Lead-&-Integration` (Lead & Integration)
- `Monish-Data-&-Physics` (Data & Physics)
- `Aasish-PINN-ML-AI-Model` (PINN ML/AI Model)
- `Anusha-Frontend-&-Visualization` (Frontend & Visualization)

No stale/unused branches remain.

## 3. Verification Summary
- **Backend & ML Test Suite:** `pytest` (`test_week3_integration.py`, `test_api.py`, `test_database.py`, `test_midreview_physics.py`) — HTTP 422 validation on out-of-bounds coordinates and negative time verified, `PINNPredictor` startup caching verified, live Supabase PostgreSQL verified.
- **Frontend Production Build:** `npm run build` (`vite build`) passes cleanly; responsive breakpoints (`<= 1366px` laptop, `>= 1680px` wide) and damped `OrbitControls` verified.
