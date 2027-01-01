# AeroTwin Week 3 End-to-End Review & Week 4 Optimization Plan

**Lead:** Sathwik R. (Group 37)  
**Date:** 2026-12-30

## 1. Week 3 Demo Build — End-to-End Review
| Layer | Verified Capabilities | Status |
| :--- | :--- | :--- |
| **3D Geometry & Mesh** | `GET /blade/mesh` (`parametric`, `nasa_eee_rotor1`, `dataset_v03` with `10,932` verts / `21,860` faces) + `GET /blade/mesh/v03/frames` (`21` Kelvin frames) | Verified |
| **PINN Inference Engine** | Startup-cached `PINNPredictor` (`results/pinn_v03_lbfgs/pinn_v03_model.pt`), vectorized `POST /api/predict` & `POST /api/predict/sequence` (`3.74 ms` for 2,500 pts) | Verified |
| **Inverse Discovery** | `POST/GET /api/inverse/discover` recovering Inconel-718 $(K_0, K_1, \alpha)$ from `sensors_12_noise15K.csv` with `2.74%` $\alpha$ error ($< 5\%$ target) | Verified |
| **Validation & DB** | HTTP 422 on out-of-bounds coords / negative time; live **Supabase PostgreSQL** (`simulation_runs`, `dataset_uploads`) with SQLite CI fallback | Verified |
| **Frontend Digital Twin** | 9-page React + Three.js + Plotly UI, pre-fetched `/api/predict/sequence` Time Slider playback, live `/api/predict` vertex coloring, Export PNG snapshot, Reports CSV/Print | Verified |
| **CI/CD** | Jenkins 5-branch pipeline (`Jenkinsfile` with `F:/JenkinsWork` & `pytest -n auto`), Dockerfiles + `docker-compose.prod.yml` | Verified |

## 2. Week 4 Optimization & Testing Plan
1. **Frontend Bundle Code-Splitting:** Split `plotly.js` and `three` into lazy-loaded chunks via `build.rollupOptions.output.manualChunks` in `frontend/vite.config.js` to reduce initial JS bundle size below 500 KB per chunk.
2. **Full-Epoch PINN Accuracy (< 1–2% Rel L2):** Run extended Adam + L-BFGS training on `datasets/datasetv03` and connect live FEM validation parity metrics to `CfdBenchmarkingPage.jsx`.
3. **Interactive Inverse Discovery Panel:** Wire `POST /api/inverse/discover` trajectory chart into `PinnSolverPage.jsx` so users can trigger and inspect $\alpha$ convergence live in the UI.
4. **End-to-End Regression & Smoke Suite:** Add automated frontend smoke tests + full backend/database/physics CI checks before final `v1.0-release` tagging.
