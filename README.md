# AeroTwin — Physics-Informed Neural Networks (PINNs)

**Domain:** Industrial Digital Twins & Scientific Machine Learning (SciML)

---

## Project Objective

Standard deep learning models rely purely on massive datasets. In aerospace and industrial engineering, collecting failure and thermal stress data is prohibitively expensive, and purely data-driven neural networks often produce predictions that violate fundamental physical laws (such as conservation of mass, momentum, or energy).

**AeroTwin** addresses this by building an end-to-end **Physics-Informed Neural Network (PINN)** Digital Twin for predicting thermal stress and heat distribution across a next-generation 3D turbine blade:

- **Physics-Constrained Learning:** Incorporates Navier-Stokes and thermodynamic partial differential equations (PDEs) directly into the PyTorch/DeepXDE loss function using automatic differentiation.
- **Data-Efficient Inference:** Trains on a minimal dataset of sensor readings while enforcing physical laws across thousands/millions of spatial collocation points.
- **Inverse Discovery:** Recovers unknown material parameters (e.g., thermal conductivity) directly from sparse sensor data.
- **Interactive 3D Digital Twin:** Streams predicted 3D thermal fields over time to a React + Three.js/Plotly 3D WebGL dashboard, saving thousands of hours of traditional Computational Fluid Dynamics (CFD) compute time.

---

## Key Modules

1. **SciML Engine (`backend/`):** PyTorch & DeepXDE neural network architecture solving forward and inverse PDEs via automatic differentiation, with GPU acceleration.
2. **Physics-Based Loss Functions (`backend/`):** Custom loss functions penalizing both sensor prediction errors and violations of conservation of mass, momentum, and energy.
3. **Data Ingestion & Meshing (`backend/`):** Python & NumPy pipeline translating 3D CAD turbine blade models into spatial coordinate grids $(x, y, z, t)$ and collocation points.
4. **Digital Twin Dashboard (`frontend/`):** React + Three.js / Plotly 3D interactive visualizer overlaying thermal heatmaps onto 3D blade geometry with time-series playback and CFD benchmark charts.

---

## Repository Structure

```text
AeroTwin/
├── backend/     # PyTorch & DeepXDE PINN models, PDE loss functions, meshing & collocation scripts
├── frontend/    # React + Three.js / Plotly 3D Digital Twin dashboard
├── docs/        # Architecture diagrams, mathematical formulations, and weekly review reports
├── results/     # Trained model checkpoints, physics audit plots, benchmarks, and exported visualizations
└── README.md    # Project overview, objective, structure, and team roles
```

---

## Team Roles

| Role | Primary Focus | Key Responsibilities |
| :--- | :--- | :--- |
| **SciML & PDE Lead** | `backend/` | Define 2D/3D heat & Navier-Stokes PDEs, build PyTorch/DeepXDE PINN architecture, implement autograd physics-loss functions, and lead the Mid-Project Physics Audit. |
| **Data, Meshing & Inverse Modeling Engineer** | `backend/`, `results/` | Translate 3D CAD turbine blade geometries into coordinate grids, generate collocation points, inject mock sensor data, and implement inverse parameter discovery (e.g., thermal conductivity) + GPU optimization. |
| **3D Simulation & Frontend Engineer** | `frontend/` | Scaffold React app, integrate Three.js/Plotly 3D WebGL canvas, render turbine blade mesh with smooth thermal heatmap gradients, and build the 10-second time-series playback slider. |
| **Benchmarking, Analytics & Documentation Lead** | `docs/`, `results/`, `frontend/` | Build analytic charts comparing PINN inference speed vs. traditional CFD, document mathematical formulations and test results, and coordinate Final Review deliverables. |

---

## 4-Week Development Roadmap

- **Week 1 — Modeling & 3D Scaffolding:** Define 2D/3D heat equation PDE and baseline PyTorch network $T(x, y, z, t)$; set up React + 3D turbine blade mesh canvas.
- **Week 2 — PINN Architecture & Collocation Points:** Integrate DeepXDE and autograd physics loss; generate spatial collocation points.
- **Mid-Project Review:** Conduct Physics Audit (verify PDE adherence in zero-data regions) and Rendering Check (accurate 3D heatmap gradients).
- **Week 3 — Inverse Discovery & Time-Series Playback:** Inject mock sensor data to discover thermal conductivity; implement 10-second time-series playback slider in UI.
- **Week 4 — GPU Acceleration & Polish:** Optimize PyTorch execution for millions of collocation points; add PINN vs. CFD benchmark charts and polish the Digital Twin UI.
