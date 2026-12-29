# Mock Thermocouple Sensor Dataset Rationale (12 Strategic Locations)

**File:** `datasets/datasetv03/data/sensors_12_noise15K.csv`  
**Generator:** `backend/data/generate_mock_sensors_12.py`

## 1. Noise Model
- **Distribution:** Zero-mean additive Gaussian noise $\varepsilon \sim \mathcal{N}(0, \sigma^2)$ with $\sigma = 1.5\text{ K}$ ($\pm 1.5\text{ K}$ 1-sigma thermocouple tolerance, consistent with K-type/N-type high-temperature gas-turbine surface thermocouples).
- **Sampling:** 20 time snapshots per sensor across $t \in [0.5, 10.0]\text{ s}$ (240 total measurements).

## 2. Physical Placement Rationale (12 Sensors)
Sensors are arranged in a $4 \times 3$ span-by-chord grid covering the critical thermal gradients of the 100 mm span $\times$ 50 mm chord NACA-like HPT blade:

| Spanwise Station | $z$ (m) | Chordwise Stations | Physical Rationale |
| :--- | :---: | :--- | :--- |
| **Root** (10% span) | `0.010` | Leading Edge, Mid-chord, Trailing Edge | Captures steep conductive cooling gradient near the $300\text{ K}$ root boundary. |
| **Lower Midspan** (35% span) | `0.035` | Leading Edge, Mid-chord, Trailing Edge | Captures transition from root conduction to convective heating. |
| **Hotspot Zone** (60% span) | `0.060` | Leading Edge, Mid-chord, Trailing Edge | Captures peak combustor hot-streak gas temperature and maximum $k(T)/c_p(T)$ nonlinearity. |
| **Tip** (92% span) | `0.092` | Leading Edge, Mid-chord, Trailing Edge | Captures tip heat-transfer boundary and trailing-edge thin-wall thermal response. |

This sparse 12-point layout leaves >95% of the blade interior sensor-free, enabling rigorous validation of PINN physics interpolation and inverse discovery of thermal conductivity/diffusivity $\alpha$ / $(K_0, K_1)$.
