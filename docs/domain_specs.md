# AeroTwin: 3D Spatial Domain and Thermal Configuration

**Owner:** Data & Physics  
**Status:** Initial specification. Physical dimensions and material properties must be confirmed from the blade CAD and material source.

## 1. Purpose

Define the spatial and temporal domain for the transient temperature field:

\[
T = T(x,y,z,t), \qquad 0 \leq t \leq 10\ \text{s}
\]

The physical spatial domain is the turbine-blade solid. Its axis-aligned CAD bounding box is:

\[
\Omega_{bbox}=[x_{min},x_{max}]\times[y_{min},y_{max}]\times[z_{min},z_{max}]
\]

All coordinates must be in metres (m).

## 2. Spatial bounds

| Axis | Coordinate convention | Minimum | Maximum | Status |
|---|---|---:|---:|---|
| X | CAD global X | Pending CAD | Pending CAD | Not yet measured |
| Y | CAD global Y | Pending CAD | Pending CAD | Not yet measured |
| Z | CAD global Z | Pending CAD | Pending CAD | Not yet measured |

Use the CAD model's global Cartesian frame initially. Do not assume X, Y and Z automatically mean chord, span and thickness; confirm the model orientation first.

**Important:** The bounding box only encloses the blade. It is not the blade solid itself. Candidate points inside the box but outside the CAD solid must be excluded from solid-domain collocation points using the mesh or a point-in-solid test.

### Obtaining the bounds

1. Confirm the CAD file/version and its source length unit.
2. Read minimum and maximum coordinates for X, Y and Z.
3. Convert all values to metres: \(L_m=L_{mm}/1000\).
4. Record the CAD filename/version and coordinate frame.
5. Enter the six values in `backend/data/domain_config.py`.
6. Verify that the blade mesh lies inside the resulting bounds.

Do not use illustrative dimensions as actual blade dimensions.

## 3. Temporal domain

\[
\boxed{t\in[0,10]\ \text{s}}
\]

| Parameter | Value | Unit |
|---|---:|---|
| Initial time | 0 | s |
| Final time | 10 | s |
| Total horizon | 10 | s |

The horizon does not determine the time-step size or number of samples; those are selected by the data-generation workflow. The initial condition must separately specify \(T(x,y,z,0)=T_0(x,y,z)\).

## 4. Governing equation and material constants

For a stationary, homogeneous, isotropic solid with constant properties and no volumetric heat generation:

\[
\rho c_p\frac{\partial T}{\partial t}=k\nabla^2T
\]

or

\[
\boxed{\frac{\partial T}{\partial t}=\alpha\nabla^2T},
\qquad
\boxed{\alpha=\frac{k}{\rho c_p}}
\]

where:

- \(k\): thermal conductivity, W/(m·K)
- \(\rho\): density, kg/m³
- \(c_p\): specific heat capacity, J/(kg·K)
- \(\alpha\): thermal diffusivity, m²/s

The 3D Laplacian is:

\[
\nabla^2T=T_{xx}+T_{yy}+T_{zz}
\]

### Material-property status

The alloy and its temperature-dependent property data have not been provided in the project information currently available. Therefore, no numerical value of \(\alpha\) is claimed here.

| Property | Symbol | Unit | Status |
|---|---|---|---|
| Thermal conductivity | k | W/(m·K) | Awaiting material data |
| Density | rho | kg/m³ | Awaiting material data |
| Specific heat | cp | J/(kg·K) | Awaiting material data |
| Thermal diffusivity | alpha | m²/s | Calculate from k/(rho cp) |

Do not assign a numerical diffusivity until the blade alloy and corresponding \(k\), \(\rho\), and \(c_p\) are confirmed for the relevant temperature range. If properties vary substantially with temperature, justify the constant-property approximation or use temperature-dependent properties.

## 5. Baseline modelling assumptions

1. Stationary blade solid.
2. Homogeneous, isotropic material.
3. Constant \(k\), \(\rho\), and \(c_p\) for the initial baseline.
4. No volumetric heat generation.
5. Internal heat transfer by conduction.
6. Gas-side heating and coolant-side cooling represented by boundary conditions if included.
7. Simulation interval of 0–10 seconds.

These are initial assumptions, not verified properties of the final blade. Confirm coating layers, internal cooling passages and boundary-condition scope with the project lead.

## 6. Inputs required to finalize the specification

- [ ] Blade CAD file and version.
- [ ] CAD length unit and coordinate orientation.
- [ ] Six bounding-box values (Xmin, Xmax, Ymin, Ymax, Zmin, Zmax), converted to metres.
- [ ] Confirmation that the mesh represents the blade solid.
- [ ] Blade alloy/material grade.
- [ ] Thermal conductivity, density and specific heat, with sources and temperature range.
- [ ] Calculated thermal diffusivity.
- [ ] Initial temperature field and operating scenario.
- [ ] Thermal boundary conditions for the modelled surfaces.

## 7. Handoff to backend and PINN workflow

The backend should read `backend/data/domain_config.py`, validate that physical values are configured, load the CAD geometry, generate candidate points within the bounding box, retain only points inside the blade solid, and associate valid spatial points with time samples over 0–10 seconds.

The bounding box must never be treated as a replacement for the actual blade geometry.

## 8. Questions for the project lead

1. Which CAD file/version is the source of truth?
2. What are its length unit and coordinate orientation?
3. Which blade alloy should be used?
4. Are material properties constant or temperature-dependent?
5. What initial temperature and operating scenario should the 10-second transient represent?
6. Which blade surfaces and thermal boundary conditions are in scope?

Update this document and `backend/data/domain_config.py` together when the CAD and material values are confirmed. Record the source of every physical value.
