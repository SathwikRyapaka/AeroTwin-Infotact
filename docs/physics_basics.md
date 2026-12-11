# Physics Basics: Transient Heat Conduction and Turbine-Blade Thermal Physics

> **Project:** AeroTwin — Physics-Informed Neural Networks (PINNs)  
> **Owner:** Physics / data preparation  
> **Status:** Initial problem notes — assumptions and inputs to be confirmed with the project mentor  
> **Scope:** Establish the thermal problem definition and data requirements. PINN architecture and training implementation are owned by the ML teammate.

## 1. Objective and scope

The initial scientific task is to define a transient heat-conduction problem in a turbine-blade solid. The target field is temperature:

\[
T = T(x,y,z,t)
\]

The simplified starting PDE in the project plan is:

\[
\boxed{\frac{\partial T}{\partial t}=\alpha\nabla^2T}
\]

This is a **solid heat-conduction model** under simplifying assumptions. It is not, by itself, a complete gas-turbine conjugate heat-transfer model and it does not directly calculate thermal stress.

### Initial modelling assumptions to confirm

For the first baseline model, consider:

- A stationary solid domain representing the blade.
- Isotropic material.
- Constant thermal conductivity \(k\), density \(\rho\), and specific heat \(c_p\).
- No volumetric heat generation.
- Heat transfer inside the solid by conduction.
- External gas-side and internal coolant-side effects represented through boundary conditions, rather than solving the surrounding fluid flow.
- Transient temperature field, \(t \geq 0\).

These assumptions are a starting point, not confirmed project facts. Real turbine blades can require temperature-dependent properties, coatings, internal cooling passages, rotation effects, and coupled fluid/solid heat transfer.

## 2. Physical basis: Fourier's law and energy conservation

### 2.1 Fourier's law

The conductive heat-flux vector is

\[
\mathbf q=-k\nabla T
\]

where:

- \(\mathbf q\): heat flux, W/m²
- \(k\): thermal conductivity, W/(m·K)
- \(T\): temperature, K (or °C for temperature differences)
- \(\nabla T\): spatial temperature gradient

The minus sign means heat flows down the temperature gradient, from hotter regions toward colder regions.

### 2.2 General transient heat equation

Combining local conservation of energy with Fourier's law gives, for a stationary solid with constant density and specific heat,

\[
\rho c_p\frac{\partial T}{\partial t}
=\nabla\cdot(k\nabla T)+\dot q'''
\]

where \(\dot q'''\) is volumetric heat generation in W/m³.

For constant \(k\), this becomes

\[
\rho c_p\frac{\partial T}{\partial t}
=k\nabla^2T+\dot q'''
\]

If there is no internal heat generation, \(\dot q'''=0\), then

\[
\frac{\partial T}{\partial t}
=\frac{k}{\rho c_p}\nabla^2T
=\alpha\nabla^2T
\]

with thermal diffusivity

\[
\boxed{\alpha=\frac{k}{\rho c_p}}
\]

Thermal diffusivity has units m²/s. It measures how quickly a temperature disturbance diffuses through a material, combining its ability to conduct heat (\(k\)) with its ability to store thermal energy (\(\rho c_p\)).

**Notation warning:** Use \(\alpha\) for thermal diffusivity here. In thermal-stress equations, the coefficient of thermal expansion is often also written as alpha; use a distinct symbol such as \(\alpha_T\) for that property in project notes and code.

## 3. 2D and 3D transient heat equations

### 3.1 Two-dimensional Cartesian form

If temperature varies in \(x\), \(y\), and time, but variation through the thickness (\(z\)) is negligible:

\[
\boxed{
\frac{\partial T}{\partial t}
=\alpha\left(
\frac{\partial^2T}{\partial x^2}
+\frac{\partial^2T}{\partial y^2}
\right)
}
\]

This is a 2D approximation. It is suitable only when the geometry, loading, and thickness-direction gradients justify neglecting the \(z\)-direction.

### 3.2 Three-dimensional Cartesian form

For a full 3D solid:

\[
\boxed{
\frac{\partial T}{\partial t}
=\alpha\left(
\frac{\partial^2T}{\partial x^2}
+\frac{\partial^2T}{\partial y^2}
+\frac{\partial^2T}{\partial z^2}
\right)
}
\]

The Laplacian is

\[
\nabla^2T=
\frac{\partial^2T}{\partial x^2}
+\frac{\partial^2T}{\partial y^2}
+\frac{\partial^2T}{\partial z^2}
\]

A 3D model is more appropriate when temperature gradients along the blade span, chord, and thickness all matter. A real blade is curved; the Cartesian expression is still valid in Cartesian coordinates over a 3D domain, but the actual geometry and its boundary must be represented correctly.

### 3.3 When the simplified equation is not enough

For spatially varying conductivity, retain the divergence form:

\[
\rho c_p\frac{\partial T}{\partial t}
=\nabla\cdot(k\nabla T)+\dot q'''
\]

Do not replace \(\nabla\cdot(k\nabla T)\) with \(k\nabla^2T\) unless constant \(k\) is a justified assumption.

If the surrounding fluid is explicitly modelled, its energy equation includes fluid motion/advection and possibly additional effects. The solid-only diffusion equation does not model the hot-gas flow around the blade.

## 4. Initial and boundary conditions

A transient PDE is not a complete problem until the initial condition and boundary conditions are specified.

### 4.1 Initial condition

The temperature field at the start time is prescribed:

\[
T(\mathbf x,0)=T_0(\mathbf x),\qquad \mathbf x\in\Omega
\]

For a simple baseline test, \(T_0\) may be uniform. The actual initial field must come from the agreed operating scenario or dataset.

### 4.2 Dirichlet boundary condition — prescribed temperature

\[
T=T_b(\mathbf x,t)\quad \text{on }\Gamma_D
\]

Use this when the surface temperature is known or intentionally prescribed for a benchmark.

### 4.3 Neumann boundary condition — prescribed heat flux

With outward unit normal \(\mathbf n\):

\[
-k\nabla T\cdot\mathbf n=q''_{\mathrm{in}}
\]

Here \(q''_{\mathrm{in}}\) is defined as heat flux into the solid. State the sign convention explicitly in code and documentation.

An insulated boundary is the special case:

\[
-k\nabla T\cdot\mathbf n=0
\]

### 4.4 Robin / convection boundary condition

For convection between a surrounding fluid and the solid surface:

\[
-k\nabla T\cdot\mathbf n=h(T_s-T_\infty)
\]

where:

- \(h\): convective heat-transfer coefficient, W/(m²·K)
- \(T_s\): solid surface temperature
- \(T_\infty\): surrounding-fluid reference temperature

This is a useful simplified way to represent gas-side heating or coolant-side cooling without explicitly solving the fluid flow. For a turbine blade, different surface regions may require different \(h\) and \(T_\infty\).

A thermal-barrier coating or multi-layer wall may require an additional layer/interface model or an effective thermal resistance rather than treating the entire blade as one homogeneous solid.

## 5. Turbine-blade thermal physics

A turbine blade experiences a demanding thermal environment:

1. Hot combustion gas flows over the external blade surface and transfers heat to it by convection.
2. Cooler air is routed through internal passages and removes heat from internal surfaces by convection.
3. Coolant can exit through film-cooling holes and form a protective cooler layer near the external surface.
4. Thermal-barrier coatings, where present, add resistance to heat transfer.
5. The resulting temperature field is generally non-uniform and changes during engine operating transients.

Important geometric/thermal regions include:

- **Leading edge:** Often experiences high local heat-transfer loading; cooling design is important.
- **Suction and pressure surfaces:** Have different flow and heat-transfer distributions.
- **Trailing edge:** Can be thermally challenging because of its thin geometry and cooling constraints.
- **Blade tip:** Can experience complex leakage-flow and heat-transfer effects.
- **Internal cooling passages:** May use ribs/turbulators, impingement cooling, or pin fins to enhance heat transfer.
- **Film-cooling holes:** Inject coolant onto the external surface and influence local thermal loading.

These are physical considerations for defining realistic boundary conditions. The exact distribution cannot be assumed uniform without supporting operating data or a deliberate simplification.

### 5.1 Thermal gradients and thermal stress

A non-uniform temperature field causes non-uniform thermal expansion. If expansion is constrained, or different regions expand by different amounts, thermal stresses can develop.

For a simple unconstrained one-dimensional expansion estimate:

\[
\epsilon_{\mathrm{th}}=\alpha_T\Delta T
\]

where \(\alpha_T\) is the coefficient of thermal expansion (1/K), not thermal diffusivity.

This relation alone is not a complete stress solution. Predicting thermal stress requires a mechanical/thermoelastic model, material elastic properties (for example Young's modulus and Poisson's ratio), constraints, and the temperature field. The heat equation predicts temperature; it does not directly output stress.

## 6. Data and inputs required from the project team

Before training or validating any model, collect and document the following.

| Input | Symbol / format | Why it is needed |
|---|---|---|
| Blade geometry | CAD / STL / STEP and units | Defines the solid domain and boundary surfaces |
| Material thermal conductivity | \(k\), W/(m·K) | Controls conductive heat transfer |
| Density | \(\rho\), kg/m³ | Thermal energy storage |
| Specific heat | \(c_p\), J/(kg·K) | Thermal energy storage |
| Initial temperature | \(T_0(\mathbf x)\), K or °C | Defines the transient starting state |
| Gas-side temperature | \(T_{\infty,g}(t)\) | External thermal environment |
| Gas-side heat-transfer coefficient | \(h_g(\mathbf x,t)\) | External convection boundary |
| Coolant temperature | \(T_{\infty,c}(t)\) | Internal cooling environment |
| Coolant-side heat-transfer coefficient | \(h_c(\mathbf x,t)\) | Internal convection boundary |
| Surface heat flux, if available | \(q''(\mathbf x,t)\), W/m² | Alternative boundary input |
| Sensor readings | location, time, temperature, units | Data loss and independent validation |
| Coating data, if applicable | thickness, conductivity, layer definition | Captures thermal resistance |
| Operating scenario | startup / steady operation / shutdown, time history | Defines the transient load case |

For each dataset, record its source, units, coordinate frame, timestamp convention, missing values, uncertainty, and whether it is measured, simulated, or synthetic. Do not mix Celsius and Kelvin silently; temperature differences are numerically the same in K and °C, but absolute-temperature boundary data should use a consistent scale.

### Suggested sensor-data schema

A simple CSV layout is:

```csv
sensor_id,x_m,y_m,z_m,time_s,temperature_K,source
S01,0.010,0.020,0.005,0.0,300.0,synthetic
S01,0.010,0.020,0.005,1.0,302.5,synthetic
S02,0.030,0.015,0.004,0.0,300.0,synthetic
```

The values above are placeholders showing the schema only; they are not turbine measurements.

## 7. Physics problem statement — initial draft

**Proposed baseline problem:** Given a 3D turbine-blade solid domain \(\Omega\), material properties \(k,\rho,c_p\), an initial temperature field \(T_0(\mathbf x)\), and prescribed thermal boundary conditions on the relevant blade surfaces, determine the transient solid temperature field \(T(\mathbf x,t)\) for \(0<t\leq t_f\).

For the first simplified case, assume constant isotropic material properties and no volumetric heat generation. The governing equation is:

\[
\rho c_p\frac{\partial T}{\partial t}=k\nabla^2T
\quad\text{in }\Omega
\]

with

\[
T(\mathbf x,0)=T_0(\mathbf x)
\]

and boundary conditions selected from prescribed temperature, prescribed heat flux, or convection according to the physical surface and available inputs.

The initial objective is to establish a well-posed, documented thermal problem and a trustworthy reference dataset. The PINN teammate can then use this specification to implement the network and physics residual.

## 8. Validation checks for the physics/data owner

Before handing the problem to the PINN teammate, verify:

- [ ] Geometry is in a known coordinate frame and consistent SI units.
- [ ] The computational domain represents the intended solid region.
- [ ] Material properties and their units are recorded.
- [ ] Initial condition is specified over the domain.
- [ ] Every relevant boundary surface has an identified boundary-condition type.
- [ ] Heat-flux sign convention is documented.
- [ ] Sensor coordinates lie on/in the intended geometry and use the same coordinate frame.
- [ ] Time stamps and temperature units are consistent.
- [ ] A simple benchmark case is available for checking the equation and boundary-condition implementation.
- [ ] A reference solution or independent numerical/analytical check is planned.
- [ ] The model scope clearly states whether fluid flow, coatings, rotation, and thermal stress are excluded or included.

## 9. Questions to confirm with the mentor

1. Is the first milestone a solid-only transient heat-conduction PINN, or is conjugate heat transfer with Navier–Stokes in scope?
2. Which blade CAD geometry and material are to be used?
3. Are material properties constant, or should temperature dependence be included?
4. What operating condition and time history should the transient case represent?
5. Are gas-side and coolant-side \(h\) and reference temperatures available, or should the team create documented synthetic boundary conditions?
6. Are actual sensor data available? If not, what source/reference simulation should generate synthetic data?
7. Are coatings and internal cooling passages represented in the geometry?
8. Is thermal stress a future extension, or a required output of this project?

## 10. References

1. Thermophysical Property Measurements with the Finite Bar, *Applied Sciences* (2023) — Fourier's law and thermal diffusivity. https://www.mdpi.com/2076-3417/13/18/10371
2. Çengel, *Introduction to Thermodynamics and Heat Transfer*, transient heat conduction chapter — initial and convective boundary-condition example. https://dl.ojocv.gov.et/admin_/book/Introduction%20to%20Thermodynamics%20and%20Heat%20Transfer%202nd%20Edition%20by%20Cengel.pdf
3. U.S. Department of Energy, Gas Turbine Handbook, “Enhanced Internal Cooling of Turbine Blades and Vanes” — internal cooling and blade thermal loading. https://netl.doe.gov/sites/default/files/gas-turbine-handbook/4-2-2-2.pdf
4. NASA, “Heat Transfer in Gas Turbines” — overview of turbine gas-path heat-transfer complexities and validation needs. https://ntrs.nasa.gov/archive/nasa/casi.ntrs.nasa.gov/20010071841.pdf
5. NASA, “Thermal-Structural Mission Analyses of Air-Cooled Gas Turbine Blades” — transient blade temperatures and thermal-structural response. https://ntrs.nasa.gov/api/citations/19790003262/downloads/19790003262.pdf?attachment=true

---

**Handoff note:** This document defines an initial physics/data specification. It intentionally does not prescribe the PINN network architecture, optimizer, loss weighting, or training implementation. Those belong to the teammate responsible for the PINN.
