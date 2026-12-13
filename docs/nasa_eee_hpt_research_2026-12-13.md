# NASA EEE HPT Geometry and Thermal-Simulation Research

**Date:** 13 December 2026\
**Project area:** Data & Physics --- turbine-blade thermal modelling\
**Status:** Initial investigation; not yet simulation-ready.

## 1. Objective and scope

Investigate the NASA Energy Efficient Engine (EEE)
combustor/high-pressure turbine (HPT) archive as a possible basis for a
transient thermal dataset. The selected scope is **transient heat
conduction inside the solid turbine blade**, not full conjugate heat
transfer with explicit gas and coolant CFD.

The intended PINN field is `T(x, y, z, t)`. A time interval of 0--10 s
is being considered as a project setup; it is not a duration specified
by the NASA archive.

The general solid heat-conduction equation is

\[
`\rho `{=tex}c_p`\frac{\partial T}{\partial t}`{=tex}=`\nabla`{=tex}`\cdot`{=tex}(k`\nabla `{=tex}T)+Q
\]

For constant isotropic conductivity and no internal heat generation:

\[
`\frac{\partial T}{\partial t}`{=tex}=`\alpha`{=tex}`\nabla`{=tex}\^2T,`\qquad`{=tex}
`\alpha`{=tex}=`\frac{k}{\rho c_p}`{=tex} \]

## 2. NASA EEE archive reviewed

The extracted archive contains CAD files, NASA reports, documentation,
and a `Grids` directory.

### 2.1 HPT geometry files

The archive README lists the following files for the complete first and
second HPT stages:

-   `hpt.IGS`
-   `hpt.sldprt`
-   `hpt.STL`

It also lists individual HPT components:

-   `hpt_case.igs`
-   `hpt_hub.igs`
-   `hpt_stage1_rotor.igs`
-   `hpt_stage1_vane.igs`
-   `hpt_stage2_rotor.IGS`
-   `hpt_stage2_vane.IGS`

The documentation identifies the first three files as complete
first-and-second-stage geometry. The individual component files still
need inspection to establish their exact contents and suitability.

### 2.2 Grid documentation

The README and `EEE-GE-grids_BCs.docx` describe tetrahedral CFD grids
created using Cubit. Boundary surfaces are tagged with integer
boundary-condition flags (BC-flags).

The HPT grid is described as a 24-degree coarse sector containing the
complete first and second stages. It has no cooling holes and no cooling
surfaces tagged. The documentation gives a typical HPT mesh size of
approximately 27 million tetrahedral cells.

**Verification pending:** The documentation describes grid files in the
`Grids` folder, but our archive inspection has not yet confirmed that
the actual grid files are present in the extracted folder.

## 3. Boundary-condition findings

The NASA boundary-condition document primarily describes **gas-phase CFD
boundary conditions**. It states that a surface with BC-flag zero is
intended to be treated as an adiabatic stationary wall in the referenced
NASA simulations.

The HPT documentation includes gas-flow information such as an exit
static pressure of 81,909 Pa, along with inlet profiles and periodic,
overset, and symmetry boundaries. These are gas-side CFD setup details;
they do not by themselves provide a complete transient thermal boundary
condition for the solid blade.

### Important distinction

A gas static temperature is **not automatically the blade surface
temperature**. It must not simply be imposed as the solid surface
temperature without a justified thermal model.

A possible convection boundary condition for a solid conduction model is

\[
-k`\nabla `{=tex}T`\cdot`{=tex}`\mathbf{n}`{=tex}=h(T_s-T\_`\infty`{=tex})
\]

where `k` is solid thermal conductivity, `h` is the heat-transfer
coefficient, `T_s` is solid surface temperature, and `T_∞` is the gas
reference temperature. The sign depends on the outward-normal
convention.

The reviewed archive material has not yet established all required solid
thermal inputs. These remain to be found or explicitly declared as
assumptions:

-   Blade material/alloy and thermal properties (`k`, `ρ`, `cp`);
    temperature dependence may matter.
-   Initial blade temperature field.
-   Gas-side reference temperature and justified heat-transfer
    coefficient or heat-flux distribution.
-   Whether internal cooling is included or neglected.
-   CAD units, scale, and coordinate frame.

Do not invent these values or present assumptions as NASA-provided data.

## 4. FreeCAD inspection of `hpt_stage1_rotor.igs`

The file was opened in FreeCAD 0.19. The model became visible after
using **View Fit All** (`V`, then `F`). The imported object appears as a
curved, thin surface representation.

### 4.1 Recorded FreeCAD output

``` text
BoundBox (6305.76, -61.8955, 314.226, 6340.58, 1.68599, 368.765)
Solids: 0
Shells: 0
Faces: 1
Volume: 19356.380064842033

Valid: True
Null: False
Edges: 8
Wires: 1

Surface type: <class 'Part.BSplineSurface'>
Surface area: 7636.33199938834
Face edges: 3
Face wires: 1
Face closed: False
Wire closure: [True]
```

### 4.2 Bounding-box dimensions

  Axis     Minimum (mm)   Maximum (mm)   Extent (mm)
  ------ -------------- -------------- -------------
  X             6305.76        6340.58         34.82
  Y            -61.8955        1.68599      63.58149
  Z             314.226        368.765        54.539

These extents are in the imported model's current coordinate system. The
coordinate offset is large; CAD units, scale, and coordinate frame must
be verified before simulation.

### 4.3 Interpretation

-   `isValid() = True` means FreeCAD considers the imported shape valid
    in its current representation. It does **not** mean it is a solid.
-   The object contains one B-spline face, zero solids, and zero shells.
-   The face is reported as not closed, although its boundary wire is
    reported as closed. A closed boundary wire alone does not establish
    an enclosed three-dimensional material volume.
-   The nonzero value returned by `Shape.Volume` must **not** be treated
    as the physical volume of a valid blade solid, because the inspected
    shape contains no solids or shells.

**Conclusion:** As currently imported and inspected,
`hpt_stage1_rotor.igs` is a surface representation, not a confirmed
closed 3D solid. It is not yet ready for a volumetric solid
heat-conduction mesh.

## 5. Dataset requirements

A PINN training dataset should ultimately contain spatial and temporal
samples such as:

``` text
x, y, z, t, T
```

It should retain units, coordinate information, geometry, material
properties, initial and boundary conditions, mesh information, and data
provenance. CAD geometry alone is not a transient temperature dataset.
Temperature samples must be generated by a documented thermal solver or
another clearly identified source.

## 6. Decisions and cautions

1.  Continue with transient heat conduction inside the solid blade.
2.  Do not treat NASA gas-phase static temperature as blade surface
    temperature.
3.  Do not claim the archive already contains transient solid-blade
    temperature data.
4.  Do not treat the current `hpt_stage1_rotor.igs` import as a solid.
5.  Do not scale or thicken the current geometry until the other CAD
    files have been inspected and units and geometry meaning verified.
6.  If illustrative assumptions are used for an early proof of concept,
    label the output **assumption-based prototype data**, not validated
    NASA operating data.

## 7. Next steps

1.  Inspect `hpt_stage1_vane.igs` in FreeCAD and record its bounding
    box, solids, shells, faces, edges, and validity.
2.  Inspect `hpt.STL` and `hpt.sldprt` for a usable closed solid or
    extractable component.
3.  Verify CAD units, scale, coordinate frame, and whether the candidate
    is a single blade or a larger rotor/vane component.
4.  Check whether the documented CFD mesh files are actually present in
    the extracted `Grids` directory.
5.  Review `NASA-CR-167955` and `NASA-CR-168289` for material, cooling,
    and heat-transfer information.
6.  Once a valid solid and defensible thermal inputs are available,
    create a coarse volumetric mesh and run transient solid heat
    conduction.
7.  Export spatial-temporal temperature samples and metadata for the
    PINN workflow.

## 8. Sources reviewed

-   `README_files_EEE_GE_Combustor_HPT.docx`
-   Kenji Miki and Jeffrey Moder, NASA Glenn Research Center, *Grid and
    boundary condition information for simulations of the Energy
    Efficient Engine (EEE) GE combustor and high-pressure turbine
    (HPT)*, 19 April 2019 (`EEE-GE-grids_BCs.docx`)
-   NASA-CR-167955 (HPT, 1982), referenced by the archive documentation.
-   NASA-CR-168289 (HPT, 1984), referenced by the archive documentation.

This note records the archive/document review and FreeCAD inspection
completed on 13 December 2026. It does not claim that a thermal
simulation has been completed.
