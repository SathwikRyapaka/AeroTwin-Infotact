# AeroTwin dataset v0.3: temperature-dependent material

Same blade, gas and boundary setup as v0.2. New: k(T) and cp(T) (see material.py; approximate linear fits, verify against a datasheet).

## Change in the physics loss
    k  = K0 + K1*(T-300);  cp = CP0 + CP1*(T-300)
    r_pde = rho*cp*T_t - [ k*(T_xx+T_yy+T_zz) + K1*(T_x**2+T_y**2+T_z**2) ]
    r_bc  = k*(T_x*nx+T_y*ny+T_z*nz) + h*(T - T_gas)
The K1*|grad T|^2 term is required. T here is in kelvin; rescale if the network is nondimensional (config.json, "scaling").

## Files (data/)
- collocation_points, surface_points, initial_condition_points: training
- sensors_NN_noiseMMK: 5/10/30/60 sensors x 0/2/10 K noise (nested sets). Start with 30, 2 K.
- validation_nodes.csv: testing only
- mesh_surface_viewer.json: dashboard
- config.json: parameters and accuracy checks

## Limits
No coating, cooling passages, radiation or thermal stress. Inconel 718 is normally not used much above about 970 K, so peak temperatures here are beyond its real service range.

Run: python generate_dataset_v03.py
