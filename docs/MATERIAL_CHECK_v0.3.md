# Material check for dataset v0.3 (Inconel 718)

Checked the v0.3 material assumptions in `material.py` against the manufacturer's bulletin:
Special Metals, *INCONEL alloy 718* (publication SMC-045, 2007), Tables 2 and 5.
https://www.specialmetals.com/documents/technical-bulletins/inconel/inconel-alloy-718.pdf

## Result in one line
Density, room-temperature specific heat and the conductivity line k(T) agree with the datasheet. The temperature dependence of specific heat cp(T) is **not verified**: the bulletin gives only the room-temperature value.

## What v0.3 assumes
- k(T) = 11.4 + 0.016 (T - 300) W/(m K)
- cp(T) = 435 + 0.20 (T - 300) J/(kg K)
- density = 8190 kg/m3 (constant)

## 1. Density: agrees
Bulletin Table 2: 0.296 lb/in3 (annealed) and 0.297 lb/in3 (annealed and aged), about 8.19 to 8.22 g/cm3. v0.3 uses 8190 kg/m3.

## 2. Specific heat at room temperature: agrees
Bulletin Table 2: 0.104 Btu/lb F, which is 435 J/(kg C) at 21 C. v0.3 uses 435 at 300 K.

## 3. Thermal conductivity vs temperature: agrees within about 1%
Bulletin Table 5 gives conductivity in Btu in/(ft2 h F). Converted with 1 Btu in/(ft2 h F) = 0.14413 W/(m K). "Aged" = annealed and aged column.

| T (F) | T (K) | k annealed (W/m K) | k aged (W/m K) | v0.3 model (W/m K) | model vs aged |
|---|---|---|---|---|---|
| 70 | 294 | 11.1 | 11.4 | 11.3 | -0.7% |
| 200 | 366 | 12.4 | 12.5 | 12.5 | -0.6% |
| 400 | 478 | 14.1 | 14.4 | 14.2 | -1.2% |
| 600 | 589 | 16.0 | 16.1 | 16.0 | -0.8% |
| 800 | 700 | 17.7 | 17.9 | 17.8 | -0.4% |
| 1000 | 811 | 19.5 | 19.6 | 19.6 | -0.1% |
| 1200 | 922 | 21.2 | 21.3 | 21.4 | +0.1% |
| 1400 | 1033 | 23.1 | 23.2 | 23.1 | -0.3% |
| 1600 | 1144 | 24.9 | 24.9 | 24.9 | -0.1% |
| 1800 | 1255 | 26.7 | 26.8 | 26.7 | -0.5% |
| 2000 | 1366 | 28.2 | 28.7 | 28.5 | -0.8% |

The largest difference is about 1.2% (at 400 F). The dataset's temperatures reach about 1176 K (about 1657 F), so the tested range covers it. Note that the datasheet's own values vary with composition and condition of the specimen, so a 1% agreement does not mean the model is "exact".

## 4. Specific heat vs temperature: NOT verified
The bulletin lists only the room-temperature value. The slope 0.20 J/(kg K) per K in v0.3 is an assumption from the data team. Until a source is found, treat cp(T) as an assumed trend. Suggested source: a measured cp(T) table for Inconel 718, for example from a materials database or a published paper.

## 5. Service temperature: dataset exceeds it
The bulletin says alloy 718 is used from -423 F to 1300 F (about 1000 K). The v0.3 blade reaches about 1176 K. So v0.3 should be described as a demonstration material, not a real Inconel 718 blade. Real high-pressure turbine blades normally use other alloys (for example single-crystal superalloys) with coatings and cooling.

## Action items
- [x] Check density, room-temperature cp and k(T) against a datasheet.
- [ ] Find a cp(T) source and update `material.py` if needed.
- [ ] Decide whether to lower the gas temperature or change the material so that the peak stays within the service range.
