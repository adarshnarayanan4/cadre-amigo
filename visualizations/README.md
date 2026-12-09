# CADRE subsystem visual guide

These saved plots document the earlier CADRE reference and trapezoid studies.
The original figure scripts depended on source files replaced by the RK4 model,
so this page serves as a guide to the saved images.

## Figure index

| Topic | Figures |
| --- | --- |
| Motion and control | [Orbit](figures/orbit.png), [attitude](figures/attitude.png), [reaction wheels](figures/reaction_wheel.png) |
| Environment | [Sunlight](figures/sun.png), [solar exposure](figures/solar.png), [temperature](figures/thermal.png) |
| Energy and data | [Power](figures/power.png), [battery](figures/battery.png), [communication](figures/communication.png) |
| Design controls | [B-spline weights and schedules](figures/parameters.png) |

Gray curves are saved CADRE outputs; dashed blue curves are Python
reconstructions. Gold comparison curves show the effect of switching from RK4
to trapezoidal integration. Error panels show differences that are too small to
see in the overlaid trajectories.

## Orbit

![Orbit geometry, altitude, and reconstruction error](figures/orbit.png)

The left panel shows the benchmark trajectory around a spherical Earth in
Earth-centered inertial coordinates. The right panels show altitude and the
position difference obtained by replaying the existing RK4 dynamics from the
benchmark's initial state.

## Attitude

![Roll, angular velocity, angular acceleration, torque, and reference difference](figures/attitude.png)

Prescribed roll changes the body's angular velocity, angular acceleration,
and required attitude torque.
The three component colors identify x, y, and z. The last panel compares the
reconstructed angular velocity with the saved benchmark.

## Sunlight and eclipse

![Sunlight fraction, solar direction, and reconstruction error](figures/sun.png)

Sunlight fraction is one in full sunlight and zero in eclipse. Solar angles are
measured in the spacecraft body frame; the model's elevation convention is the
angle from positive z. Shading marks illumination dips below full sunlight,
including transitions. This case has partial illumination dips rather than
full darkness.

## Solar exposure

![Geometric and effective solar-panel exposure](figures/solar.png)

Each heatmap row is one of the 12 panels, with the areas of its seven cells added
together. The first heatmap shows geometric exposure. The second multiplies that
area by sunlight fraction. Both heatmaps use the same color scale, so the loss
of illumination during partial eclipse is visible.

## Temperature

![Five thermal states and integration comparisons](figures/thermal.png)

Four fin temperatures and one body temperature respond to the heating/cooling
cycle. The error panels separately show RK4 reconstruction against CADRE and
trapezoidal integration against RK4, keeping the prescribed inputs identical.

## Power balance

![Solar generation, electrical demand, and battery-power balance](figures/power.png)

Net battery power equals solar generation minus electrical loads. Communication
electrical consumption is five times the modeled communication-power variable;
wheel consumption and a 2 W base load are also included. Negative net battery
power means the battery supplies the shortfall. Inherited voltage-table outputs
are plotted without clamping, including any negative solar-power values.

## Battery

![Battery SOC, current, and integration differences](figures/battery.png)

Battery current is positive during charging and negative during discharge.
The source benchmark has not been repaired for the integrated optimization's
current bounds, so it can cross the dashed limits. The lower panel shows how
changing the integration scheme changes SOC for the same prescribed inputs.

## Reaction wheels

![Wheel torque, speed, power, and integration differences](figures/reaction_wheel.png)

The required torque drives three wheel speeds, which determine electrical power.
The last panel isolates the speed difference between the two integration schemes.

## Communication

![Ground contact, distance, antenna gain, transmit power, rate, and downloaded data](figures/communication.png)

The spacecraft can download data only during ground-station contact. Distance,
antenna gain, and communication power affect the rate during those windows.
Cumulative downloaded data grows in steps. The plots use CADRE data units;
the legacy bytes conversion has not been established.

## Spline controls

![Control weights and reconstructed spline trajectories](figures/parameters.png)

The left column shows control weights by index; the right shows the smooth
trajectories at the time nodes. The weights are not samples that the curve must
pass through. Communication power, roll, and one panel-current profile illustrate
the same cubic B-spline mapping.
