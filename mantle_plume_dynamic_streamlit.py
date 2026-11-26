from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import factorized
from scipy.special import erf, erfinv


# ============================================================
# PAGE SETTINGS
# ============================================================

st.set_page_config(
    page_title="Dynamic mantle plume–lithosphere simulator",
    page_icon="🌋",
    layout="wide",
)


# ============================================================
# GLOBAL STYLE
# ============================================================

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.7,
        "legend.fontsize": 8,
        "figure.facecolor": "white",
    }
)


# ============================================================
# CONSTANTS
# ============================================================

SEC_PER_MYR = 1.0e6 * 365.25 * 24.0 * 3600.0
RHO_MANTLE = 3300.0
ALPHA = 3.0e-5
GRAVITY = 9.81
LAB_TEMPERATURE = 1200.0


# ============================================================
# PARAMETER CONTAINER
# ============================================================

@dataclass(frozen=True)
class ModelParams:
    width_km: float = 1800.0
    depth_km: float = 660.0

    surface_temperature_c: float = 0.0
    mantle_temperature_c: float = 1350.0
    adiabatic_gradient_c_km: float = 0.30
    lab_temperature_c: float = LAB_TEMPERATURE

    thermal_diffusivity_km2_myr: float = 31.56
    viscosity_pa_s: float = 1.0e21

    plume_x_km: float = 900.0
    plume_radius_km: float = 75.0
    plume_excess_temperature_c: float = 350.0

    oceanic_age_ma: float = 70.0
    oceanic_plate_speed_km_myr: float = 50.0

    continental_base_lab_km: float = 120.0
    cratonic_root_amplitude_km: float = 80.0
    cratonic_root_center_km: float = 1150.0
    cratonic_root_width_km: float = 250.0
    continental_plate_speed_km_myr: float = 5.0

    shear_decay_km: float = 90.0
    mobility_midpoint_c: float = 1050.0
    mobility_width_c: float = 90.0

    duration_myr: float = 20.0
    dt_max_myr: float = 0.05
    output_frames: int = 61

    nx: int = 121
    nz: int = 61

    tracer_count: int = 90


# ============================================================
# BACKGROUND THERMAL STRUCTURE
# ============================================================

def oceanic_background_temperature(x, z, p: ModelParams):
    """Half-space cooling with a thermal LAB defined by T = LAB_TEMPERATURE."""

    X, Z = np.meshgrid(x, z)

    frac = (
        p.lab_temperature_c - p.surface_temperature_c
    ) / (
        p.mantle_temperature_c - p.surface_temperature_c
    )

    frac = np.clip(frac, 1.0e-6, 0.999999)

    lab = (
        2.0
        * np.sqrt(p.thermal_diffusivity_km2_myr * p.oceanic_age_ma)
        * erfinv(frac)
    )

    denom = 2.0 * np.sqrt(
        p.thermal_diffusivity_km2_myr * p.oceanic_age_ma
    )

    T = (
        p.surface_temperature_c
        + (p.mantle_temperature_c - p.surface_temperature_c)
        * erf(Z / denom)
    )

    T += p.adiabatic_gradient_c_km * np.maximum(Z - lab, 0.0)

    return T, np.full_like(x, lab, dtype=float)


def continental_lab_profile(x, p: ModelParams):
    """Prescribed continental LAB with a Gaussian cratonic root."""

    return (
        p.continental_base_lab_km
        + p.cratonic_root_amplitude_km
        * np.exp(
            -0.5
            * ((x - p.cratonic_root_center_km) / p.cratonic_root_width_km) ** 2
        )
    )


def continental_background_temperature(x, z, p: ModelParams):
    """
    Conductive continental lithosphere whose LAB is the 1200 °C isotherm,
    grading smoothly into the asthenospheric temperature below.
    """

    X, Z = np.meshgrid(x, z)
    lab = continental_lab_profile(x, p)
    LAB = lab[None, :]

    T_lith = (
        p.surface_temperature_c
        + (p.lab_temperature_c - p.surface_temperature_c)
        * np.minimum(Z / LAB, 1.0)
    )

    depth_below_lab = np.maximum(Z - LAB, 0.0)

    transition = (
        p.lab_temperature_c
        + (p.mantle_temperature_c - p.lab_temperature_c)
        * (1.0 - np.exp(-depth_below_lab / 35.0))
        + p.adiabatic_gradient_c_km * depth_below_lab
    )

    T = np.where(Z <= LAB, T_lith, transition)

    return T, lab


# ============================================================
# POISSON SOLVER FOR QUASI-STOKES FLOW
# ============================================================

def build_poisson_solver(nx, nz, dx, dz):
    """
    Build a constant-coefficient 2-D Dirichlet Poisson solver on the
    interior grid. The same factorization is reused every time step.
    """

    nxi = nx - 2
    nzi = nz - 2

    Ax = diags(
        [
            np.ones(nxi - 1),
            -2.0 * np.ones(nxi),
            np.ones(nxi - 1),
        ],
        [-1, 0, 1],
        shape=(nxi, nxi),
    ) / dx**2

    Az = diags(
        [
            np.ones(nzi - 1),
            -2.0 * np.ones(nzi),
            np.ones(nzi - 1),
        ],
        [-1, 0, 1],
        shape=(nzi, nzi),
    ) / dz**2

    A = (
        kron(eye(nzi), Ax)
        + kron(Az, eye(nxi))
    ).tocsc()

    return factorized(A), nzi, nxi


# ============================================================
# DYNAMIC BUOYANCY-DRIVEN VELOCITY FIELD
# ============================================================

def solve_dynamic_velocity(
    T,
    T_reference,
    x,
    z,
    lab_reference,
    plate_speed_km_myr,
    poisson_solve,
    nzi,
    nxi,
    p: ModelParams,
):
    """
    Reduced-order infinite-Prandtl Boussinesq response.

    Curl of constant-viscosity Stokes momentum:

        eta ∇²ω = rho alpha g ∂T'/∂x

    and streamfunction relation:

        ∇²ψ = -ω
        u = ∂ψ/∂z
        w = -∂ψ/∂x

    The buoyancy source uses the evolving plume-related temperature anomaly.
    A temperature-dependent mobility factor suppresses convective motion in
    the cold lithosphere. Plate-driven shear is added separately.
    """

    dx = x[1] - x[0]
    dz = z[1] - z[0]

    theta = T - T_reference

    # Remove the horizontal mean at each depth so the flow responds to
    # lateral buoyancy contrasts rather than the 1-D geotherm itself.
    buoyancy_temperature = theta - np.mean(theta, axis=1, keepdims=True)

    dTdx = np.gradient(buoyancy_temperature, dx, axis=1)

    # Conversion for x,z in km and velocity in km/Myr.
    coeff = (
        RHO_MANTLE
        * ALPHA
        * GRAVITY
        * 1000.0
        * SEC_PER_MYR
        / p.viscosity_pa_s
    )

    omega = np.zeros_like(T)
    rhs = coeff * dTdx

    omega[1:-1, 1:-1] = poisson_solve(
        rhs[1:-1, 1:-1].ravel()
    ).reshape(nzi, nxi)

    psi = np.zeros_like(T)
    psi[1:-1, 1:-1] = poisson_solve(
        (-omega[1:-1, 1:-1]).ravel()
    ).reshape(nzi, nxi)

    u_conv = np.gradient(psi, dz, axis=0)
    w_conv = -np.gradient(psi, dx, axis=1)

    # Reduced-order proxy for temperature-dependent viscosity:
    # cold lithosphere is mechanically stiff; hot asthenosphere is mobile.
    mobility = 0.5 * (
        1.0
        + np.tanh(
            (T - p.mobility_midpoint_c) / p.mobility_width_c
        )
    )

    u_conv *= mobility
    w_conv *= mobility

    # Plate motion: rigid above the reference LAB and exponentially decaying
    # into the asthenosphere to represent basal shear/drag.
    _, Z = np.meshgrid(x, z)
    LAB = lab_reference[None, :]
    below_lab = np.maximum(Z - LAB, 0.0)

    u_plate = plate_speed_km_myr * np.where(
        Z <= LAB,
        1.0,
        np.exp(-below_lab / p.shear_decay_km),
    )

    u_total = u_conv + u_plate
    w_total = w_conv

    return u_total, w_total, theta


# ============================================================
# ADVECTION–DIFFUSION OPERATORS
# ============================================================

def upwind_advection(T, u, w, dx, dz):
    """First-order upwind advection for robustness in an interactive model."""

    left = np.empty_like(T)
    left[:, 0] = T[:, 0]
    left[:, 1:] = T[:, :-1]

    right = np.empty_like(T)
    right[:, -1] = T[:, -1]
    right[:, :-1] = T[:, 1:]

    shallow = np.empty_like(T)
    shallow[0, :] = T[0, :]
    shallow[1:, :] = T[:-1, :]

    deep = np.empty_like(T)
    deep[-1, :] = T[-1, :]
    deep[:-1, :] = T[1:, :]

    dTdx = np.where(
        u >= 0.0,
        (T - left) / dx,
        (right - T) / dx,
    )

    dTdz = np.where(
        w >= 0.0,
        (T - shallow) / dz,
        (deep - T) / dz,
    )

    return u * dTdx + w * dTdz


def laplacian(T, dx, dz):
    """Second-order Laplacian with edge-value ghost cells."""

    padded = np.pad(T, ((1, 1), (1, 1)), mode="edge")

    d2Tdx2 = (
        padded[1:-1, 2:]
        - 2.0 * T
        + padded[1:-1, :-2]
    ) / dx**2

    d2Tdz2 = (
        padded[2:, 1:-1]
        - 2.0 * T
        + padded[:-2, 1:-1]
    ) / dz**2

    return d2Tdx2 + d2Tdz2


# ============================================================
# DYNAMIC LAB
# ============================================================

def first_isotherm_depth(T, z, target_temperature):
    """Depth of the first downward crossing of a target isotherm."""

    nz, nx = T.shape
    out = np.full(nx, z[-1], dtype=float)

    for j in range(nx):
        idx = np.where(T[:, j] >= target_temperature)[0]

        if len(idx) == 0:
            continue

        i = int(idx[0])

        if i == 0:
            out[j] = z[0]
            continue

        T0 = T[i - 1, j]
        T1 = T[i, j]

        f = (target_temperature - T0) / (T1 - T0 + 1.0e-12)
        out[j] = z[i - 1] + f * (z[i] - z[i - 1])

    return out


def plume_heated_lab(T, T_reference, z, p: ModelParams):
    """
    Track plume-driven thermal erosion of the LAB while preventing numerical
    return-flow cooling from being misinterpreted as hundreds of kilometres
    of instantaneous lithospheric thickening.
    """

    T_for_lab = T_reference + np.maximum(T - T_reference, 0.0)

    return first_isotherm_depth(
        T_for_lab,
        z,
        p.lab_temperature_c,
    )


# ============================================================
# MELTING PROXY
# ============================================================

def melt_fraction_katz_proxy(T, z, lab):
    """
    Simplified dry-peridotite melting proxy based on Katz et al. (2003).

    P in GPa:
        Tsolidus = 1085.7 + 132.9 P - 5.1 P²
        Tliquidus = 1475 + 80 P - 3.2 P²

    This is intentionally a reduced-order classroom proxy, not a full
    polybaric fractional-melting calculation.
    """

    depth = np.repeat(z[:, None], T.shape[1], axis=1)

    P = RHO_MANTLE * GRAVITY * depth * 1000.0 / 1.0e9

    Tsolidus = 1085.7 + 132.9 * P - 5.1 * P**2
    Tliquidus = 1475.0 + 80.0 * P - 3.2 * P**2

    theta = np.clip(
        (T - Tsolidus) / np.maximum(Tliquidus - Tsolidus, 1.0),
        0.0,
        1.0,
    )

    F = theta**1.5

    # Melting is only counted beneath the thermal LAB and within the intended
    # pressure range of this simplified parameterization.
    F[depth < lab[None, :]] = 0.0
    F[P > 6.0] = 0.0

    return F


# ============================================================
# LAGRANGIAN TRACERS
# ============================================================

def sample_velocity_at_particles(u, w, px, pz, x, z):
    xi = (px - x[0]) / (x[1] - x[0])
    zi = (pz - z[0]) / (z[1] - z[0])

    us = map_coordinates(u, [zi, xi], order=1, mode="nearest")
    ws = map_coordinates(w, [zi, xi], order=1, mode="nearest")

    return us, ws


def reseed_particles(mask, px, pz, rng, p: ModelParams):
    count = int(np.sum(mask))

    if count == 0:
        return

    px[mask] = p.plume_x_km + rng.normal(
        0.0,
        p.plume_radius_km * 0.40,
        count,
    )

    pz[mask] = p.depth_km - rng.uniform(5.0, 25.0, count)


# ============================================================
# SIMULATION
# ============================================================

@st.cache_data(show_spinner=False, max_entries=10)
def simulate_case(case: str, p: ModelParams):
    """Run one dynamic oceanic or continental plume experiment."""

    x = np.linspace(0.0, p.width_km, p.nx)
    z = np.linspace(0.0, p.depth_km, p.nz)

    dx = x[1] - x[0]
    dz = z[1] - z[0]

    poisson_solve, nzi, nxi = build_poisson_solver(
        p.nx,
        p.nz,
        dx,
        dz,
    )

    if case == "Oceanic":
        T_reference, lab_reference = oceanic_background_temperature(x, z, p)
        plate_speed = p.oceanic_plate_speed_km_myr
    elif case == "Continental":
        T_reference, lab_reference = continental_background_temperature(x, z, p)
        plate_speed = p.continental_plate_speed_km_myr
    else:
        raise ValueError("case must be 'Oceanic' or 'Continental'")

    X, Z = np.meshgrid(x, z)

    # Initial hot plume head near the lower boundary.
    initial_head = (
        p.plume_excess_temperature_c
        * np.exp(
            -0.5 * ((X - p.plume_x_km) / p.plume_radius_km) ** 2
            -0.5
            * (
                (Z - (p.depth_km - 70.0))
                / (1.05 * p.plume_radius_km)
            )
            ** 2
        )
    )

    T = T_reference + initial_head

    # Continuous basal thermal source.
    basal_source = np.exp(
        -0.5 * ((x - p.plume_x_km) / p.plume_radius_km) ** 2
    )

    # Deterministic Lagrangian particles so reruns are reproducible.
    rng = np.random.default_rng(17 if case == "Oceanic" else 23)

    px = p.plume_x_km + rng.normal(
        0.0,
        p.plume_radius_km * 0.40,
        p.tracer_count,
    )
    pz = p.depth_km - rng.uniform(5.0, 25.0, p.tracer_count)

    output_times = np.linspace(0.0, p.duration_myr, p.output_frames)
    next_output = 0

    time_history = []
    T_history = []
    u_history = []
    w_history = []
    lab_history = []
    melt_history = []
    uplift_history = []
    melt_area_history = []
    max_speed_history = []
    particle_x_history = []
    particle_z_history = []

    t = 0.0

    def record_state(current_time, u, w):
        lab_dynamic = plume_heated_lab(T, T_reference, z, p)
        melt = melt_fraction_katz_proxy(T, z, lab_dynamic)

        positive_anomaly = np.maximum(T - T_reference, 0.0)

        # Thermal isostatic-uplift proxy: alpha * integral(DeltaT dz).
        uplift_m = (
            ALPHA
            * np.trapezoid(positive_anomaly, z, axis=0)
            * 1000.0
        )

        uplift_m = gaussian_filter1d(uplift_m, sigma=1.0)

        melt_area = float(np.sum(melt) * dx * dz)
        max_speed = float(np.max(np.hypot(u, w)))

        time_history.append(float(current_time))
        T_history.append(T.astype(np.float32).copy())
        u_history.append(u.astype(np.float32).copy())
        w_history.append(w.astype(np.float32).copy())
        lab_history.append(lab_dynamic.astype(np.float32).copy())
        melt_history.append(melt.astype(np.float32).copy())
        uplift_history.append(uplift_m.astype(np.float32).copy())
        melt_area_history.append(melt_area)
        max_speed_history.append(max_speed)
        particle_x_history.append(px.astype(np.float32).copy())
        particle_z_history.append(pz.astype(np.float32).copy())

    # Initial dynamic field and first output.
    u, w, _ = solve_dynamic_velocity(
        T,
        T_reference,
        x,
        z,
        lab_reference,
        plate_speed,
        poisson_solve,
        nzi,
        nxi,
        p,
    )

    record_state(t, u, w)
    next_output = 1

    while t < p.duration_myr - 1.0e-12:
        # IMPORTANT: the flow field is recomputed from the CURRENT temperature
        # field every time step. This is the key difference from the previous
        # static-arrow version.
        u, w, _ = solve_dynamic_velocity(
            T,
            T_reference,
            x,
            z,
            lab_reference,
            plate_speed,
            poisson_solve,
            nzi,
            nxi,
            p,
        )

        max_u = max(float(np.max(np.abs(u))), 1.0e-8)
        max_w = max(float(np.max(np.abs(w))), 1.0e-8)

        dt = min(
            p.dt_max_myr,
            0.35 * dx / max_u,
            0.35 * dz / max_w,
            0.20 * min(dx, dz) ** 2 / p.thermal_diffusivity_km2_myr,
            p.duration_myr - t,
        )

        adv = upwind_advection(T, u, w, dx, dz)
        diff = p.thermal_diffusivity_km2_myr * laplacian(T, dx, dz)

        T = T + dt * (-adv + diff)

        # Boundary conditions
        T[0, :] = p.surface_temperature_c
        T[:, 0] = T[:, 1]
        T[:, -1] = T[:, -2]

        T[-1, :] = (
            T_reference[-1, :]
            + p.plume_excess_temperature_c * basal_source
        )

        # Conservative safety cap for the reduced-order model.
        T = np.clip(T, p.surface_temperature_c, 2100.0)

        # Advect Lagrangian tracer particles with the same instantaneous field.
        us, ws = sample_velocity_at_particles(u, w, px, pz, x, z)
        px += us * dt
        pz += ws * dt

        invalid = (
            (px < 0.0)
            | (px > p.width_km)
            | (pz < 5.0)
            | (pz > p.depth_km)
        )

        reseed_particles(invalid, px, pz, rng, p)

        t += dt

        # Record every requested output time crossed by the adaptive step.
        while (
            next_output < p.output_frames
            and t >= output_times[next_output] - 1.0e-10
        ):
            # Recompute velocity at the newly updated state so displayed arrows
            # correspond exactly to the displayed temperature field.
            u_display, w_display, _ = solve_dynamic_velocity(
                T,
                T_reference,
                x,
                z,
                lab_reference,
                plate_speed,
                poisson_solve,
                nzi,
                nxi,
                p,
            )

            record_state(t, u_display, w_display)
            next_output += 1

    return {
        "case": case,
        "x": x,
        "z": z,
        "T_reference": T_reference.astype(np.float32),
        "lab_reference": lab_reference.astype(np.float32),
        "time": np.asarray(time_history, dtype=float),
        "temperature": np.asarray(T_history, dtype=np.float32),
        "u": np.asarray(u_history, dtype=np.float32),
        "w": np.asarray(w_history, dtype=np.float32),
        "lab": np.asarray(lab_history, dtype=np.float32),
        "melt": np.asarray(melt_history, dtype=np.float32),
        "uplift_m": np.asarray(uplift_history, dtype=np.float32),
        "melt_area_km2": np.asarray(melt_area_history, dtype=float),
        "max_speed_km_myr": np.asarray(max_speed_history, dtype=float),
        "particle_x": np.asarray(particle_x_history, dtype=np.float32),
        "particle_z": np.asarray(particle_z_history, dtype=np.float32),
    }


# ============================================================
# FIGURE
# ============================================================

def make_dynamic_figure(oceanic, continental, p: ModelParams, frame_index: int):
    """Create the presentation-ready four-panel figure for one time frame."""

    fig = plt.figure(figsize=(13.3, 7.6))

    # Dedicated colorbar column: it can no longer overlap the continental map.
    gs = fig.add_gridspec(
        2,
        3,
        width_ratios=[1.0, 1.0, 0.035],
        height_ratios=[1.0, 0.72],
        left=0.065,
        right=0.955,
        bottom=0.115,
        top=0.905,
        wspace=0.20,
        hspace=0.35,
    )

    ax_o = fig.add_subplot(gs[0, 0])
    ax_c = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    ax_uplift = fig.add_subplot(gs[1, 0])
    ax_melt = fig.add_subplot(gs[1, 1])

    map_axes = [ax_o, ax_c]
    results = [oceanic, continental]
    titles = ["Oceanic lithosphere", "Continental lithosphere"]
    panel_letters = ["a", "b"]

    im = None

    for ax, result, title, letter in zip(
        map_axes,
        results,
        titles,
        panel_letters,
    ):
        x = result["x"]
        z = result["z"]

        T = result["temperature"][frame_index]
        anomaly = np.maximum(T - result["T_reference"], 0.0)

        u = result["u"][frame_index]
        w = result["w"][frame_index]
        lab = result["lab"][frame_index]
        melt = result["melt"][frame_index]

        im = ax.pcolormesh(
            x,
            z,
            anomaly,
            shading="auto",
            cmap="inferno",
            vmin=0.0,
            vmax=p.plume_excess_temperature_c,
            rasterized=True,
        )

        # Dynamic LAB, recalculated from the current thermal field.
        ax.plot(
            x,
            lab,
            color="white",
            linewidth=2.0,
            zorder=8,
        )

        # Direct label avoids an overlapping legend inside the data panel.
        label_x = 0.04 * p.width_km
        label_j = int(np.argmin(np.abs(x - label_x)))
        ax.text(
            label_x,
            float(lab[label_j]) - 12.0,
            "thermal LAB",
            color="white",
            fontsize=7.5,
            ha="left",
            va="bottom",
            zorder=9,
        )

        # Melt contours, only when present.
        if float(np.max(melt)) >= 0.02:
            cs = ax.contour(
                x,
                z,
                melt,
                levels=[0.02, 0.05, 0.10, 0.20],
                colors="#7CFC00",
                linewidths=0.75,
                alpha=0.95,
                zorder=7,
            )
            ax.clabel(
                cs,
                fmt=lambda v: f"F={v:.02f}",
                fontsize=6.3,
                inline=True,
            )

        # Instantaneous dynamic velocity vectors.
        # Arrow length is the displacement over 0.35 Myr, so direction AND
        # length vary from frame to frame while anchor points remain Eulerian.
        sx = 9
        sz = 6
        displacement_scale_myr = 0.35

        ax.quiver(
            x[::sx],
            z[::sz],
            u[::sz, ::sx] * displacement_scale_myr,
            w[::sz, ::sx] * displacement_scale_myr,
            angles="xy",
            scale_units="xy",
            scale=1.0,
            color="#69D2E7",
            alpha=0.72,
            width=0.0022,
            headwidth=3.2,
            headlength=4.0,
            headaxislength=3.6,
            zorder=6,
        )

        # Lagrangian particles move physically from frame to frame and make
        # the flow motion visually obvious during Streamlit animation.
        ax.scatter(
            result["particle_x"][frame_index],
            result["particle_z"][frame_index],
            s=7,
            facecolors="white",
            edgecolors="none",
            alpha=0.72,
            zorder=10,
        )

        ax.set_xlim(0.0, p.width_km)
        ax.set_ylim(p.depth_km, 0.0)
        ax.set_xlabel("Distance (km)")
        ax.set_ylabel("Depth (km)")
        ax.set_title(title, pad=7)

        ax.text(
            -0.055,
            1.035,
            letter,
            transform=ax.transAxes,
            fontsize=12,
            fontweight="bold",
        )

        ax.set_facecolor("black")

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Temperature anomaly (°C)", rotation=90, labelpad=8)

    # Bottom-left: current thermal-uplift profiles.
    x = oceanic["x"]
    ax_uplift.plot(
        x,
        oceanic["uplift_m"][frame_index],
        linewidth=2.0,
        label="Oceanic",
    )
    ax_uplift.plot(
        x,
        continental["uplift_m"][frame_index],
        linewidth=2.0,
        label="Continental",
    )
    ax_uplift.axhline(0.0, color="0.55", linewidth=0.7)
    ax_uplift.set_xlabel("Distance (km)")
    ax_uplift.set_ylabel("Thermal uplift proxy (m)")
    ax_uplift.set_title("Instantaneous surface response")
    ax_uplift.text(
        -0.055,
        1.035,
        "c",
        transform=ax_uplift.transAxes,
        fontsize=12,
        fontweight="bold",
    )

    uplift_max = max(
        float(np.max(oceanic["uplift_m"])),
        float(np.max(continental["uplift_m"])),
        1.0,
    )
    ax_uplift.set_ylim(-0.04 * uplift_max, 1.10 * uplift_max)

    # Bottom-right: only draw the history up to the CURRENT frame.
    # This makes the time-series panel visibly grow during animation.
    n = frame_index + 1

    ax_melt.plot(
        oceanic["time"][:n],
        oceanic["melt_area_km2"][:n],
        linewidth=2.0,
        label="Oceanic",
    )
    ax_melt.plot(
        continental["time"][:n],
        continental["melt_area_km2"][:n],
        linewidth=2.0,
        label="Continental",
    )

    current_time = float(oceanic["time"][frame_index])
    ax_melt.axvline(
        current_time,
        color="0.45",
        linestyle="--",
        linewidth=0.8,
    )

    ax_melt.set_xlim(0.0, p.duration_myr)

    melt_max = max(
        float(np.max(oceanic["melt_area_km2"])),
        float(np.max(continental["melt_area_km2"])),
        1.0,
    )
    ax_melt.set_ylim(-0.02 * melt_max, 1.10 * melt_max)

    ax_melt.set_xlabel("Time (Myr)")
    ax_melt.set_ylabel("2-D melt-area proxy (km²)")
    ax_melt.set_title("Decompression-melting response")
    ax_melt.text(
        -0.055,
        1.035,
        "d",
        transform=ax_melt.transAxes,
        fontsize=12,
        fontweight="bold",
    )

    # One figure-level legend BELOW the plots: never on top of model output.
    handles = [
        Line2D([0], [0], color="#1f77b4", linewidth=2.2, label="Oceanic"),
        Line2D([0], [0], color="#ff7f0e", linewidth=2.2, label="Continental"),
        Line2D(
            [0],
            [0],
            color="white",
            marker="o",
            markerfacecolor="0.25",
            markeredgecolor="none",
            linestyle="none",
            label="Lagrangian mantle tracer",
        ),
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.025),
        ncol=3,
        frameon=False,
    )

    fig.suptitle(
        f"Dynamic plume–lithosphere interaction   |   t = {current_time:.2f} Myr",
        fontsize=12.5,
        y=0.965,
    )

    return fig


# ============================================================
# STREAMLIT UI
# ============================================================

def main():
    st.title("Dynamic mantle plume–lithosphere interaction")

    st.caption(
        "A reduced-order 2-D thermo-mechanical teaching model with an "
        "evolving buoyancy-driven flow field, dynamic thermal LAB, moving "
        "Lagrangian tracers, decompression-melting proxy and thermal-uplift proxy."
    )

    st.sidebar.header("Model parameters")

    st.sidebar.subheader("Mantle plume")

    plume_delta_t = st.sidebar.slider(
        "Plume excess temperature (°C)",
        150,
        500,
        350,
        10,
    )

    plume_radius = st.sidebar.slider(
        "Plume radius (km)",
        40,
        140,
        75,
        5,
    )

    viscosity_log10 = st.sidebar.slider(
        "log10 mantle viscosity (Pa s)",
        20.3,
        21.7,
        21.0,
        0.05,
    )

    st.sidebar.subheader("Oceanic lithosphere")

    ocean_age = st.sidebar.slider(
        "Oceanic plate age (Ma)",
        10,
        150,
        70,
        5,
    )

    ocean_speed = st.sidebar.slider(
        "Oceanic plate speed (mm yr⁻¹)",
        0,
        100,
        50,
        5,
    )

    st.sidebar.subheader("Continental lithosphere")

    cont_base = st.sidebar.slider(
        "Background LAB depth (km)",
        80,
        160,
        120,
        5,
    )

    root_amplitude = st.sidebar.slider(
        "Cratonic-root amplitude (km)",
        0,
        120,
        80,
        5,
    )

    root_width = st.sidebar.slider(
        "Cratonic-root width (km)",
        120,
        450,
        250,
        10,
    )

    root_offset = st.sidebar.slider(
        "Root-centre offset from plume (km)",
        -450,
        450,
        250,
        25,
    )

    cont_speed = st.sidebar.slider(
        "Continental plate speed (mm yr⁻¹)",
        0,
        30,
        5,
        1,
    )

    with st.sidebar.expander("Numerical controls"):
        duration = st.slider(
            "Simulation duration (Myr)",
            8,
            35,
            20,
            1,
        )

        output_frames = st.slider(
            "Stored animation frames",
            31,
            81,
            61,
            10,
        )

        diffusivity = st.slider(
            "Thermal diffusivity (10⁻⁶ m² s⁻¹)",
            0.7,
            1.3,
            1.0,
            0.1,
        )

    kappa_km2_myr = (
        diffusivity
        * 1.0e-6
        * SEC_PER_MYR
        / 1.0e6
    )

    p = ModelParams(
        thermal_diffusivity_km2_myr=float(kappa_km2_myr),
        viscosity_pa_s=float(10.0**viscosity_log10),
        plume_radius_km=float(plume_radius),
        plume_excess_temperature_c=float(plume_delta_t),
        oceanic_age_ma=float(ocean_age),
        oceanic_plate_speed_km_myr=float(ocean_speed),
        continental_base_lab_km=float(cont_base),
        cratonic_root_amplitude_km=float(root_amplitude),
        cratonic_root_center_km=float(900.0 + root_offset),
        cratonic_root_width_km=float(root_width),
        continental_plate_speed_km_myr=float(cont_speed),
        duration_myr=float(duration),
        output_frames=int(output_frames),
    )

    with st.spinner("Solving the evolving oceanic and continental flow fields..."):
        oceanic = simulate_case("Oceanic", p)
        continental = simulate_case("Continental", p)

    st.subheader("Model diagnostics")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Initial oceanic LAB",
        f"{oceanic['lab_reference'][0]:.0f} km",
    )

    m2.metric(
        "Maximum continental LAB",
        f"{np.max(continental['lab_reference']):.0f} km",
    )

    m3.metric(
        "Peak oceanic flow speed",
        f"{np.max(oceanic['max_speed_km_myr']):.1f} km Myr⁻¹",
    )

    m4.metric(
        "Peak continental flow speed",
        f"{np.max(continental['max_speed_km_myr']):.1f} km Myr⁻¹",
    )

    with st.expander("Governing equations and model assumptions"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Thermal advection–diffusion**")
            st.latex(
                r"\frac{\partial T}{\partial t}+\mathbf{u}\cdot\nabla T="
                r"\kappa\nabla^2T"
            )

        with c2:
            st.markdown("**Dynamic buoyancy-driven flow**")
            st.latex(
                r"\eta\nabla^2\omega=\rho\alpha g\frac{\partial T'}{\partial x},"
                r"\qquad \nabla^2\psi=-\omega"
            )

        with c3:
            st.markdown("**Streamfunction velocity**")
            st.latex(
                r"u=\frac{\partial\psi}{\partial z},\qquad "
                r"w=-\frac{\partial\psi}{\partial x}"
            )

        st.info(
            "This remains a reduced-order classroom model: it dynamically "
            "recomputes a constant-viscosity Boussinesq flow response, but it "
            "does not solve the full variable-viscosity visco-plastic Stokes "
            "system used by ASPECT/I3ELVIS."
        )

    st.subheader("Dynamic comparison")

    frame_index = st.slider(
        "Model time frame",
        min_value=0,
        max_value=len(oceanic["time"]) - 1,
        value=min(30, len(oceanic["time"]) - 1),
        step=1,
        format="%d",
    )

    button_col, speed_col, info_col = st.columns([1.2, 2.0, 3.2])

    with button_col:
        run_animation = st.button(
            "▶ Animate",
            type="primary",
            use_container_width=True,
        )

    with speed_col:
        animation_speed = st.select_slider(
            "Playback speed",
            options=["Slow", "Normal", "Fast"],
            value="Normal",
        )

    with info_col:
        st.caption(
            "Cyan arrows are the instantaneous velocity field; white particles "
            "are Lagrangian mantle tracers and therefore physically move between frames."
        )

    delay = {
        "Slow": 0.18,
        "Normal": 0.08,
        "Fast": 0.035,
    }[animation_speed]

    # IMPORTANT: only ONE plot slot is used. The animation replaces the static
    # frame in place instead of drawing a second animation below it.
    plot_slot = st.empty()
    time_slot = st.empty()

    def draw_frame(i):
        fig = make_dynamic_figure(oceanic, continental, p, int(i))
        plot_slot.pyplot(fig, use_container_width=True)
        plt.close(fig)

        time_slot.caption(
            f"Displayed model time: {oceanic['time'][int(i)]:.2f} Myr"
        )

    draw_frame(frame_index)

    if run_animation:
        for i in range(len(oceanic["time"])):
            draw_frame(i)
            time.sleep(delay)

    st.subheader("Interpretation")

    st.markdown(
        """
- **Oceanic case:** plate motion shears the plume head laterally beneath a comparatively thin thermal lithosphere; plume heating dynamically shallows the thermal LAB and may promote decompression melting.
- **Continental case:** the cratonic root forms a thick, cold, mechanically stiff lid. The evolving buoyancy flow spreads beneath the keel and preferentially redirects hot material toward thinner lithosphere or the craton margin.
- **Moving white tracers:** these are Lagrangian particles advected by the instantaneous velocity field; unlike quiver anchors, their positions change through time and make plume transport visually explicit.
- **Green contours:** simplified melt fraction. The model is intended to show process coupling, not to replace a full thermochemical melting calculation.
        """
    )


if __name__ == "__main__":
    main()
