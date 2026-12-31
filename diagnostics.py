# diagnostics.py
# Vectorized atmospheric dynamics & thermodynamics helpers for BaroClinic AIFS backend.
import numpy as np
import cv2

EARTH_RADIUS = 6371229.0   # m
OMEGA_EARTH = 7.2921e-5    # rad/s
GRAVITY = 9.80665          # m/s^2
R_DRY = 287.05             # J/(kg K)
CP_DRY = 1004.0            # J/(kg K)
L_VAP = 2.501e6            # J/kg
EPS_VAP = 0.62198          # R_dry / R_vap
KAPPA = R_DRY / CP_DRY     # ~0.2859


def smooth_2d(arr, sigma=1.1):
    """Light Gaussian smoothing with cyclic longitude wrap and replicated poles."""
    clean = np.nan_to_num(arr, nan=0.0).astype(np.float32)
    if sigma <= 0:
        return clean
    pad = max(3, min(clean.shape[1] - 1, int(round(sigma * 3.0))))
    padded = np.pad(clean, ((0, 0), (pad, pad)), mode="wrap")
    ksize = pad * 2 + 1
    blurred = cv2.GaussianBlur(padded, (ksize, ksize), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    return blurred[:, pad:-pad]


def grid_metrics(lats_deg, lons_deg):
    """
    Returns (dx, dy, f_coriolis) for a regular lat/lon grid (H, W).
    Handles descending latitudes (90 -> -90) so d/dy always points North.
    """
    lat_rad = np.deg2rad(lats_deg.astype(np.float64))
    dlat_rad = np.gradient(lat_rad)
    dlon_rad = np.deg2rad(np.abs(np.median(np.diff(lons_deg.astype(np.float64)))))

    cos_lat = np.maximum(0.08, np.cos(lat_rad))[:, None]
    dx = EARTH_RADIUS * cos_lat * dlon_rad               # shape (H, 1)
    dy = EARTH_RADIUS * dlat_rad[:, None]                # shape (H, 1), negative if N->S
    f = (2.0 * OMEGA_EARTH * np.sin(lat_rad))[:, None]   # shape (H, 1)
    return dx.astype(np.float32), dy.astype(np.float32), f.astype(np.float32)


def d_dx(arr, dx):
    """Cyclic zonal derivative (zero seam artifact at +-180 deg)."""
    return ((np.roll(arr, -1, axis=-1) - np.roll(arr, 1, axis=-1)) / (2.0 * dx)).astype(np.float32)


def d_dy(arr, dy):
    """Meridional derivative pointing North."""
    return (np.gradient(arr, axis=0) / dy).astype(np.float32)


def compute_relative_vorticity(u_ms, v_ms, lats, lons):
    """
    Relative vorticity zeta = dv/dx - du/dy (s^-1) with cyclic longitude wrap
    and polar cos(lat) guard.
    """
    dx, dy, _ = grid_metrics(lats, lons)
    u = np.nan_to_num(u_ms, nan=0.0).astype(np.float32)
    v = np.nan_to_num(v_ms, nan=0.0).astype(np.float32)
    return (d_dx(v, dx) - d_dy(u, dy)).astype(np.float32)


def compute_relative_humidity(q_kgkg, t_k, level_hpa):
    """
    Computes Relative Humidity (%) from specific humidity q (kg/kg),
    temperature T (K), and pressure level (hPa) using the ECMWF IFS
    mixed-phase water/ice saturation vapor pressure formulation.
    """
    t = np.clip(np.nan_to_num(t_k, nan=273.15), 150.0, 350.0).astype(np.float32)
    q = np.maximum(0.0, np.nan_to_num(q_kgkg, nan=0.0)).astype(np.float32)
    p_pa = float(level_hpa) * 100.0

    es_w = 611.21 * np.exp(17.502 * (t - 273.16) / np.maximum(1.0, t - 32.19))
    es_i = 611.21 * np.exp(22.587 * (t - 273.16) / np.maximum(1.0, t + 0.7))
    alpha = np.clip((t - 250.16) / (273.16 - 250.16), 0.0, 1.0) ** 2
    es = alpha * es_w + (1.0 - alpha) * es_i

    e = (q * p_pa) / np.maximum(1e-8, EPS_VAP + (1.0 - EPS_VAP) * q)
    rh = 100.0 * (e / np.maximum(1e-6, es))
    return np.clip(rh, 0.0, 100.0).astype(np.float32)


def _sat_vp_water(t_k):
    t_c = np.clip(t_k - 273.15, -90.0, 60.0)
    return 611.2 * np.exp((17.67 * t_c) / np.maximum(1.0, t_c + 243.5))


def _sat_mixing_ratio(t_k, p_pa):
    es = _sat_vp_water(t_k)
    return np.clip(EPS_VAP * es / np.maximum(100.0, p_pa - es), 0.0, 0.08)


def _parcel_theta_e_bolton(t_k, td_k, p_pa):
    t_s = np.clip(t_k, 180.0, 340.0)
    td_s = np.minimum(t_s, np.clip(td_k, 160.0, 340.0))
    e = _sat_vp_water(td_s)
    r = np.clip(EPS_VAP * e / np.maximum(100.0, p_pa - e), 0.0, 0.08)
    t_lcl = 56.0 + 1.0 / (
        1.0 / np.maximum(1.0, td_s - 56.0)
        + np.log(t_s / np.maximum(1.0, td_s)) / 800.0
    )
    t_lcl = np.clip(t_lcl, 160.0, t_s)
    p_lcl = p_pa * np.power(t_lcl / t_s, 1.0 / KAPPA)
    th_dl = t_s * np.power(100000.0 / np.maximum(1000.0, p_pa), 0.2854 * (1.0 - 0.28 * r))
    th_e = th_dl * np.exp((3376.0 / np.maximum(100.0, t_lcl) - 2.54) * r * (1.0 + 0.81 * r))
    return th_e, t_lcl, p_lcl, r


def _moist_lapse_dT_dlnp(t_k, p_pa):
    t_s = np.maximum(130.0, t_k)
    rs = _sat_mixing_ratio(t_s, p_pa)
    num = R_DRY * t_s + L_VAP * rs
    den = CP_DRY + (L_VAP * L_VAP * rs * EPS_VAP) / (R_DRY * t_s * t_s)
    return num / den


def compute_mucape(t2m_k, td2m_k, msl_pa, z_sfc, t_dict, q_dict, levels_hpa):
    """
    Vectorized Most-Unstable CAPE (J/kg) derived from surface (2t, 2d, msl, z_sfc)
    and pressure-level (t, q) profiles. Selects the parcel with maximum Bolton theta-e
    in the lowest 300 hPa (including the surface parcel) and integrates virtual
    temperature buoyancy along an RK2 pseudoadiabat, clamped to [0, 10000] J/kg.
    """
    lvls = sorted([int(l) for l in levels_hpa], reverse=True)
    H, W = t2m_k.shape
    t2m = np.clip(np.nan_to_num(t2m_k, nan=273.15), 180.0, 340.0).astype(np.float32)
    td2m = np.minimum(t2m, np.clip(np.nan_to_num(td2m_k, nan=260.0), 160.0, 340.0)).astype(np.float32)
    msl = np.clip(np.nan_to_num(msl_pa, nan=101325.0), 50000.0, 108000.0).astype(np.float32)
    zs = np.nan_to_num(z_sfc, nan=0.0).astype(np.float32) if z_sfc is not None else np.zeros((H, W), dtype=np.float32)

    p_sfc = np.clip(msl * np.exp(-zs / (R_DRY * np.maximum(200.0, t2m))), 45000.0, 108000.0).astype(np.float32)

    best_the, best_tlcl, best_plcl, best_r = _parcel_theta_e_bolton(t2m, td2m, p_sfc)
    best_t0 = t2m.copy()
    best_p0 = p_sfc.copy()

    for l in lvls:
        if l < 500:
            break
        p_pa = float(l) * 100.0
        t_l = np.clip(np.nan_to_num(t_dict[l], nan=273.15), 180.0, 340.0).astype(np.float32)
        q_l = np.maximum(0.0, np.nan_to_num(q_dict[l], nan=0.0)).astype(np.float32)
        e_l = (q_l * p_pa) / np.maximum(1e-8, EPS_VAP + (1.0 - EPS_VAP) * q_l)
        ln_e = np.log(np.maximum(1e-4, e_l / 611.2))
        td_l = np.minimum(t_l, 273.15 + (243.5 * ln_e) / np.maximum(1.0, 17.67 - ln_e))

        the_l, tlcl_l, plcl_l, r_l = _parcel_theta_e_bolton(t_l, td_l, np.full_like(p_sfc, p_pa))
        valid = (p_pa < p_sfc - 1500.0) & (p_pa >= p_sfc - 30000.0) & (the_l > best_the)
        if np.any(valid):
            best_the = np.where(valid, the_l, best_the)
            best_tlcl = np.where(valid, tlcl_l, best_tlcl)
            best_plcl = np.where(valid, plcl_l, best_plcl)
            best_r = np.where(valid, r_l, best_r)
            best_t0 = np.where(valid, t_l, best_t0)
            best_p0 = np.where(valid, p_pa, best_p0)

    cape = np.zeros((H, W), dtype=np.float32)
    p_cur = best_p0.copy()
    t_cur = best_t0.copy()
    prev_buoy = np.zeros((H, W), dtype=np.float32)
    has_prev = np.zeros((H, W), dtype=bool)

    for l in lvls:
        p_next = float(l) * 100.0
        above = p_next < p_cur
        if not np.any(above):
            continue

        t_env = np.clip(np.nan_to_num(t_dict[l], nan=220.0), 150.0, 340.0).astype(np.float32)
        q_env = np.maximum(0.0, np.nan_to_num(q_dict[l], nan=0.0)).astype(np.float32)
        tv_env = t_env * (1.0 + 0.608 * q_env)

        below_lcl = above & (p_next >= best_plcl)
        t_dry = best_t0 * np.power(p_next / np.maximum(1000.0, best_p0), KAPPA)

        cross_lcl = above & (p_cur > best_plcl) & (p_next < best_plcl)
        p_start = np.where(cross_lcl, best_plcl, p_cur)
        t_start = np.where(cross_lcl, best_tlcl, t_cur)

        moist = above & (p_next < best_plcl)
        t_moist = t_start.copy()
        if np.any(moist):
            dlnp = np.log(p_next / np.maximum(100.0, p_start))
            half_dlnp = 0.5 * dlnp
            p_mid1 = p_start * np.exp(0.25 * dlnp)
            p_half = p_start * np.exp(0.5 * dlnp)
            p_mid2 = p_start * np.exp(0.75 * dlnp)

            k1 = _moist_lapse_dT_dlnp(t_moist, p_start)
            t_m1 = t_moist + 0.5 * half_dlnp * k1
            k2 = _moist_lapse_dT_dlnp(t_m1, p_mid1)
            t_moist = t_moist + half_dlnp * k2

            k1 = _moist_lapse_dT_dlnp(t_moist, p_half)
            t_m2 = t_moist + 0.5 * half_dlnp * k1
            k2 = _moist_lapse_dT_dlnp(t_m2, p_mid2)
            t_moist = t_moist + half_dlnp * k2

        t_parcel = np.where(below_lcl, t_dry, np.where(moist, t_moist, t_cur))
        r_parcel = np.where(below_lcl, best_r, _sat_mixing_ratio(t_parcel, p_next))
        tv_parcel = t_parcel * (1.0 + 0.608 * r_parcel)

        buoy = R_DRY * (tv_parcel - tv_env)
        dlnp_pos = np.log(np.maximum(100.0, p_cur) / p_next)

        b0 = np.where(has_prev, prev_buoy, 0.0)
        b1 = buoy
        both_pos = (b0 > 0.0) & (b1 > 0.0)
        cross_up = (b0 <= 0.0) & (b1 > 0.0)
        cross_dn = (b0 > 0.0) & (b1 <= 0.0)

        area = np.zeros_like(cape)
        area = np.where(both_pos, 0.5 * (b0 + b1) * dlnp_pos, area)
        area = np.where(cross_up, 0.5 * b1 * dlnp_pos * (b1 / np.maximum(1e-4, b1 - b0)), area)
        area = np.where(cross_dn, 0.5 * b0 * dlnp_pos * (b0 / np.maximum(1e-4, b0 - b1)), area)

        cape = np.where(above, cape + area, cape)

        t_cur = np.where(above, t_parcel, t_cur)
        p_cur = np.where(above, p_next, p_cur)
        prev_buoy = np.where(above, buoy, prev_buoy)
        has_prev = has_prev | above

    return np.clip(cape, 0.0, 10000.0).astype(np.float32)


def compute_temp_advection_and_frontogenesis(t_k, u_ms, v_ms, lats, lons):
    """
    Returns:
      adv_c_hr:  Temperature advection in C/hr (-V . grad(T) * 3600)
      fronto:    2D Petterssen frontogenesis in K / 100km / 3hr
    """
    dx, dy, _ = grid_metrics(lats, lons)
    t_s = smooth_2d(t_k, sigma=1.1)
    u_s = smooth_2d(u_ms, sigma=1.1)
    v_s = smooth_2d(v_ms, sigma=1.1)

    dT_dx = d_dx(t_s, dx)
    dT_dy = d_dy(t_s, dy)
    adv_c_hr = -(u_s * dT_dx + v_s * dT_dy) * 3600.0

    du_dx = d_dx(u_s, dx)
    du_dy = d_dy(u_s, dy)
    dv_dx = d_dx(v_s, dx)
    dv_dy = d_dy(v_s, dy)

    grad_mag = np.hypot(dT_dx, dT_dy)
    grad_safe = np.maximum(1e-7, grad_mag)

    num = (
        -dT_dx * (du_dx * dT_dx + dv_dx * dT_dy)
        -dT_dy * (du_dy * dT_dx + dv_dy * dT_dy)
    )
    fronto_si = np.where(grad_mag > 1e-6, num / grad_safe, 0.0)
    fronto = fronto_si * 1e5 * 10800.0
    return adv_c_hr.astype(np.float32), fronto.astype(np.float32)


def compute_q_vector(t_k, z_m2s2, level_hpa, lats, lons):
    """
    Computes geostrophic Q-vector magnitude (scaled 1e13) and Q-vector divergence (scaled 1e16).
    Masks the equatorial band (|lat| < 5 deg) to avoid division-by-zero in Coriolis f.
    """
    dx, dy, f = grid_metrics(lats, lons)
    eq_taper = np.clip((np.abs(lats) - 5.0) / 5.0, 0.0, 1.0)[:, None].astype(np.float32)
    f_safe = np.where(np.abs(f) < 1.2e-5, np.where(f >= 0, 1.2e-5, -1.2e-5), f)

    t_s = smooth_2d(t_k, sigma=1.6)
    phi_s = smooth_2d(z_m2s2, sigma=1.6)

    u_g = -(1.0 / f_safe) * d_dy(phi_s, dy) * eq_taper
    v_g = (1.0 / f_safe) * d_dx(phi_s, dx) * eq_taper

    dT_dx = d_dx(t_s, dx)
    dT_dy = d_dy(t_s, dy)
    dug_dx = d_dx(u_g, dx)
    dug_dy = d_dy(u_g, dy)
    dvg_dx = d_dx(v_g, dx)
    dvg_dy = d_dy(v_g, dy)

    p_pa = float(level_hpa) * 100.0
    coef = -(R_DRY / p_pa)
    q1 = coef * (dug_dx * dT_dx + dvg_dx * dT_dy)
    q2 = coef * (dug_dy * dT_dx + dvg_dy * dT_dy)

    q_mag = np.hypot(q1, q2) * 1e13 * eq_taper
    q_div = (d_dx(q1, dx) + d_dy(q2, dy)) * 1e16 * eq_taper
    return q_mag.astype(np.float32), q_div.astype(np.float32)


def compute_ivt_or_layer_transport(q_dict, u_dict, v_dict, levels_hpa, as_mean_gkg_ms=False):
    """
    Trapezoidal pressure integral for Integrated Vapor Transport (kg/m/s):
      IVT = (1/g) * sqrt((integral q u dp)^2 + (integral q v dp)^2)
    If as_mean_gkg_ms=True, returns layer-mean moisture transport in (g/kg)*(m/s).
    """
    lvls = sorted([int(l) for l in levels_hpa], reverse=True)
    if as_mean_gkg_ms:
        q_stack = np.stack([q_dict[l] for l in lvls], axis=0) * 1000.0
        u_stack = np.stack([u_dict[l] for l in lvls], axis=0)
        v_stack = np.stack([v_dict[l] for l in lvls], axis=0)
        return np.hypot(np.mean(q_stack * u_stack, axis=0), np.mean(q_stack * v_stack, axis=0)).astype(np.float32)

    qu_int = np.zeros_like(q_dict[lvls[0]], dtype=np.float32)
    qv_int = np.zeros_like(q_dict[lvls[0]], dtype=np.float32)
    for i in range(len(lvls) - 1):
        p0, p1 = lvls[i], lvls[i + 1]
        dp_pa = float(p0 - p1) * 100.0
        qu_int += 0.5 * (q_dict[p0] * u_dict[p0] + q_dict[p1] * u_dict[p1]) * dp_pa
        qv_int += 0.5 * (q_dict[p0] * v_dict[p0] + q_dict[p1] * v_dict[p1]) * dp_pa

    return (np.hypot(qu_int, qv_int) / GRAVITY).astype(np.float32)


def compute_kuchera_slr(t_levels_dict):
    """
    Kuchera Snow-to-Liquid Ratio from max temperature (K) in the lowest ~500mb (1000..500 hPa).
    """
    t_max = np.maximum.reduce([np.nan_to_num(arr, nan=273.15) for arr in t_levels_dict.values()])
    slr = np.where(
        t_max > 271.16,
        np.maximum(5.0, 12.0 + 2.0 * (271.16 - t_max)),
        np.minimum(30.0, 12.0 + (271.16 - t_max))
    )
    return slr.astype(np.float32)


def compute_saturated_theta_e(t_k, p_hpa):
    """Saturated equivalent potential temperature theta_e* (K)."""
    t_s = np.clip(np.nan_to_num(t_k, nan=273.15), 160.0, 340.0)
    p_pa = float(p_hpa) * 100.0
    theta = t_s * ((1000.0 / float(p_hpa)) ** KAPPA)
    es = 611.2 * np.exp((17.67 * (t_s - 273.15)) / np.maximum(1.0, t_s - 29.65))
    ws = 0.622 * es / np.maximum(100.0, p_pa - es)
    ws = np.clip(ws, 0.0, 0.08)
    return (theta * np.exp((L_VAP * ws) / (CP_DRY * t_s))).astype(np.float32)


def compute_layer_sepv(t_bot, u_bot, v_bot, p_bot, t_top, u_top, v_top, p_top, lats, lons):
    """
    Saturated Equivalent Potential Vorticity (SEPV) in PVU for a pressure layer [p_bot, p_top].
    """
    dx, dy, f = grid_metrics(lats, lons)
    dp_pa = float(p_top - p_bot) * 100.0

    te_bot = smooth_2d(compute_saturated_theta_e(t_bot, p_bot), sigma=1.2)
    te_top = smooth_2d(compute_saturated_theta_e(t_top, p_top), sigma=1.2)
    te_mid = 0.5 * (te_bot + te_top)

    u_mid = smooth_2d(0.5 * (u_bot + u_top), sigma=1.2)
    v_mid = smooth_2d(0.5 * (v_bot + v_top), sigma=1.2)

    du_dp = (smooth_2d(u_top, 1.2) - smooth_2d(u_bot, 1.2)) / dp_pa
    dv_dp = (smooth_2d(v_top, 1.2) - smooth_2d(v_bot, 1.2)) / dp_pa
    dte_dp = (te_top - te_bot) / dp_pa
    dte_dx = d_dx(te_mid, dx)
    dte_dy = d_dy(te_mid, dy)

    zeta = d_dx(v_mid, dx) - d_dy(u_mid, dy)
    abs_vort = f + zeta

    sepv = -GRAVITY * (du_dp * dte_dy - dv_dp * dte_dx + abs_vort * dte_dp) * 1e6
    return np.clip(sepv, -20.0, 20.0).astype(np.float32)


def compute_2pvu_theta(t_dict, u_dict, v_dict, levels_hpa, lats, lons, target_pvu=2.0):
    """
    Finds the dynamic tropopause (|PV| = 2.0 PVU) across upper pressure levels
    using full pressure-coordinate Ertel PV (including the baroclinic tilting term)
    and searches top-down so tropopause folds match standard dynamic tropopause maps.
    Interpolates Potential Temperature theta (K), clamped to [170, 550] K.
    """
    dx, dy, f = grid_metrics(lats, lons)
    lvls = sorted([int(l) for l in levels_hpa], reverse=True)
    n_lvl = len(lvls)
    H, W = lats.shape[0], lons.shape[0]

    p_pa = np.array([l * 100.0 for l in lvls], dtype=np.float32)
    u_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    v_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    theta_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    abs_vort_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    dtheta_dx_3d = np.zeros((n_lvl, H, W), dtype=np.float32)
    dtheta_dy_3d = np.zeros((n_lvl, H, W), dtype=np.float32)

    for i, l in enumerate(lvls):
        t_s = smooth_2d(t_dict[l], sigma=0.7)
        u_s = smooth_2d(u_dict[l], sigma=0.7)
        v_s = smooth_2d(v_dict[l], sigma=0.7)
        u_3d[i] = u_s
        v_3d[i] = v_s
        theta_3d[i] = t_s * ((1000.0 / float(l)) ** KAPPA)
        abs_vort_3d[i] = f + (d_dx(v_s, dx) - d_dy(u_s, dy))
        dtheta_dx_3d[i] = d_dx(theta_3d[i], dx)
        dtheta_dy_3d[i] = d_dy(theta_3d[i], dy)

    dtheta_dp = np.gradient(theta_3d, p_pa, axis=0)
    du_dp = np.gradient(u_3d, p_pa, axis=0)
    dv_dp = np.gradient(v_3d, p_pa, axis=0)

    pv_3d = np.abs(
        -GRAVITY * (du_dp * dtheta_dy_3d - dv_dp * dtheta_dx_3d + abs_vort_3d * dtheta_dp) * 1e6
    )

    out_theta = np.full((H, W), np.nan, dtype=np.float32)
    for i in range(n_lvl - 2, -1, -1):
        pv_hi, pv_lo = pv_3d[i + 1], pv_3d[i]
        th_hi, th_lo = theta_3d[i + 1], theta_3d[i]
        cross = np.isnan(out_theta) & (pv_hi >= target_pvu) & (pv_lo < target_pvu)
        if np.any(cross):
            frac = (pv_hi[cross] - target_pvu) / np.maximum(1e-4, pv_hi[cross] - pv_lo[cross])
            out_theta[cross] = th_hi[cross] + np.clip(frac, 0.0, 1.0) * (th_lo[cross] - th_hi[cross])

    out_theta = np.where(np.isnan(out_theta) & (pv_3d[0] >= target_pvu), theta_3d[0], out_theta)
    out_theta = np.where(np.isnan(out_theta), theta_3d[-1], out_theta)
    return np.clip(out_theta, 170.0, 550.0).astype(np.float32)
