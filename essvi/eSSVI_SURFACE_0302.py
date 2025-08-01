import math  
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import least_squares, minimize_scalar
import scipy.optimize
from scipy.interpolate import CubicSpline


#######
#data preprocess
import pandas as pd
import numpy as np
import math
from scipy.optimize import least_squares
from collections import defaultdict

def filter_atm_otm_options(df, stock_price, itm_threshold=0.01, otm_threshold=0.5):
    """
    Filters out deep ITM options, leaving only ATM and OTM options.
    
    :param df: DataFrame containing options data
    :param stock_price: Current stock price
    :param itm_threshold: Maximum percentage distance for an option to be considered deep ITM
    :param otm_threshold: Maximum percentage distance for an option to be considered OTM (relative to stock price)
    
    :return: DataFrame with only ATM and OTM options
    """
    # Define the thresholds
    max_in_the_money = stock_price * (1 - itm_threshold)  # For call options, strike <= max_in_the_money
    max_out_of_the_money = stock_price * (1 + otm_threshold)  # For call options, strike >= max_out_of_the_money
    
    # Filter ATM and OTM options (ATM within a small threshold around stock price)
    df_filtered = df[
        (df['strike_price'] >= max_in_the_money) &  # No deep ITM options
        (df['strike_price'] <= max_out_of_the_money)  # No deep OTM options
    ]
    
    return df_filtered

def preprocess_data(input_path, start_maturity, end_maturity, S0):
    # Load input data
    input_data = pd.read_csv(input_path)
    
    # Filter relevant rows based on input conditions
    df = input_data[
        (input_data['expiry_date_distance'] >= start_maturity) & 
        (input_data['expiry_date_distance'] <= end_maturity) & 
        (input_data['strike_price'] >= S0) & 
        (input_data['strike_price'] <= S0 * 1.5)
    ]
    
    # Filter ATM and OTM options
    #ATM OTM THRESHOLD
    df = filter_atm_otm_options(df, S0,0.01,0.5)
    
    return df
###############################################################################
# 1) SSVI/eSSVI and Helper Functions
###############################################################################
###############################################################################
def p_value(rho_im1, rho_i):
    val1 = (1+rho_im1)/(1+rho_i)
    val2 = (1-rho_im1)/(1-rho_i)
    return max(val1, val2)
def compute_forward(S_t, r, q, T):
    val = S_t * math.exp((r - q)*T)

    return val

def discount_factor(r, T):
    """ DF = e^(-r*T). """
    return math.exp(-r*T)

def ssvi_total_variance(k, theta, rho, psi):
    """
    eSSVI total implied variance w(k,T) = 0.5 * [theta + rho*psi*k
        + sqrt((psi*k + theta*rho)**2 + theta**2 * (1-rho**2))].
    """
    inner = (psi*k + theta*rho)**2 + theta**2*(1 - rho**2)
    return 0.5*(theta + rho*psi*k + math.sqrt(inner))

def model_price(K, T, t, S_t, r, q, rho, theta, psi):
    """
    eSSVI-based Black-Scholes call price C(K,T).
    Assumes T>t, discounting, forward, etc.
    """
    T_minus_t = T - t
    if T_minus_t <= 0.0:
        return 0.0

    F_tT = compute_forward(S_t, r, q, T_minus_t)
    DC_T = discount_factor(r, T_minus_t)
    k = math.log(K / F_tT)
    # total variance w(k,T)
    w = ssvi_total_variance(k, theta, rho, psi)

    sigma = math.sqrt(w / T_minus_t)

    d1 = (math.log(F_tT / K) + 0.5*sigma*sigma*T_minus_t)/(sigma*math.sqrt(T_minus_t))
    d2 = d1 - sigma*math.sqrt(T_minus_t)

    def Phi(x):
        return 0.5*(1.0 + math.erf(x / math.sqrt(2.0)))

    return DC_T*(F_tT*Phi(d1) - K*Phi(d2))

def risk_neutral_density(K, T, t, S_t, r, q, rho, theta, psi, delta_K=0.001):
    """
    Numerically approximates the RND via second derivative wrt K.
    """
    C_plus = model_price(K + delta_K, T, t, S_t, r, q, rho, theta, psi)
    C_mid  = model_price(K,         T, t, S_t, r, q, rho, theta, psi)
    C_minus= model_price(K - delta_K, T, t, S_t, r, q, rho, theta, psi)

    second_deriv = (C_plus - 2.0*C_mid + C_minus) / (delta_K**2)

    T_minus_t = T - t
    DC_T = math.exp(-r*T_minus_t)
    f_Q = second_deriv / DC_T
    return f_Q

def risk_neutral_density_k(k, T, t, S_t, r, q, rho, theta, psi, delta_k=0.001):
    """
    Approx. RND in terms of k=ln(K/F).
    """
    T_minus_t = T - t
    F_tT = compute_forward(S_t, r, q, T_minus_t)
    def K_of_k(kval):
        return F_tT*math.exp(kval)

    K_center = K_of_k(k)
    fQ_center = risk_neutral_density(K_center, T, t, S_t, r, q, rho, theta, psi, delta_K=delta_k)
    return fQ_center

###############################################################################
# 2) Interpolate ATM implied vol in total variance space
###############################################################################
def interpolate_iv_in_variance_space(strikes, ivs, forward, T):
    strikes = np.array(strikes)
    ivs = np.array(ivs)
    idx_sort = np.argsort(strikes)
    strikes_sorted = strikes[idx_sort]
    ivs_sorted = ivs[idx_sort]
    w_array = (ivs_sorted**2)*T

    if len(strikes_sorted) == 0:
        return None

    if forward <= strikes_sorted[0]:
        return math.sqrt(w_array[0]/T) if T>0 else 0.0
    if forward >= strikes_sorted[-1]:
        return math.sqrt(w_array[-1]/T) if T>0 else 0.0

    for i in range(len(strikes_sorted)-1):
        K_low, K_high = strikes_sorted[i], strikes_sorted[i+1]
        w_low, w_high = w_array[i], w_array[i+1]
        if K_low <= forward <= K_high:
            if abs(K_high - K_low)<1e-12:
                return math.sqrt(w_low/T) if T>0 else 0.0
            w_forward = w_low + (w_high - w_low)*(forward - K_low)/(K_high - K_low)
            return math.sqrt(w_forward/T) if T>0 else 0.0

    return None

###############################################################################
# 1.1)  Additional Helpers for Interpolating Vol & Computing Vega
###############################################################################

def build_iv_spline(strikes, implied_vols):
    """
    Build a cubic spline interpolator for implied vol vs. strike.
    If your data is limited or you prefer linear, you can use scipy.interpolate.interp1d
    with kind='linear' or similar.

    NOTE: We assume 'strikes' and 'implied_vols' are same length & not empty.
    """
    # Sort strikes to avoid errors in CubicSpline
    sort_idx = np.argsort(strikes)
    K_sorted = strikes[sort_idx]
    iv_sorted = implied_vols[sort_idx]
    spline = CubicSpline(K_sorted, iv_sorted, bc_type='natural')
    return spline

def black_scholes_vega(S0, K, r, q, T, sigma):
    """
    Standard BS vega = e^(-rT) * F0 * sqrt(T) * phi(d1).
    F0 = S0 * e^{(r-q)T}
    """
    if T < 1e-12 or sigma < 1e-12:
        return 0.0
    F0 = S0 * math.exp((r - q)*T)
    disc = math.exp(-r*T)

    d1 = (math.log(F0/K) + 0.5*sigma*sigma*T)/(sigma*math.sqrt(T))
    def phi(x):
        return 1.0/math.sqrt(2.0*math.pi)*math.exp(-0.5*x*x)

    vega_val = disc * F0 * math.sqrt(T) * phi(d1)
    return vega_val
###############################################################################
# 3) eSSVI calibration: compute_thetas, compute_psis, objective
###############################################################################

        
def fGJ(theta, rho_abs):
    return (4.0 * theta)/(1.0 + rho_abs)

def _l2_of_rho(rho_abs):
    """
    Example from the snippet: l2(|ρ|) = tan(acos(-|ρ|)/3) - 1
    Adjust if your formula is different!
    """
    val = math.tan((math.acos(-rho_abs))/3.0) - 1.0
    return val if val>0 else 0.0

def _N(l, rho_abs):
    """
    N(l, ρ) = sqrt(1 - ρ^2 + ρ*l + sqrt(l^2+1)).
    Check your snippet for exact form.
    """
    return math.sqrt((1.0 - rho_abs**2) + rho_abs*l + math.sqrt(l*l + 1.0))

def _dN_dl(l, rho_abs):
    """
    Numeric derivative: d/dl of N(l, ρ).
    We'll do a partial symbolic approach:
      inside = A + sqrt(l^2+1), where A=(1-ρ^2)+ρ*l
      derivative = [ ρ + l/sqrt(l^2+1) ] / [2 sqrt(inside)]
    """
    A = (1.0 - rho_abs**2) + rho_abs*l
    inside = A + math.sqrt(l*l + 1.0)
    dinside = rho_abs + (l / math.sqrt(l*l + 1.0))
    denom = 2.0 * math.sqrt(inside)
    return dinside/denom

def _d2N_dl2(l, rho_abs):
    """
    Second derivative N''(l, ρ). We'll do a small numeric approximation 
    to avoid complicated symbolic expansions.
    """
    eps = 1e-6
    dN_plus  = _dN_dl(l+eps, rho_abs)
    dN_minus = _dN_dl(l-eps, rho_abs)
    return (dN_plus - dN_minus)/(2.0*eps)

def _g2(l, rho_abs):
    """
    g2(l,ρ) = N''(l,ρ) - [ (N'(l,ρ))^2 / (2*N(l,ρ)) ] 
    from snippet eqs.
    """
    Nval = _N(l, rho_abs)
    Np   = _dN_dl(l, rho_abs)
    Npp  = _d2N_dl2(l, rho_abs)
    return Npp - ((Np*Np)/(2.0*Nval))

def _h2(l, rho_abs):
    """
    h2(l,ρ) = [ h(l,ρ) ]^2, 
    where h(l,ρ) might be 
      1 - [ ( l - ρ/sqrt(1-ρ^2) ) * N'(l,ρ ) / ( 2*N(l,ρ) ) ] 
    etc. 
    We'll define a possible version:
    """
    offset=0.0
    try:
        offset = rho_abs / math.sqrt(1.0 - rho_abs*rho_abs)
    except:
        pass
    Nval = _N(l, rho_abs)
    Np   = _dN_dl(l, rho_abs)
    h_val = 1.0 - ((l - offset) * Np)/(2.0*Nval)
    return (h_val*h_val)

def compute_fMM(theta, rho):
    """
    Implementation of the numeric approach for fMM(θ,|ρ|),
    i.e. inf_{l>l2(|ρ|)} [ 4θ sqrt(1-ρ^2)* h^2(l,ρ ) / (θ sqrt(1-ρ^2)*g2(...) - g2(...)) ] 
    or the snippet's eq.
    """
    rho_abs = abs(rho)
    if rho_abs>1.0:
        return float('inf')  # outside typical eSSVI range

    l_min = _l2_of_rho(rho_abs)
    if l_min<0:
        l_min=1e-5

    l_max=50.0  # or something large

    def objective(l):
        num = 4.0 * theta * math.sqrt(1.0 - rho_abs*rho_abs) * _h2(l, rho_abs)
        g2_val = _g2(l, rho_abs)
        denom = (theta*math.sqrt(1.0 - rho_abs*rho_abs)*g2_val) - g2_val
        if denom==0:
            return float('inf') if num>0 else -float('inf')
        return num/denom

    res = scipy.optimize.minimize_scalar(
        objective, 
        bounds=(l_min,l_max),
        method='bounded'
    )
    if not res.success:
        return float('inf')
    return res.fun

def fMM(theta, rho_abs):
    """
    Replaces your old function with the advanced Masset-Mingone approach.
    We'll do:
      fMM(...) = compute_fMM(...)
    Then in f_i(...), we handle sqrt(...) etc.
    """
    return compute_fMM(theta, rho_abs)
def compute_psis(rhos, theta1, a_values, c_values, f_model=fGJ):
 
    def f_i(theta, rho):
        """Compute the no-arbitrage bound f_i for GJ or MM."""
        if f_model == fGJ:
            val_gj = (4.0 * theta) / (1.0 + abs(rho))
            return min(4.0/(1+abs(rho)), math.sqrt(val_gj))
        else:
            val_mm = compute_fMM(theta, abs(rho))
            return min(4.0/(1+abs(rho)), math.sqrt(val_mm))

    N = len(rhos)

    # 1) Build p_values in one pass
    #    We'll store p_values[0] = 1. Then for i=1..N-1, build p_values[i].
    p_values = [1.0]  # FIX: start with 1.0 instead of [1].
    for i in range(1, N):
        p_values.append(
            max(
                (1 + rhos[i - 1]) / (1 + rhos[i]),
                (1 - rhos[i - 1]) / (1 - rhos[i])
            )
        )

    # 2) Build thetas in one pass
    #    thetas[0] = theta1, thetas[i] = thetas[i-1]*p_values[i] + a_values[i].
    thetas = [0.0]*N        # FIX: allocate length N
    thetas[0] = theta1
    for i in range(1, N):
        # FIX: replaced 'theta[i-1]' with 'thetas[i-1]', and
        #      choose a_values[i] or a_values[i-1] depending on your convention.
        thetas[i] = thetas[i - 1] * p_values[i] + a_values[i-1]

    # 3) Build f_values = [ f_i(thetas[i], rhos[i]) ]
    f_values = []
    for i in range(N):
        # FIX: replaced 'thetas[i].rhos[i]' with 'f_i(thetas[i], rhos[i])'
        f_values.append(f_i(thetas[i], rhos[i]))

    # 4) Prepare Apsi, Cpsi, psi arrays
    Apsi = [0.0]*N
    Cpsi = [0.0]*N
    psi  = [0.0]*N

    # 5) Build the product array = cumulative product of p_values
    #    so product[i] = p_values[1] * ... * p_values[i], ignoring p_values[0].
    product = [1.0]*N
    for i in range(1, N):
        product[i] = p_values[i] * product[i - 1]
    
    # 6) Compute Cpsi[0] = min( f_values[i] / product[i], i=0..N-1 )
    #    Then psi[0] = c_values[0]*(Cpsi[0] - Apsi[0]) + Apsi[0]
    base = []
    for i in range(N):
        base.append(f_values[i] / product[i])
    Cpsi[0] = min(base)
    # FIX: you need an actual psi array; do psi[0] = ...
    psi[0] = c_values[0] * (Cpsi[0] - Apsi[0]) + Apsi[0]

    # 7) The main loop: compute Apsi[i], Cpsi[i], psi[i] for i=1..N-1
    for i in range(1, N):

        # (a) slice down 'base' => base = base[i:]   (removing the first i elements)

        base = base[1:]                          # FIX: note this is O(N^2) but we keep your approach

        # (b) divide each element by p_values[i]
        base = [b / p_values[i] for b in base]   # FIX: cannot do 'base = base / p_values[i]' directly

        # (c) build candidate_x = psi[i-1]/thetas[i-1] * thetas[i]
        candidate_x = psi[i - 1] / thetas[i-1] * thetas[i]

        # then do Cpsi[i] = min(candidate_x, all of base)
        # FIX: 'min(candidate_x, base)' wouldn't do what you want.
        #      We need 'min( [candidate_x] + base )'
        Cpsi[i] = min([candidate_x] + base)

        # Apsi[i] = psi[i-1] * p_values[i]
        Apsi[i] = psi[i - 1] * p_values[i]

        # psi[i] = c_values[i]*(Cpsi[i] - Apsi[i]) + Apsi[i]
        # FIX: remove curly braces => Apsi{i} is invalid syntax
        psi[i] = c_values[i] * (Cpsi[i] - Apsi[i]) + Apsi[i]


    return psi, thetas


def calibration_objective(params, market_data, N, maturities, f_choice='GJ'):
    rhos     = params[:N]                        # length N
    theta1   = params[N]                         # single scalar
    a_values = params[N+1 : N+N]               # length N
    c_values = params[N+N:]           # length N
    f_model = fGJ if f_choice == 'GJ' else fMM

    psis, thetas = compute_psis(rhos, theta1, a_values,c_values, f_model=f_model)

    residuals = []
    maturities_list = maturities.tolist()

    for opt in market_data:
        K = opt['K']
        T = opt['T']
        t = opt['t']
        C_mkt = opt['C_mkt']
        S_t = opt['S_t']
        r = opt['r']
        q = opt['q']
        vega = opt['vega'] if opt['vega']>1e-12 else 1.0

        i = maturities_list.index(T)
        rho_i = rhos[i]
        theta_i = thetas[i]
        psi_i = psis[i]

        
        C_model = model_price(K, T, t, S_t, r, q, rho_i, theta_i, psi_i)
        
        res = (C_mkt - C_model)*math.sqrt(1.0/(vega**2))

        residuals.append(res)

    return residuals

###############################################
#####INTERPOLATING AND EXTRAPOLATING###########
###############################################
def build_eSSVI_surface_arbitrage_free(
    T_cal,
    rhos_cal,
    thetas_cal,
    psis_cal,
    t_min=0.1,
    t_max=None,
    time_step=5/98280
    #######IMPORTANT
):
    import numpy as np
    import pandas as pd

    T_cal = np.array(T_cal, dtype=float)
    rhos_cal = np.array(rhos_cal, dtype=float)
    thetas_cal = np.array(thetas_cal, dtype=float)
    psis_cal = np.array(psis_cal, dtype=float)
    N = len(T_cal)
    if not np.all(np.diff(T_cal) > 0):
        raise ValueError("T_cal must be strictly increasing (T_1 < T_2 < ...).")
    if any(len(x) != N for x in [rhos_cal, thetas_cal, psis_cal]):
        raise ValueError("Lengths of rhos_cal, thetas_cal, psis_cal must match T_cal.")

    if t_max is None:
        t_max = T_cal[-1]

    def get_eSSVI_params(t):
        # Left extrapolation
        if t < T_cal[0]:
            T1 = T_cal[0]
            rho1 = rhos_cal[0]
            theta1 = thetas_cal[0]
            psi1 = psis_cal[0]
            if T1 <= 1e-14:
                return rho1, theta1, psi1
            lam = t / T1
            theta_t = lam * theta1
            psi_t   = lam * psi1
            rho_t   = rho1
            return rho_t, theta_t, psi_t

        # Right extrapolation
        if t > T_cal[-1]:
            Tn   = T_cal[-1]
            rhoN = rhos_cal[-1]
            thN  = thetas_cal[-1]
            psN  = psis_cal[-1]
            if N==1:
                return rhoN, thN, psN
            Tnm1     = T_cal[-2]
            thetaNm1 = thetas_cal[-2]
            denom    = Tn - Tnm1
            slope    = 0.0 if denom<1e-14 else (thN - thetaNm1)/denom
            dt       = (t - Tn)
            theta_t  = thN + slope*dt
            if theta_t < 0.0:
                theta_t = 1e-12
            psi_t = psN
            rho_t = rhoN
            return rho_t, theta_t, psi_t

        # Interpolation
        i = np.searchsorted(T_cal, t) - 1
        if i<0:  i=0
        if i>=N-1: i=N-2

        T_i = T_cal[i]
        T_ip1 = T_cal[i+1]
        rho_i, rho_ip1 = rhos_cal[i], rhos_cal[i+1]
        th_i, th_ip1   = thetas_cal[i], thetas_cal[i+1]
        ps_i, ps_ip1   = psis_cal[i], psis_cal[i+1]

        if abs(T_ip1 - T_i) < 1e-14:
            return rho_i, th_i, ps_i

        lam = (t - T_i)/(T_ip1 - T_i)
        theta_t = (1-lam)*th_i + lam*th_ip1
        psi_t   = (1-lam)*ps_i + lam*ps_ip1
        num = (1-lam)*(ps_i*rho_i) + lam*(ps_ip1*rho_ip1)
        if abs(psi_t) < 1e-14:
            rho_t = 0.0
        else:
            rho_t = num/psi_t

        return rho_t, theta_t, psi_t

    t_values = []
    t_current = t_min
    while t_current <= t_max+1e-14:
        t_values.append(t_current)
        t_current += time_step

    records = []
    for t_ in t_values:
        rho_t, theta_t, psi_t = get_eSSVI_params(t_)
        records.append((t_, rho_t, theta_t, psi_t))

    df = pd.DataFrame(records, columns=["t", "rho_t", "theta_t", "psi_t"])
    return df

###############################################################################
# 4) Plot 3D eSSVI Vol Surface
###############################################################################
def plot_eSSVI_3D(
    
    maturity_range,
    rhos,
    thetas,
    psis,
    ssvi_func,
    k_min=-1.0,
    k_max=1.0,
    num_k=50
):
    N = len(maturity_range)
    k_vals = np.linspace(k_min, k_max, num_k)
    vol_surface = np.zeros((N, num_k))

    for i in range(N):
        T_val = maturity_range[i]
        if T_val <= 0.0:
            vol_surface[i, :] = 0.0
            continue
        rho_val = rhos[i]
        theta_val = thetas[i]
        psi_val = psis[i]

        for j, k_val in enumerate(k_vals):
            w_val = ssvi_func(k_val, theta_val, rho_val, psi_val)
            vol_surface[i, j] = math.sqrt(w_val / T_val) if T_val>1e-12 else 0.0

    T_grid, k_grid = np.meshgrid(maturity_range, k_vals, indexing='ij')
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(T_grid, k_grid, vol_surface, cmap='viridis')

    ax.set_xlabel('Maturity T')
    ax.set_ylabel('Log-Moneyness k')
    ax.set_zlabel('Implied Vol σ(k,T)')
    ax.set_title('eSSVI Implied Volatility Surface')
    fig.colorbar(surf, shrink=0.5, aspect=5)
    plt.show()
    return vol_surface,T_grid,k_grid, fig, ax

def plot_eSSVI_total_3D(
    maturity_range,
    rhos,
    thetas,
    psis,
    ssvi_func,
    k_min=-1.0,
    k_max=1.0,
    num_k=50
):
    N = len(maturity_range)
    k_vals = np.linspace(k_min, k_max, num_k)
    vol_surface = np.zeros((N, num_k))

    for i in range(N):
        T_val = maturity_range[i]
        if T_val <= 0.0:
            vol_surface[i, :] = 0.0
            continue
        rho_val = rhos[i]
        theta_val = thetas[i]
        psi_val = psis[i]

        for j, k_val in enumerate(k_vals):
            w_val = ssvi_func(k_val, theta_val, rho_val, psi_val)
            vol_surface[i, j] = w_val if T_val>1e-12 else 0.0

    T_grid, k_grid = np.meshgrid(maturity_range, k_vals, indexing='ij')
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(T_grid, k_grid, vol_surface, cmap='viridis')

    ax.set_xlabel('Maturity T')
    ax.set_ylabel('Log-Moneyness k')
    ax.set_zlabel('Total Variance w(k,T)')
    ax.set_title('eSSVI Total Variance Surface')
    fig.colorbar(surf, shrink=0.5, aspect=5)
    plt.show()
    return vol_surface, fig, ax

#################
#TEST############
def test_eSSVI_surface(rhos, thetas, psis, maturity_range, ssvi_func, k_min=-2.0, k_max=2.0, num_k=200):
    N = len(maturity_range)
    assert len(rhos) == N, "rhos length must match #maturities"
    assert len(thetas) == N, "thetas length must match #maturities"
    assert len(psis) == N, "psis length must match #maturities"

    k_vals = np.linspace(k_min, k_max, num_k)
    vol_surface = np.zeros((N, num_k))

    for i in range(N):
        T_val = maturity_range[i]
        rho_i = rhos[i]
        theta_i = thetas[i]
        psi_i = psis[i]

        assert theta_i >= 0.0, f"Theta negative at i={i}: {theta_i}"
        if i > 0:
            assert thetas[i] >= thetas[i-1], (
                f"theta(T_{i}) < theta(T_{i-1}); violates monotonic total variance"
            )

        if T_val <= 1e-12:
            continue

        for j, k_val in enumerate(k_vals):
            w_val = ssvi_func(k_val, theta_i, rho_i, psi_i)
            sigma = math.sqrt(w_val / T_val) if T_val>0 else 0.0

            assert not np.isnan(sigma), f"NaN in vol at (i={i}, j={j}, k={k_val})"
            assert sigma >= 0.0, f"Negative vol at (i={i}, j={j}, k={k_val}, sigma={sigma})"
            assert sigma < 5.0, f"Vol suspiciously high at (T={T_val}, k={k_val})"

            vol_surface[i, j] = sigma

    print("test_eSSVI_surface passed all checks!")

def compute_option_payoff_and_price(
    K_grid,        # array of stock prices at maturity
    fQ_vals,       # risk-neutral PDF values at each K
    payoff_func,   # a function payoff_func(K) -> payoff
    r,             # risk-free rate
    T,             # time to maturity
    discount=True  # if True, multiply by e^(-rT)
):
    """
    Computes:
        expected_payoff = ∫ payoff_func(K) * fQ_vals(K) dK
        option_price    = e^(-rT) * expected_payoff   (if discount=True)

    Returns (expected_payoff, option_price).
    """
    import numpy as np

    # 1) Evaluate payoff at each K
    payoff_array = np.array([payoff_func(K_) for K_ in K_grid])
    
    # 2) Integrate payoff * fQ(K) over K_grid
    expected_payoff = np.trapz(payoff_array * fQ_vals, x=K_grid)

    # 3) Discount if desired
    if discount:
        option_price = math.exp(-r * T) * expected_payoff
    else:
        option_price = expected_payoff

    return expected_payoff, option_price




def calculate_theta_i(df, maturities_list, S0, r_global, q_global, t0):
    # Build ATM total variance array (theta_i_array)
    theta_i_array = []
    for T_m in maturities_list:
        T_minus_t = T_m - t0
        if T_minus_t <= 0:
            theta_i_array.append(1e-6)
            continue
        F_tT = S0 * math.exp((r_global - q_global) * T_minus_t)
        subset = df[df['expiry_date_distance'] == T_m].copy()
        strikes_array = subset['strike_price'].values
        ivs_array = subset['implied_volatility'].values
        sigma_atm = interpolate_iv_in_variance_space(strikes_array, ivs_array, F_tT, T_minus_t)
        if (sigma_atm is None) or (sigma_atm <= 0):
            sigma_atm = max(ivs_array.mean(), 1e-4)
        theta_i = sigma_atm**2 * T_minus_t
        theta_i_array.append(theta_i)
    return theta_i_array

def initialize_parameters(N, theta_i_array):
    # Initialize parameters for least squares
    rhos_init = [0.0] * N
    c_values_init = [0.5] * N
    theta1_init = theta_i_array[0]
    
    # p_values_init from rhos_init
    p_values_init = [1] * N
    p_values_init[0] = 1
    for i in range(1, N):
        rho_im1 = rhos_init[i-1]
        rho_i = rhos_init[i]
        p_values_init[i] = p_value(rho_im1, rho_i)
    
    # a_values_init
    a_values_init = []
    for i in range(1, N):
        pi = p_values_init[i]
        a_i = theta_i_array[i] - pi * theta_i_array[i - 1]
        a_values_init.append(a_i)
    
    params_init = np.concatenate([rhos_init, [theta1_init], a_values_init, c_values_init])
    return params_init, p_values_init, a_values_init

def create_bounds(N):
    # Define bounds for parameters
    lb_rhos = [-0.999999] * N
    ub_rhos = [0.999999] * N
    lb_theta1 = [1e-8]
    ub_theta1 = [1.0]
    
    lb_a = [1e-8] * (N - 1)
    ub_a = [0.1] * (N - 1)
    
    lb_c = [1e-8] * N
    ub_c = [0.999999] * N
    
    lb = lb_rhos + lb_theta1 + lb_a + lb_c
    ub = ub_rhos + ub_theta1 + ub_a + ub_c
    return lb, ub

def build_market_data(df, maturities_list, S0):
    maturity_spline_map = {}
    # Build implied volatility spline for each maturity
    for T_m in maturities_list:
        subset = df[df['expiry_date_distance'] == T_m].copy()
        strike_array_ = subset['strike_price'].values
        iv_array_ = subset['implied_volatility'].values

        if len(strike_array_) > 3:  # At least 4 points for cubic interpolation
            iv_spline = build_iv_spline(strike_array_, iv_array_)
            maturity_spline_map[T_m] = iv_spline
        else:
            maturity_spline_map[T_m] = None
    
    # Fill market data with interpolated Vega if necessary
    market_data = []
    for idx, row in df.iterrows():
        K = row['strike_price']
        T = row['expiry_date_distance']
        C_mkt = 0.5 * (row['ask_price'] + row['bid_price'])
        S_t = row['stock price']
        r_local = row['risk free interest rate']
        q_local = 0.0
        vega_ = row['vega']
        if (vega_ < 1e-12) and (T > 0):
            # Interpolate vol from the spline
            spline_here = maturity_spline_map[T]
            if spline_here is not None:
                sigma_est = spline_here(K)
                if sigma_est < 0: sigma_est = 0
                if sigma_est > 5: sigma_est = 5   # Clamp
                vega_ = black_scholes_vega(S0, K, r_local, q_local, T, sigma_est)
            else:
                vega_ = 1.0  # Fallback if no spline

        opt_dict = {
            'K': K, 'T': T, 't': 0.0,
            'C_mkt': C_mkt,
            'S_t': S_t,
            'r': r_local,
            'q': q_local,
            'vega': vega_
        }
        market_data.append(opt_dict)
    
    return market_data

def calibration_process(market_data, params_init, lb, ub, N, maturities_list):
    # Perform least squares calibration
    result = least_squares(
        calibration_objective,
        x0=params_init,
        bounds=(lb, ub),
        args=(market_data, N, maturities_list, 'GJ'),
        max_nfev=1000,
        ftol=1e-8
    )
    
    return result

def plot_results(maturities_sub, rhos_sub, thetas_sub, psis_sub):
    # Plot results
    plot_eSSVI_total_3D(
        maturity_range=maturities_sub,
        rhos=rhos_sub,
        thetas=thetas_sub,
        psis=psis_sub,
        ssvi_func=ssvi_total_variance,
        k_min=-0.5,
        k_max=0.5,
        num_k=50
    )
    
    plot_eSSVI_3D(
        maturity_range=maturities_sub,
        rhos=rhos_sub,
        thetas=thetas_sub,
        psis=psis_sub,
        ssvi_func=ssvi_total_variance,
        k_min=-0.5,
        k_max=0.5,
        num_k=50
    )

###LOCAL VOL WITH DUPIRE METHOD
import numpy as np
from scipy.interpolate import griddata
import numpy as np
from scipy.ndimage import gaussian_filter

def robust_local_volatility(implied_vol_surface, maturities, k_vals):
    maturities = np.asarray(maturities)
    k_vals = np.asarray(k_vals)

    T_grid, k_grid = np.meshgrid(maturities, k_vals, indexing='ij')
    w = (implied_vol_surface**2) * T_grid

    # Crucially smooth BEFORE differentiating (explicitly recommended)
    w_smoothed = gaussian_filter(w, sigma=1.5, mode='nearest')

    local_vol_surface = np.full_like(w_smoothed, np.nan)

    for i in range(1, len(maturities)-1):
        for j in range(1, len(k_vals)-1):

            # Stable explicit derivatives clearly computed
            dw_dT = (w_smoothed[i+1, j] - w_smoothed[i-1, j]) / (maturities[i+1] - maturities[i-1])

            dk_forward = k_vals[j+1] - k_vals[j]
            dk_backward = k_vals[j] - k_vals[j-1]

            dw_dk_forward = (w_smoothed[i, j+1] - w_smoothed[i, j]) / dk_forward
            dw_dk_backward = (w_smoothed[i, j] - w_smoothed[i, j-1]) / dk_backward
            dw_dk = 0.5 * (dw_dk_forward + dw_dk_backward)

            d2w_dk2 = (dw_dk_forward - dw_dk_backward) / (0.5 * (dk_forward + dk_backward))

            # Dupire's denominator explicitly stabilized
            denom = 1 - (k_vals[j]/w_smoothed[i, j])*dw_dk \
                      + 0.25*(-0.25 - 1/w_smoothed[i, j] + (k_vals[j]**2)/(w_smoothed[i, j]**2))*dw_dk**2 \
                      + 0.5*d2w_dk2

            # Explicit numerical checks (industry practice)
            if denom > 1e-8 and dw_dT > 1e-8:
                local_vol_surface[i, j] = np.sqrt(dw_dT / denom)

    # Post-process smoothing (explicitly industry-standard)
    local_vol_surface_final = gaussian_filter(local_vol_surface, sigma=1.0, mode='nearest')

    return local_vol_surface_final

def plot_local_volatility(k_vals, maturities, local_vol_surface):
    """
    Clearly plot the local volatility surface.

    Parameters:
    k_vals (np.ndarray): 1D array of log-moneyness.
    maturities (np.ndarray): 1D array of maturities.
    local_vol_surface (np.ndarray): 2D local volatility surface.
    """
    K_grid, T_grid = np.meshgrid(k_vals, maturities)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # Ensure dimensions align explicitly: maturities (T) on x-axis, log-moneyness (k) on y-axis
    surf = ax.plot_surface(T_grid, K_grid, local_vol_surface, cmap='viridis', edgecolor='none')

    ax.set_xlabel('Maturity T')
    ax.set_ylabel('Log-moneyness k')
    ax.set_zlabel('Local Volatility')
    ax.set_title('Local Volatility Surface')

    fig.colorbar(surf, shrink=0.5, aspect=5)
    plt.show()


from scipy.ndimage import gaussian_filter


# (Rest of your code remains unchanged)
###############################################################################
# 5) MAIN
if __name__ == "__main__":
    output_excel_path = "my_output030901.xlsx"
    input_path = '~/Desktop/US.TSLA1552110121.csv'  # Adjust path
    start_maturity = 0.03
    end_maturity = 0.5
    S0 = pd.read_csv(input_path)['stock price'].iloc[0]

    # Preprocess data
    #include atm otm threshold in this function, it called filter atm otm options which include the atm otm threshold
    df = preprocess_data(input_path, start_maturity, end_maturity, S0)
    print(df)

    # Calculate maturities and thetas
    unique_maturities = np.sort(df['expiry_date_distance'].unique())
    N = len(unique_maturities)
    maturities_list = unique_maturities[:N]
    print(maturities_list)
    

    # Global parameters
    r_global = df['risk free interest rate'].iloc[0]
    q_global = 0.00029
    t0 = 0.0

    # Calculate thetas
    theta_i_array = calculate_theta_i(df, maturities_list, S0, r_global, q_global, t0)

    # Initialize parameters
    params_init, p_values_init, a_values_init = initialize_parameters(N, theta_i_array)

    # Create bounds
    lb, ub = create_bounds(N)

    # Build market data
    market_data = build_market_data(df, maturities_list, S0)
    row_mkt = market_data

    # Perform calibration
    result = calibration_process(market_data, params_init, lb, ub, N, maturities_list)

    # Check calibration result
    if result.success:
        sol = result.x
        rhos_cal = sol[:N]
        theta1_cal = sol[N]
        a_values_cal = sol[N+1 : N+N]
        c_values_cal = sol[N+N :]

        print("Calibration succeeded!")
        print("rhos:", rhos_cal)
        print("theta1:", theta1_cal)
        print("a_values:", a_values_cal)
        print("c_values:", c_values_cal)

        # Compute psis and thetas
        psis_cal, thetas_cal = compute_psis(rhos_cal, theta1_cal, a_values_cal, c_values_cal, f_model=fGJ)

        print("Thetas:", thetas_cal)
        print("Psis:", psis_cal)


        test_eSSVI_surface(rhos_cal, thetas_cal, psis_cal, maturities_list, ssvi_total_variance)


        # Plot the results
        #plot_results(maturities_list, rhos_cal, thetas_cal, psis_cal)
        
        '''vol_surf = plot_eSSVI_3D(
            maturity_range=maturities_list,
            rhos=rhos_cal,
            thetas=thetas_cal,
            psis=psis_cal,
            ssvi_func=ssvi_total_variance,
            k_min=-0.5,
            k_max=0.5,
            num_k=50
        )'''
        ###########Time_step for interpolation
        df_surface = build_eSSVI_surface_arbitrage_free(
            maturities_list, rhos_cal, thetas_cal, psis_cal,
            t_min=maturities_list[0],
            t_max=maturities_list[-1],
            time_step=1/252
        )
        maturities_sub = df_surface["t"].values
        rhos_sub       = df_surface["rho_t"].values
        thetas_sub     = df_surface["theta_t"].values
        psis_sub       = df_surface["psi_t"].values

        vol_surf,T_grid,k_grid, fig, ax = plot_eSSVI_3D(
            maturity_range=maturities_sub,
            rhos=rhos_sub,
            thetas=thetas_sub,
            psis=psis_sub,
            ssvi_func=ssvi_total_variance,
            k_min=-0.5,
            k_max=0.5,
            num_k=100
        )
        df_vol_surface = pd.DataFrame({
            'Maturity': T_grid.flatten(),
            'Log_Moneyness': k_grid.flatten(),
            'Implied_Volatility': vol_surf.flatten()
        })

        # Save explicitly as Excel for easy checking
        df_vol_surface.to_excel("vol_surface_output.xlsx", index=False)
        k_vals = np.linspace(-0.5, 0.5, 100)

        # Correctly calculated local volatility
        local_vol_surface = robust_local_volatility(
            implied_vol_surface=vol_surf,
            maturities=maturities_sub,
            k_vals=k_vals
        )

        # Finally, robust plot of local volatility
        
        plot_local_volatility(k_vals, maturities_sub, local_vol_surface)


        # Plot total variance surface

        import pandas as pd

        with pd.ExcelWriter(output_excel_path, engine='openpyxl') as writer:

            for i, T_val in enumerate(maturities_sub):
       
                if T_val <= 0:
                    continue
                
                rows_for_this_maturity = []
                
                for j in range(int(S0)):
                    my_strike = int(S0) + j*0.5

                    K=my_strike
                    rho_i   = rhos_sub[i]
                    theta_i = thetas_sub[i]
                    psi_i   = psis_sub[i]

                    K_min = 0.5 * S0
                    K_max = 1.5 * S0


                    T      = T_val
                    t      = 0.0
                    S_t    = S0
                    r      = r_global
                    q      = q_global
                    rho    = rho_i
                    theta  = theta_i
                    psi    = psi_i
                    K_min  = K_min
                    K_max  = K_max
                    num_K  = 200
                    delta_K= 0.01

                    call_exp = model_price(K, T, t, S_t, r, q, rho_i, theta_i, psi_i)
                    call_price = call_exp
                    
                    subset = df[
                        (df['expiry_date_distance'] == T_val) &
                        (df['strike_price'] == my_strike)
                    ]
                    if not subset.empty:
                        row_mkt = subset.iloc[0]
                        bid_price = row_mkt['bid_price']
                        ask_price = row_mkt['ask_price']
                        
                        # Directly compute mid as (bid+ask)/2
                        mid_price = (bid_price + ask_price) / 2

                        rows_for_this_maturity.append({
                            'Strike': my_strike,
                            'OptionType': 'Call',
                            'ExpectedPayoff': call_exp,
                            'ModelPrice': call_price,
                            'BidPrice': bid_price,
                            'AskPrice': ask_price,
                            'MidPrice': mid_price,
                            'Payoff - Bid': call_exp - bid_price if pd.notnull(ask_price) else float('nan'),
                            'Payoff - Ask': call_exp - ask_price if pd.notnull(ask_price) else float('nan'),
                            'Payoff - Mid': call_exp - mid_price if pd.notnull(mid_price) else float('nan')
                        })
                    
                df_result = pd.DataFrame(rows_for_this_maturity)
                
                sheet_name = f"T={T_val:.2f}"
                df_result.to_excel(writer, sheet_name=sheet_name, index=False)

        print(f"All results successfully written to {output_excel_path}")
    else:
        print("Calibration failed.")
