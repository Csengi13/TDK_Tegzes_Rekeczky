from scipy.integrate import odeint
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.interpolate import interp1d


# pyramidal cell functions
# activation and inactivation functions

# Na channel activation variable - m
# closed->open: alpha, open->closed: beta
def alphams(v):
    return 0.32*(-46.9-v)/(np.exp((-46.9-v)/4.0)-1.0)

def betams(v):
    return 0.28*(v+19.9)/(np.exp((v+19.9)/5.0)-1.0)

def Minfs(v): # m=m_inf instantaneously
    return alphams(v)/(alphams(v)+betams(v))

# K dr channel activation variable - n
def alphans(v):
    return 0.016*(-24.9-v)/(np.exp((-24.9-v)/5.0)-1.0)

def betans(v):
    return 0.25*np.exp(-1.0-0.025*v)

# Na channel inactivation variable - h
def alphahs(v):
    return 0.125*np.exp((-43.0-v)/18.0)

def betahs(v):
    return 4/(1.0+np.exp((-20.0-v)/5.0))

# Ca channel activation variable - s
def alphasd(v):
    return 1.6/(1.0+np.exp(-0.072*(v-5.0)))

def betasd(v):
    return 0.02*(v+8.9)/(np.exp((v+8.9)/5.0)-1.0)

# slow K channel - Ca activated - AHP
def qinf(Ca):
    return (0.7894*np.exp(0.0002726*Ca))-(0.7292*np.exp(-0.01672*Ca))

def tauq(Ca):
    return (657.9*np.exp(-0.02023*Ca))+(301.8*np.exp(-0.002381*Ca))

# fast K channel - Ca activated, voltage dependent
def cinf(v):
    return (1.0/(1.0+np.exp((-10.1-v)/0.1016)))**0.00925

def tauc(v):
    return 3.627*np.exp(0.03704*v)

def generate_stimulus(
        stim_type="step",
        I_max=3.0,
        hyperpol_I=-1.0,
        hyperpol_t=500,
        dur=100,
        interpulse=100,
        dt=0.1,
        n_pulses=5):

    stim_list = []

    npts = int(round(hyperpol_t / dt))
    stim_list.extend([hyperpol_I] * npts)

    if stim_type == "step":

        for i in range(n_pulses):

            # impulzus
            npts = int(round(dur / dt))
            stim_list.extend([I_max + hyperpol_I] * npts)
            # stim_list.extend([I_max] * npts)

            # szünet két impulzus között
            if i < n_pulses - 0:
                npts = int(round(interpulse / dt))
                stim_list.extend([hyperpol_I] * npts)

    elif stim_type == "constant":

        remaining_time = dur * n_pulses + interpulse * (n_pulses - 0)

        npts = int(round(remaining_time / dt))
        stim_list.extend([I_max + hyperpol_I] * npts)

    elif stim_type == "none":

        remaining_time = dur * n_pulses + interpulse * (n_pulses - 0)

        npts = int(round(remaining_time / dt))
        stim_list.extend([hyperpol_I] * npts)

    else:
        raise ValueError(f"Unknown stim_type: {stim_type}")

    stim = np.array(stim_list, dtype=float)

    t_stim = np.arange(0, len(stim) * dt, dt)

    #recovery_time = 1000  # ms
    #npts = int(round(recovery_time / dt))
    #stim_list.extend([0.0] * npts)

    return interp1d(
        t_stim,
        stim,
        kind='previous',
        bounds_error=False,
        fill_value=(stim[0], stim[-1])
    )


def CA3model(vars, t, f_stim_ext_s, f_stim_ext_d,
            gLs, gLd, gNa, gKdr,
            gCa, gKahp, gKC, VNa,
            VCa, VK, VL, Vsyn,
            gc, pp, Cm, gnmda):

    # injected current
    # Isom0=0.75 # -0.5
    Isom0 = f_stim_ext_s(t)  # microA/cm2
    Iden0 = f_stim_ext_d(t)  # -0.5 or 0

    ## the variables
    Vs, Vd, Cad, hs, ns, sd, cd, qd = vars
    #     print(Vs) why?
    #     print(Vd)

    ## some auxiliary function
    ICad = gCa * sd * sd * (Vd - VCa)
    Inmda = gnmda * (Vd - 0) / (1 + 0.28 * np.exp(-0.062 * (Vd - 0)))
    chid = 1.073 * np.sin(0.003453 * Cad + 0.08095) + 0.08408 * np.sin(0.01634 * Cad - 2.34) + 0.01811 * np.sin(
        0.0348 * Cad - 0.9918)  # x(Ca) - Ca függő súlyozó függvény - K csatorana mennyire érzékeny a Ca-ra


    ## the derivatives
    d_Vs = (-gLs * (Vs - VL) - gNa * (Minfs(Vs) ** 2) * hs * (Vs - VNa) - gKdr * ns * (Vs - VK) + (gc / pp) * (
                Vd - Vs) + Isom0 / pp) / Cm
    d_Vd = (-gLd * (Vd - VL) - ICad - gKahp * qd * (Vd - VK) - gKC * cd * chid * (Vd - VK) + (gc * (Vs - Vd)) / (
                1.0 - pp) - Inmda / (1 - pp) + Iden0 / (1 - pp)) / Cm
    d_Cad = -0.13 * ICad - 0.075 * Cad

    # the gating variables
    d_hs = alphahs(Vs) - (alphahs(Vs) + betahs(Vs)) * hs
    d_ns = alphans(Vs) - (alphans(Vs) + betans(Vs)) * ns
    d_sd = alphasd(Vd) - (alphasd(Vd) + betasd(Vd)) * sd

    d_cd = (cinf(Vd) - cd) / tauc(Vd)
    d_qd = (qinf(Cad) - qd) / tauq(Cad)

    d_vars = [d_Vs, d_Vd, d_Cad, d_hs, d_ns, d_sd, d_cd, d_qd]

    return d_vars


def CA3model_solver(I_max_s, I_max_d, hyperpol_I_s = -1, hyperpol_t_s=500, dur_s=100, interpulse_s=100, dt_s=0.1,
                            hyperpol_I_d = -1, hyperpol_t_d=500, dur_d=100, interpulse_d=100, dt_d=0.1,
                            gLs = 0.1, gLd = 0.1, gNa = 30, gKdr = 15,
                            gCa = 10, gKahp = 0.8, gKC = 15, VNa = 55,
                            VCa = 80, VK = -75, VL = -60, Vsyn = 0,
                            gc = 2.1, pp = 0.5, Cm = 3, gnmda = 0,
                            sim_time = None, stim_type_s="step", stim_type_d="step", n_pulses_s=5, n_pulses_d=5,):

    if sim_time is None:

        stim_len_s = (
                hyperpol_t_s +
                n_pulses_s * dur_s +
                max(0, n_pulses_s - 1) * interpulse_s
        )

        stim_len_d = (
                hyperpol_t_d +
                n_pulses_d * dur_d +
                max(0, n_pulses_d - 1) * interpulse_d
        )

        stim_end = max(stim_len_s, stim_len_d)

        # recovery idő
        if max(n_pulses_s, n_pulses_d) == 1:
            recovery = 100
        else:
            recovery = 100

        sim_time = stim_end + recovery

    # new estimated initial values
    Vs0 = -61.39434150397358
    Vd0 = -61.479722834294584
    Cad0 = 0.3788623442705645
    hs0 = 0.9970859527390918
    ns0 = 0.0009250241317129403
    sd0 = 0.01242946902728783
    cd0 = 0.009299637258669084
    qd0 = 0.0648861069128271

    init_var = [Vs0, Vd0, Cad0, hs0, ns0, sd0, cd0, qd0]

    # solving
    f_stim_ext_s = generate_stimulus(
        stim_type=stim_type_s,
        I_max=I_max_s,
        hyperpol_I=hyperpol_I_s,
        hyperpol_t=hyperpol_t_s,
        dur=dur_s,
        interpulse=interpulse_s,
        dt=dt_s,
        n_pulses=n_pulses_s
    )

    f_stim_ext_d = generate_stimulus(
        stim_type=stim_type_d,
        I_max=I_max_d,
        hyperpol_I=hyperpol_I_d,
        hyperpol_t=hyperpol_t_d,
        dur=dur_d,
        interpulse=interpulse_d,
        dt=dt_d,
        n_pulses=n_pulses_d
    )

    dt = 0.1  # ms
    t = np.arange(0, sim_time + dt, dt)
    sol = odeint(CA3model, init_var, t, args=(f_stim_ext_s, f_stim_ext_d, gLs, gLd, gNa, gKdr,
            gCa, gKahp, gKC, VNa, VCa, VK, VL, Vsyn, gc, pp, Cm, gnmda))

    return sol, t, f_stim_ext_s, f_stim_ext_d

def CA3_plot_save(sol, t, f_stim_ext_s, f_stim_ext_d,
                  output_dir, I_max_s, I_max_d, hyperpol_I_s = -1, hyperpol_t_s=500, dur_s=100, interpulse_s=100, dt_s=0.1,
                  hyperpol_I_d = -1, hyperpol_t_d=500, dur_d=100, interpulse_d=100, dt_d=0.1,
                  stim_type = "step", param1 = "0", param1_value = 0, param2 = "0",param2_value = 0,
                  article_fig = "idk",
                  gLs=0.1, gLd=0.1, gNa=30, gKdr=15,
                  gCa=10, gKahp=0.8, gKC=15, VNa=55,
                  VCa=80, VK=-75, VL=-60, Vsyn=0,
                  gc=2.1, pp=0.5, Cm=3, gnmda=0, stim_type_s="step", stim_type_d="step", n_pulses_s=5, n_pulses_d=5):

    Vs = sol[:, 0]

    start_idx = int((hyperpol_t_s - 100) / dt_s)
    t_plot = t[start_idx:]

    fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    axs[0].plot(t_plot, sol[start_idx:, 0], 'b', label='Vs')
    axs[0].set_ylabel('Vs (mV)')
    axs[0].tick_params(axis='y')

    ax0_right = axs[0].twinx()
    ax0_right.plot(t_plot, sol[start_idx:, 2], 'r', label='Cad')
    ax0_right.set_ylabel('Cad')
    ax0_right.tick_params(axis='y')

    axs[1].plot(t_plot, sol[start_idx:, 1], 'b', label='Vd')
    axs[1].set_ylabel('Vd (mV)')
    axs[1].tick_params(axis='y')

    ax1_right = axs[1].twinx()
    ax1_right.plot(t_plot, sol[start_idx:, 7], 'g', label='qd')
    ax1_right.set_ylabel('qd')
    ax1_right.tick_params(axis='y')

    I_s = f_stim_ext_s(t)
    I_d = f_stim_ext_d(t)

    axs[2].plot(t_plot, I_s[start_idx:], 'k', label='I_ext_s')
    axs[2].plot(t_plot, I_d[start_idx:], 'm', label='I_ext_d')
    axs[2].legend(loc='best')
    axs[2].set_xlabel('t (ms)')
    axs[2].set_ylabel('I_ext (µA/cm²)')

    """

    os.makedirs(output_dir, exist_ok=True)

    filename = f"{hyperpol_I_s}_{hyperpol_t_s}_{stim_type}_I_s{I_max_s}_I_d{I_max_d}_{dur_s}_{interpulse_s}_{article_fig}_{param1}_{param1_value}_{param2}_{param2_value}"
    png_filename = os.path.join(output_dir, f"{filename}.png")
    svg_filename = os.path.join(output_dir, f"{filename}.svg")

    fig.savefig(png_filename, dpi=300, bbox_inches='tight')
    fig.savefig(svg_filename, dpi=300, bbox_inches='tight')
    plt.close(fig)

    txt_filename = os.path.join(output_dir,
                                f"{hyperpol_I_s}_{hyperpol_t_s}_{stim_type}_I_s{I_max_s}_I_d{I_max_d}_{dur_s}_{interpulse_s}_{article_fig}_{param1}_{param1_value}_{param2}_{param2_value}.txt")

    param_header = (
        f"gNa[{gNa}],gKdr[{gKdr}],gCa[{gCa}],gKahp[{gKahp}],gKC[{gKC}],gc[{gc}],pp[{pp}],Cm[{Cm}],d_Cad[-0.13*ICad-0.075*Cad],alphasd[1.6/(1.0+np.exp(-0.072*(v-5.0)))],betasd[0.02*(v+8.9)/(np.exp((v+8.9)/5.0)-1.0)]\n")

    header_text = "t\tVs\tVd\tCad\ths\tns\tsd\tcd\tqd"

    data_str = "\n".join(
        [param_header.strip(), "#" + header_text.replace("\t", "\t#")]
    )


    with open(txt_filename, "w") as f:
        f.write(param_header)
        f.write("# " + header_text.replace("\t", "\t#") + "\n")
        np.savetxt(f, np.column_stack((t, sol)), fmt="%.6f", delimiter="\t")

    plt.close(fig)
    
    """