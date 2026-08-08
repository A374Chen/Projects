import numpy as np
import sdeint
import matplotlib.pyplot as plt
import pywt
from scipy.signal import find_peaks
from matplotlib import cm
from mpl_toolkits import mplot3d
from scipy import stats
import os


parms = np.array([0.05,0.8,0.7])
noise_base = np.diag([0.3, 0.3]) 
scale = np.linspace(0.0, 2.0, 5) 

def dynamics(x,t): 
    dx = [0,0] 
    dx[0] = (1/parms[0])*(x[0] - x[0]**3 - x[1])
    dx[1] = parms[1]*x[0] - x[1] + parms[2]
    return np.array(dx)

def noise_matrix(nb, s):
    experiments = {}
    for sV in s:
        for sU in s:
            key = f'V_{sV}_U_{sU}'
            noise_m = np.diag([nb[0,0] * sV,
                               nb[1,1] * sU])
            experiments[key] = noise_m
    return experiments

def run_sim(t_min=0, t_max=100, steps=10001, noise_matrix=None):
    times=np.linspace(t_min, t_max, steps)
    x0 = np.array([1.0,0.0])
    
    if noise_matrix is None:
        noise_matrix = np.zeros((2, 2))

    def noise_func(x, t):
        return noise_matrix

    x=sdeint.itoint(dynamics, noise_func, x0, times)
    return times, x[:,0]


def extract_peaks(times, signal, min_peak_height = 0.05):
    #Wavelet cleaning
    dt = times[1] - times[0]
    wavelet = "sym10" 
    Fc = 2.75            #Degree of smoothing (larger = more precise)
    N = len(signal) 
    Fs = 1/dt 
    desired_lev = int(np.ceil(np.log2(Fs/Fc))) 
    max_lev = pywt.dwt_max_level(N, pywt.Wavelet(wavelet).dec_len) 
    lev = min(desired_lev, max_lev) 

    coeffs = pywt.wavedec(signal, wavelet, level=lev) 
    coeffs_approx = [coeffs[0]] + [np.zeros_like(c) for c in coeffs[1:]]
    baseline = pywt.waverec(coeffs_approx, wavelet)[:N] 

    peak_i, properties = find_peaks(baseline, height=min_peak_height)
    peak_h = baseline[peak_i]
    peak_t = times[peak_i]
    return peak_h, peak_t, peak_i, baseline

def extract_recovery(times, baseline, peak_idx, threshold=0.05):
    rec_t = []
    baseline_val = np.min(baseline)

    for i in peak_idx:
        recovered = False
        for j in range(i + 1, len(baseline)):
            if baseline[j] <= baseline_val + threshold:
                x = times[j] - times[i]
                rec_t.append(x)
                recovered = True
                break

        if not recovered:
            rec_t.append(np.nan)

    return np.array(rec_t)

def analyze_exp(times, voltage):
    peak_h, peak_t, peak_idx, baseline = extract_peaks(times, voltage)
    rec_t = extract_recovery(times, baseline, peak_idx)
    return peak_h, rec_t, baseline, peak_idx, peak_t

def plot_trace(exp_key, times, voltage, baseline, peak_idx, peak_t, save_dir=None):
    plt.figure(figsize=(12,6))
    plt.plot(times, voltage, label='Original', color='black', alpha=0.5, linewidth=0.8)
    plt.plot(times, baseline, label='Smoothed', color='r', alpha=0.7, linewidth=1.5)

    if len(peak_idx) > 0:
        plt.plot(peak_t, baseline[peak_idx], 'go', 
                 label=f'peaks ({len(peak_idx)})', markersize=6)

    plt.xlabel('Time (ms)')
    plt.ylabel('Voltage (mV)')

    parts = exp_key.split('_')
    v_noise = parts[1]
    u_noise = parts[3]
    plt.title(f'FHN sim, V_noise={v_noise}, U_noise={u_noise}\n'
              f'# of peaks: {len(peak_idx)}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(-1.6, 1.6)
    plt.xlim(times[0], times[-1])
    plt.tight_layout()

    if save_dir:
        filename = f'FHN_{exp_key}.png'
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_hist_peak(exp_key, peak_h, save_dir=None):
    plt.figure(figsize=(10, 6))
    if len(peak_h) > 0:
        valid_peaks = peak_h[~np.isnan(peak_h)]
        plt.hist(valid_peaks, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
        plt.xlabel('Peak Height (mV)')
        plt.ylabel('Frequency')

        parts = exp_key.split('_')
        v_noise = parts[1]
        u_noise = parts[3]
        plt.title(f'Peak Height Distribution\nV_noise={v_noise}, U_noise={u_noise}\nn={len(valid_peaks)} events')

        plt.grid(True, alpha=0.3)
        plt.tight_layout()

    else:
        plt.text(0.5, 0.5, 'No peaks detected', 
                horizontalalignment='center', verticalalignment='center',
                transform=plt.gca().transAxes, fontsize=14)
        plt.title(f'Peak Height Distribution\n{exp_key}\nNo peaks detected')
        plt.xlabel('Peak Height (mV)')
        plt.ylabel('Frequency')

    if save_dir:
        filename = f"peaks_{exp_key}.png"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_hist_rec(exp_key, rec_t, save_dir=None):
    plt.figure(figsize=(10, 6))
    if len(rec_t) > 0:
        valid_recs = rec_t[~np.isnan(rec_t)]
        plt.hist(valid_recs, bins=20, edgecolor='black', alpha=0.7, color='coral')
        plt.xlabel('Recovery Time (ms)')
        plt.ylabel('Frequency')

        parts = exp_key.split('_')
        v_noise = parts[1]
        u_noise = parts[3]
        plt.title(f'Recovery Time Distribution\nV_noise={v_noise}, U_noise={u_noise}\nn={len(rec_t)} events')

        plt.grid(True, alpha=0.3)
        plt.tight_layout()
    
    else:
        plt.text(0.5, 0.5, 'No recoveries detected', 
                horizontalalignment='center', verticalalignment='center',
                transform=plt.gca().transAxes, fontsize=14)
        plt.title(f'Recovery Time Distribution\n{exp_key}\nNo peaks detected')
        plt.xlabel('Recovery Time (ms)')
        plt.ylabel('Frequency')

    if save_dir:
        filename = f"recovery_{exp_key}.png"
        filepath = os.path.join(save_dir, filename)
        plt.savefig(filepath, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def run_all(exp, num_sims=50, t_max=100, save_plots=True, plots_dir='fhn_analysis'):
    if save_plots:
        os.makedirs(plots_dir, exist_ok=True)
        print(f'Saving plots to {plots_dir}')

    results={}
    total_exp = len(exp)

    print(f'Running {total_exp} experiments {num_sims} times each...')
    print('='*70)

    for exp_idx, (key, noise_mat) in enumerate(exp.items()):
        print(f'\n[{exp_idx+1}/{total_exp}] Processing: {key}')

        all_p = []
        all_r = []
        all_t = None
        all_v = None
        all_base = None
        all_peak_idx = None
        all_peak_t = None

        for sim in range(num_sims):
            print(f'  Simulation {sim+1}/{num_sims}', end='\r')
            times, voltage = run_sim(t_max=t_max,noise_matrix=noise_mat)
            peak_h, rec_t, baseline, peak_idx, peak_t = analyze_exp(times, voltage)

            if sim == 0:
                all_t = times
                all_v = voltage
                all_base = baseline
                all_peak_idx = peak_idx
                all_peak_t = peak_t
                
            all_p.extend(peak_h)
            all_r.extend(rec_t)
        
        valid_p = [p for p in all_p if not np.isnan(p)]
        valid_r = [r for r in all_r if not np.isnan(r)]

        print(f'{len(valid_p)} peaks, {len(valid_r)} recovery events')

        results[key] = {
            'peak_heights': np.array(all_p),
            'recovery_times': np.array(all_r),
            'num_peaks': len(valid_p),
            'num_recovered': len(valid_r),
        }

        plot_trace(key, all_t, all_v, all_base, all_peak_idx, all_peak_t, save_dir=plots_dir)
        plot_hist_peak(key, np.array(all_p), save_dir=plots_dir)
        plot_hist_rec(key, np.array(all_r), save_dir=plots_dir)

    return results

def print_summ(results):
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"{'Experiment':<15}"
            f"{'Peaks':<8}"
            f"{'Recovered':<10}"
            f"{'Mean Peak (mV)':<15}" 
            f"{'Mean Recovery (ms)':<15}")
    print("-"*70)
    
    for key, data in sorted(results.items()):
        parts = key.split('_')
        v_noise = parts[1]
        u_noise = parts[3]
        mean_peak = data.get('mean_peak_height', 0)
        mean_recovery = data.get('mean_recovery_time', 0)
        print(f"V={v_noise} U={u_noise:<4} {data['num_peaks']:<8} {data['num_recovered']:<10} {mean_peak:>6.3f} {mean_recovery:>6.3f}")


##running
n = noise_matrix(noise_base, scale)
test=run_all(n)
print_summ(test)