import numpy as np
np.random.seed(42)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import pearsonr
import shutil, os

# ── Parameters ──────────────────────────────────────────────────────────────
N = 200          # vaccinees
MONTHS = np.linspace(0, 12, 100)
THRESHOLD = 100  # seroconversion threshold (AU/mL)

# ── 3-parameter antibody titer model: A*(1-exp(-k*t))*exp(-d*t) ─────────────
def titer_model(t, A, k, d):
    return A * (1 - np.exp(-k * t + 1e-9)) * np.exp(-d * t)

# Individual parameters with heterogeneity
A_vals  = np.random.lognormal(np.log(2000), 0.5, N)
k_vals  = np.random.lognormal(np.log(0.8),  0.3, N)
d_vals  = np.random.lognormal(np.log(0.15), 0.3, N)

titers = np.array([titer_model(MONTHS, A_vals[i], k_vals[i], d_vals[i]) for i in range(N)])
titers = np.clip(titers, 0, None)

# ── Seroconversion rate over time ────────────────────────────────────────────
seroconv_rate = np.mean(titers > THRESHOLD, axis=0)

# ── Neutralization titer vs protection (logistic) ───────────────────────────
neut_titers = np.logspace(1, 4, 200)
def protection_logistic(nt, EC50=500, slope=1.5):
    return 1 / (1 + (EC50 / nt)**slope)
protection = protection_logistic(neut_titers)

# ── Memory B cell dynamics ───────────────────────────────────────────────────
mem_b_peak  = np.random.lognormal(np.log(50), 0.4, N)
mem_b_decay = np.random.uniform(0.02, 0.08, N)
mem_b_cells = np.array([mem_b_peak[i] * np.exp(-mem_b_decay[i] * MONTHS) + 5 for i in range(N)])

# ── T cell response (IFN-γ ELISPOT SFU/10^6 PBMCs) ─────────────────────────
t_cell_peak = np.random.lognormal(np.log(300), 0.5, N)
t_cell_decay= np.random.uniform(0.1, 0.3, N)
t_cells = np.array([t_cell_peak[i] * np.exp(-t_cell_decay[i] * MONTHS) for i in range(N)])

# ── Waning immunity ──────────────────────────────────────────────────────────
peak_titer = titers.max(axis=1)
titer_at_12 = titers[:, -1]
waning_pct  = (peak_titer - titer_at_12) / (peak_titer + 1e-9) * 100

# ── Dose-response ────────────────────────────────────────────────────────────
doses = np.array([10, 25, 50, 100, 200])  # µg
dose_response = 500 * (1 - np.exp(-doses / 50)) + np.random.normal(0, 20, len(doses))

# ── Population heterogeneity ─────────────────────────────────────────────────
peak_titers_all = titers.max(axis=1)
responders = peak_titers_all > THRESHOLD
high_resp   = peak_titers_all > 1000

# ── Key numerical results ────────────────────────────────────────────────────
peak_seroconv = seroconv_rate.max() * 100
mean_peak_titer = peak_titers_all.mean()
mean_waning = waning_pct.mean()
mean_mem_b = mem_b_cells[:, -1].mean()
mean_t_cell_peak = t_cell_peak.mean()

# ── Dashboard ────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 3, figsize=(20, 15))
fig.patch.set_facecolor('#0d1117')
fig.suptitle('Vaccine Response Engine — mRNA Immunogenicity Dashboard',
             color='white', fontsize=16, fontweight='bold', y=0.98)

COLORS = ['#58a6ff','#3fb950','#f78166','#d2a8ff','#ffa657','#79c0ff','#56d364','#ff7b72']

# Panel 1: Antibody titer kinetics
ax = axes[0, 0]; ax.set_facecolor('#161b22')
for i in range(0, N, 10):
    ax.plot(MONTHS, titers[i], alpha=0.3, color='#58a6ff', lw=0.8)
ax.plot(MONTHS, titers.mean(axis=0), color='#ffa657', lw=2.5, label='Mean')
ax.axhline(THRESHOLD, color='#f78166', ls='--', lw=1.5, label=f'Threshold ({THRESHOLD})')
ax.set_xlabel('Months', color='white'); ax.set_ylabel('IgG Titer (AU/mL)', color='white')
ax.set_title('Antibody Titer Kinetics', color='white', fontweight='bold')
ax.tick_params(colors='white'); ax.legend(facecolor='#21262d', labelcolor='white', fontsize=8)
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 2: Seroconversion rate
ax = axes[0, 1]; ax.set_facecolor('#161b22')
ax.fill_between(MONTHS, seroconv_rate*100, alpha=0.4, color='#3fb950')
ax.plot(MONTHS, seroconv_rate*100, color='#3fb950', lw=2.5)
ax.axhline(90, color='#ffa657', ls='--', lw=1.5, label='90% target')
ax.set_xlabel('Months', color='white'); ax.set_ylabel('Seroconversion Rate (%)', color='white')
ax.set_title('Seroconversion Rate Over Time', color='white', fontweight='bold')
ax.tick_params(colors='white'); ax.legend(facecolor='#21262d', labelcolor='white', fontsize=8)
ax.set_ylim(0, 105)
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 3: Neutralization-protection curve
ax = axes[0, 2]; ax.set_facecolor('#161b22')
ax.semilogx(neut_titers, protection*100, color='#d2a8ff', lw=2.5)
ax.axhline(50, color='#f78166', ls='--', lw=1.5, label='50% protection')
ax.axvline(500, color='#ffa657', ls='--', lw=1.5, label='EC50=500')
ax.fill_between(neut_titers, protection*100, alpha=0.2, color='#d2a8ff')
ax.set_xlabel('Neutralization Titer', color='white'); ax.set_ylabel('Protection (%)', color='white')
ax.set_title('Neutralization-Protection Curve', color='white', fontweight='bold')
ax.tick_params(colors='white'); ax.legend(facecolor='#21262d', labelcolor='white', fontsize=8)
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 4: Memory B cell dynamics
ax = axes[1, 0]; ax.set_facecolor('#161b22')
for i in range(0, N, 10):
    ax.plot(MONTHS, mem_b_cells[i], alpha=0.3, color='#79c0ff', lw=0.8)
ax.plot(MONTHS, mem_b_cells.mean(axis=0), color='#ffa657', lw=2.5, label='Mean')
ax.set_xlabel('Months', color='white'); ax.set_ylabel('Memory B Cells (cells/µL)', color='white')
ax.set_title('Memory B Cell Dynamics', color='white', fontweight='bold')
ax.tick_params(colors='white'); ax.legend(facecolor='#21262d', labelcolor='white', fontsize=8)
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 5: T cell response
ax = axes[1, 1]; ax.set_facecolor('#161b22')
for i in range(0, N, 10):
    ax.plot(MONTHS, t_cells[i], alpha=0.3, color='#56d364', lw=0.8)
ax.plot(MONTHS, t_cells.mean(axis=0), color='#ffa657', lw=2.5, label='Mean IFN-γ')
ax.set_xlabel('Months', color='white'); ax.set_ylabel('SFU / 10⁶ PBMCs', color='white')
ax.set_title('T Cell Response (IFN-γ ELISPOT)', color='white', fontweight='bold')
ax.tick_params(colors='white'); ax.legend(facecolor='#21262d', labelcolor='white', fontsize=8)
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 6: Waning immunity
ax = axes[1, 2]; ax.set_facecolor('#161b22')
ax.hist(waning_pct, bins=30, color='#f78166', alpha=0.8, edgecolor='#30363d')
ax.axvline(waning_pct.mean(), color='#ffa657', ls='--', lw=2, label=f'Mean={waning_pct.mean():.1f}%')
ax.set_xlabel('Titer Waning (%)', color='white'); ax.set_ylabel('Count', color='white')
ax.set_title('Waning Immunity (0→12 months)', color='white', fontweight='bold')
ax.tick_params(colors='white'); ax.legend(facecolor='#21262d', labelcolor='white', fontsize=8)
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 7: Dose-response
ax = axes[2, 0]; ax.set_facecolor('#161b22')
ax.bar(range(len(doses)), dose_response, color=COLORS[:len(doses)], edgecolor='#30363d', alpha=0.85)
ax.set_xticks(range(len(doses))); ax.set_xticklabels([f'{d}µg' for d in doses], color='white')
ax.set_ylabel('Peak Titer (AU/mL)', color='white')
ax.set_title('Dose-Response Relationship', color='white', fontweight='bold')
ax.tick_params(colors='white')
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 8: Population heterogeneity
ax = axes[2, 1]; ax.set_facecolor('#161b22')
ax.hist(np.log10(peak_titers_all + 1), bins=30, color='#58a6ff', alpha=0.8, edgecolor='#30363d')
ax.axvline(np.log10(THRESHOLD), color='#f78166', ls='--', lw=2, label='Seroconv. threshold')
ax.axvline(np.log10(1000), color='#ffa657', ls='--', lw=2, label='High responder')
ax.set_xlabel('log₁₀(Peak Titer)', color='white'); ax.set_ylabel('Count', color='white')
ax.set_title('Population Heterogeneity', color='white', fontweight='bold')
ax.tick_params(colors='white'); ax.legend(facecolor='#21262d', labelcolor='white', fontsize=8)
for sp in ax.spines.values(): sp.set_color('#30363d')

# Panel 9: Summary
ax = axes[2, 2]; ax.set_facecolor('#161b22'); ax.axis('off')
summary_lines = [
    ('Vaccinees (N)', f'{N}'),
    ('Peak Seroconversion', f'{peak_seroconv:.1f}%'),
    ('Mean Peak Titer', f'{mean_peak_titer:.0f} AU/mL'),
    ('High Responders', f'{high_resp.sum()} ({high_resp.mean()*100:.1f}%)'),
    ('Mean Titer Waning', f'{mean_waning:.1f}%'),
    ('Mean Memory B (12mo)', f'{mean_mem_b:.1f} cells/µL'),
    ('Mean T Cell Peak', f'{mean_t_cell_peak:.0f} SFU/10⁶'),
    ('EC50 (Neutralization)', '500 AU/mL'),
    ('Seroconv. Threshold', f'{THRESHOLD} AU/mL'),
]
ax.set_title('Summary Statistics', color='white', fontweight='bold')
for idx, (k, v) in enumerate(summary_lines):
    ax.text(0.05, 0.88 - idx*0.10, k, color='#8b949e', fontsize=10, transform=ax.transAxes)
    ax.text(0.65, 0.88 - idx*0.10, v, color='#58a6ff', fontsize=10, fontweight='bold', transform=ax.transAxes)

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('/mnt/shared-workspace/shared/vaccine_response_engine_dashboard.png',
            dpi=100, bbox_inches='tight', facecolor='#0d1117')
plt.close()
shutil.copy(__file__, '/mnt/shared-workspace/shared/vaccine_response_engine.py')

print("=== VaccineResponseEngine Key Results ===")
print(f"Peak seroconversion rate: {peak_seroconv:.1f}%")
print(f"Mean peak IgG titer: {mean_peak_titer:.0f} AU/mL")
print(f"High responders (>1000 AU/mL): {high_resp.sum()} ({high_resp.mean()*100:.1f}%)")
print(f"Mean titer waning (0->12 mo): {mean_waning:.1f}%")
print(f"Mean memory B cells at 12 mo: {mean_mem_b:.1f} cells/uL")
print(f"Mean T cell peak: {mean_t_cell_peak:.0f} SFU/10^6 PBMCs")
print(f"Protection at EC50 (500 AU/mL): {protection_logistic(500)*100:.1f}%")
print("Dashboard saved.")
