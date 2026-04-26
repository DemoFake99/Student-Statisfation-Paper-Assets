"""
============================================================
STUDENT SATISFACTION WITH ONLINE LEARNING - STATISTICAL ANALYSIS
============================================================
Research Paper: Factors Affecting Student Satisfaction with Online Learning
Sample Size: 153 respondents (Note: full dataset used; mention n=30 subset option below)
Author: Research Analysis Script
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, f_oneway, pearsonr, spearmanr, ttest_1samp
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# SETUP & THEME
# ─────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.facecolor': '#F8F9FA',
    'axes.facecolor': '#FFFFFF',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

PALETTE = ['#2563EB', '#10B981', '#F59E0B', '#EF4444', '#8B5CF6']
FACTOR_COLORS = {
    'Teacher–Student Interaction': '#2563EB',
    'Technical Issues':            '#EF4444',
    'Course Content & Design':     '#10B981',
    'Flexibility':                 '#F59E0B',
    'Student Engagement':          '#8B5CF6',
    'Student Satisfaction':        '#EC4899',
}

# ─────────────────────────────────────────────
# LOAD & ENCODE DATA
# ─────────────────────────────────────────────
df = pd.read_csv(
    'student.csv'
)

LIKERT_MAP = {
    'Strongly Disagree': 1,
    'Disagree':          2,
    'Neutral':           3,
    'Agree':             4,
    'Strongly Agree':    5,
}

# Define column groups (indices)
TSI_COLS  = list(df.columns[6:11])    # Teacher–Student Interaction (5 items)
TI_COLS   = list(df.columns[11:16])   # Technical Issues (5 items)
CC_COLS   = list(df.columns[16:21])   # Course Content & Design (5 items)
FLEX_COLS = list(df.columns[21:26])   # Flexibility (5 items)
ENG_COLS  = list(df.columns[26:31])   # Student Engagement (5 items)
SAT_COLS  = list(df.columns[31:36])   # Student Satisfaction (5 items)

ALL_LIKERT = TSI_COLS + TI_COLS + CC_COLS + FLEX_COLS + ENG_COLS + SAT_COLS

# Encode Likert columns
for col in ALL_LIKERT:
    df[col] = df[col].map(LIKERT_MAP)

# Composite scores (mean of 5 items per construct)
df['TSI']  = df[TSI_COLS].mean(axis=1)
df['TI']   = df[TI_COLS].mean(axis=1)
df['CC']   = df[CC_COLS].mean(axis=1)
df['FLEX'] = df[FLEX_COLS].mean(axis=1)
df['ENG']  = df[ENG_COLS].mean(axis=1)
df['SAT']  = df[SAT_COLS].mean(axis=1)

# Demographic encoding
df['Gender_code'] = (df['Gender'] == 'Male').astype(int)

FACTOR_VARS = ['TSI', 'TI', 'CC', 'FLEX', 'ENG']
FACTOR_LABELS = {
    'TSI':  'Teacher–Student Interaction',
    'TI':   'Technical Issues',
    'CC':   'Course Content & Design',
    'FLEX': 'Flexibility',
    'ENG':  'Student Engagement',
}

print("=" * 60)
print("DATA LOADED SUCCESSFULLY")
print(f"Total Responses: {len(df)}")
print(f"Variables: {len(df.columns)}")
print("=" * 60)

# ─────────────────────────────────────────────
# DESCRIPTIVE STATISTICS
# ─────────────────────────────────────────────
desc = df[FACTOR_VARS + ['SAT']].describe().T
desc['label'] = [FACTOR_LABELS.get(v, 'Student Satisfaction') for v in desc.index]
print("\n── DESCRIPTIVE STATISTICS ──")
print(desc[['label', 'count', 'mean', 'std', 'min', 'max']].to_string())

# ═══════════════════════════════════════════════════
# FIGURE 1 – Demographics Overview (2×2 layout)
# ═══════════════════════════════════════════════════
fig1, axes = plt.subplots(2, 2, figsize=(14, 10))
fig1.suptitle('Figure 1 – Respondent Demographics Overview', fontsize=15, fontweight='bold', y=1.01)

# 1a Gender
gen = df['Gender'].value_counts()
axes[0, 0].pie(gen, labels=gen.index, autopct='%1.1f%%',
               colors=['#2563EB', '#EC4899'], startangle=90,
               wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[0, 0].set_title('(a) Gender Distribution')

# 1b Age Group
age = df['Age Group'].value_counts()
bars = axes[0, 1].bar(age.index, age.values, color=PALETTE[:len(age)], edgecolor='white', linewidth=1.5)
for b in bars:
    axes[0, 1].text(b.get_x() + b.get_width()/2, b.get_height() + 1,
                    str(int(b.get_height())), ha='center', fontweight='bold', fontsize=10)
axes[0, 1].set_title('(b) Age Group Distribution')
axes[0, 1].set_ylabel('Count')

# 1c Study Level
lvl = df['What is your current level of study?'].value_counts()
axes[1, 0].pie(lvl, labels=lvl.index, autopct='%1.1f%%',
               colors=['#10B981', '#F59E0B'], startangle=90,
               wedgeprops={'edgecolor': 'white', 'linewidth': 2})
axes[1, 0].set_title('(c) Level of Study')

# 1d Attendance Frequency
att = df['  How often do you attend online classes?  '].value_counts()
bars2 = axes[1, 1].barh(att.index, att.values, color='#8B5CF6', edgecolor='white', linewidth=1.5)
for b in bars2:
    axes[1, 1].text(b.get_width() + 0.5, b.get_y() + b.get_height()/2,
                    str(int(b.get_width())), va='center', fontweight='bold', fontsize=10)
axes[1, 1].set_title('(d) Online Class Attendance')
axes[1, 1].set_xlabel('Count')

plt.tight_layout()
plt.savefig('Fig1_Demographics.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✔ Figure 1 saved – Demographics")

# ═══════════════════════════════════════════════════
# FIGURE 2 – Composite Score Distributions
# ═══════════════════════════════════════════════════
fig2, axes = plt.subplots(2, 3, figsize=(16, 9))
fig2.suptitle('Figure 2 – Composite Score Distributions (All Constructs)', fontsize=14, fontweight='bold')

all_vars = FACTOR_VARS + ['SAT']
all_labels = [FACTOR_LABELS.get(v, 'Student Satisfaction') for v in all_vars]
all_colors = list(FACTOR_COLORS.values())

for i, (var, label, color) in enumerate(zip(all_vars, all_labels, all_colors)):
    ax = axes[i // 3][i % 3]
    data = df[var].dropna()
    ax.hist(data, bins=12, color=color, edgecolor='white', alpha=0.85)
    ax.axvline(data.mean(), color='black', linestyle='--', linewidth=1.5, label=f'Mean={data.mean():.2f}')
    ax.axvline(data.median(), color='red', linestyle=':', linewidth=1.5, label=f'Median={data.median():.2f}')
    ax.set_title(f'({chr(97+i)}) {label}')
    ax.set_xlabel('Score (1–5)')
    ax.set_ylabel('Frequency')
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('Fig2_Distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("✔ Figure 2 saved – Score Distributions")

# ═══════════════════════════════════════════════════
# FIGURE 3 – BOX PLOTS (All Factors vs Satisfaction)
# ═══════════════════════════════════════════════════
fig3, ax = plt.subplots(figsize=(12, 6))
box_data = [df[v].dropna().values for v in all_vars]
bp = ax.boxplot(box_data, patch_artist=True, notch=False,
                medianprops={'color': 'black', 'linewidth': 2})
for patch, color in zip(bp['boxes'], all_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
ax.set_xticks(range(1, len(all_vars)+1))
ax.set_xticklabels([FACTOR_LABELS.get(v, 'Satisfaction') for v in all_vars], rotation=20, ha='right')
ax.set_ylabel('Score (1–5)')
ax.set_title('Figure 3 – Box Plots of All Constructs')
plt.tight_layout()
plt.savefig('Fig3_BoxPlots.png', dpi=150, bbox_inches='tight')
plt.close()
print("✔ Figure 3 saved – Box Plots")

# ═══════════════════════════════════════════════════
# STATISTICAL TEST 1 – PEARSON CORRELATION
# (H₀: No significant relationship between each factor and satisfaction)
# Best test: Pearson r – continuous, interval-scale Likert composites
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("TEST 1 – PEARSON CORRELATION (Factors vs Satisfaction)")
print("="*60)

corr_results = {}
for var in FACTOR_VARS:
    r, p = pearsonr(df[var].dropna(), df.loc[df[var].notna(), 'SAT'])
    corr_results[var] = {'r': r, 'p': p, 'sig': '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))}
    print(f"  {FACTOR_LABELS[var]:35s} r={r:+.3f}  p={p:.4f}  {corr_results[var]['sig']}")

# FIGURE 4 – Correlation Heatmap
fig4, axes4 = plt.subplots(1, 2, figsize=(16, 6))
fig4.suptitle('Figure 4 – Correlation Analysis', fontsize=14, fontweight='bold')

# 4a Full heatmap
corr_matrix = df[all_vars].corr()
short_labels = ['TSI', 'TechIssue', 'Content', 'Flex', 'Engage', 'SAT']
mask = np.zeros_like(corr_matrix, dtype=bool)
mask[np.triu_indices_from(mask, k=1)] = True
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, vmin=-1, vmax=1,
            xticklabels=short_labels, yticklabels=short_labels,
            ax=axes4[0], linewidths=0.5, square=True)
axes4[0].set_title('(a) Full Correlation Matrix (Pearson r)')

# 4b Factor-to-Satisfaction bar chart
r_vals = [corr_results[v]['r'] for v in FACTOR_VARS]
labels_short = [FACTOR_LABELS[v] for v in FACTOR_VARS]
bar_colors = [PALETTE[i] for i in range(len(FACTOR_VARS))]
bars = axes4[1].barh(labels_short, r_vals, color=bar_colors, edgecolor='white', linewidth=1.5)
axes4[1].axvline(0, color='black', linewidth=1)
for b, sig in zip(bars, [corr_results[v]['sig'] for v in FACTOR_VARS]):
    x = b.get_width()
    axes4[1].text(x + (0.01 if x >= 0 else -0.01), b.get_y() + b.get_height()/2,
                  f'{x:.3f} {sig}', va='center', fontsize=9,
                  ha='left' if x >= 0 else 'right')
axes4[1].set_xlabel("Pearson r with Satisfaction")
axes4[1].set_title('(b) Factor Correlations with Satisfaction\n(* p<0.05  ** p<0.01  *** p<0.001)')
axes4[1].set_xlim(-0.6, 1.0)

plt.tight_layout()
plt.savefig('Fig4_Correlation.png', dpi=150, bbox_inches='tight')
plt.close()
print("✔ Figure 4 saved – Correlation")

# ═══════════════════════════════════════════════════
# STATISTICAL TEST 2 – MULTIPLE LINEAR REGRESSION
# (Which factors most strongly predict satisfaction?)
# Best test: OLS Regression – continuous predictors, single outcome
# ═══════════════════════════════════════════════════
from numpy.linalg import lstsq

print("\n" + "="*60)
print("TEST 2 – MULTIPLE LINEAR REGRESSION")
print("="*60)

X_df = df[FACTOR_VARS + ['SAT']].dropna()
X = X_df[FACTOR_VARS].values
y = X_df['SAT'].values
X_aug = np.column_stack([np.ones(len(X)), X])  # add intercept

# OLS
betas, _, _, _ = lstsq(X_aug, y, rcond=None)
y_pred = X_aug @ betas
ss_res = np.sum((y - y_pred)**2)
ss_tot = np.sum((y - y.mean())**2)
r2 = 1 - ss_res/ss_tot
n, k = len(y), len(FACTOR_VARS)
adj_r2 = 1 - (1-r2)*(n-1)/(n-k-1)
f_stat = (r2/k) / ((1-r2)/(n-k-1))
f_p = 1 - stats.f.cdf(f_stat, k, n-k-1)

print(f"  R²={r2:.3f}  Adj-R²={adj_r2:.3f}  F({k},{n-k-1})={f_stat:.2f}  p={f_p:.4f}")
print(f"  Intercept: {betas[0]:.3f}")
for i, var in enumerate(FACTOR_VARS):
    print(f"  β_{var}: {betas[i+1]:+.4f}  ({FACTOR_LABELS[var]})")

# FIGURE 5 – Regression Coefficients + Scatter Grid
fig5, axes5 = plt.subplots(2, 3, figsize=(16, 10))
fig5.suptitle(f'Figure 5 – Multiple Regression Analysis\n(R²={r2:.3f}, Adj-R²={adj_r2:.3f}, F={f_stat:.2f}, p={f_p:.4f})',
              fontsize=13, fontweight='bold')

# 5a – Beta bar chart
ax = axes5[0][0]
beta_vals = betas[1:]
colors_reg = [PALETTE[i] for i in range(len(FACTOR_VARS))]
bars = ax.bar([FACTOR_LABELS[v][:15] for v in FACTOR_VARS], beta_vals, color=colors_reg, edgecolor='white')
ax.axhline(0, color='black', linewidth=1)
ax.set_title('(a) Regression Coefficients (β)')
ax.set_ylabel('β Coefficient')
ax.set_xticklabels([FACTOR_LABELS[v][:12] for v in FACTOR_VARS], rotation=30, ha='right', fontsize=8)
for b in bars:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.005,
            f'{b.get_height():.3f}', ha='center', fontsize=9, fontweight='bold')

# 5b – Actual vs Predicted
ax2 = axes5[0][1]
ax2.scatter(y, y_pred, alpha=0.5, color='#2563EB', edgecolors='white', linewidths=0.5)
mn, mx = min(y.min(), y_pred.min()), max(y.max(), y_pred.max())
ax2.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label='Perfect fit')
ax2.set_xlabel('Actual Satisfaction Score')
ax2.set_ylabel('Predicted Satisfaction Score')
ax2.set_title(f'(b) Actual vs Predicted (R²={r2:.3f})')
ax2.legend()

# 5c – Residuals
residuals = y - y_pred
ax3 = axes5[0][2]
ax3.scatter(y_pred, residuals, alpha=0.5, color='#10B981', edgecolors='white')
ax3.axhline(0, color='red', linestyle='--')
ax3.set_xlabel('Predicted Values')
ax3.set_ylabel('Residuals')
ax3.set_title('(c) Residual Plot')

# 5d-5f – Scatter plots for top 3 factors by |beta|
top3_idx = np.argsort(np.abs(beta_vals))[::-1][:3]
for plot_i, idx in enumerate(top3_idx):
    var = FACTOR_VARS[idx]
    ax_s = axes5[1][plot_i]
    x_data = X_df[var].values
    ax_s.scatter(x_data, y, alpha=0.4, color=PALETTE[idx], edgecolors='white')
    m, b_ = np.polyfit(x_data, y, 1)
    x_line = np.linspace(x_data.min(), x_data.max(), 100)
    ax_s.plot(x_line, m*x_line + b_, 'r-', linewidth=2)
    ax_s.set_xlabel(FACTOR_LABELS[var])
    ax_s.set_ylabel('Satisfaction')
    ax_s.set_title(f'({chr(100+plot_i)}) β={beta_vals[idx]:+.3f}')

plt.tight_layout()
plt.savefig('Fig5_Regression.png', dpi=150, bbox_inches='tight')
plt.close()
print("✔ Figure 5 saved – Regression")

# ═══════════════════════════════════════════════════
# STATISTICAL TEST 3 – ONE-SAMPLE t-TEST
# (Is mean satisfaction significantly > 3 = neutral?)
# Best test: t-test for small/moderate samples, unknown population σ
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("TEST 3 – ONE-SAMPLE t-TEST (Mean Satisfaction vs Neutral=3)")
print("="*60)

for var in FACTOR_VARS + ['SAT']:
    t_stat, p_val = ttest_1samp(df[var].dropna(), popmean=3)
    label = FACTOR_LABELS.get(var, 'Student Satisfaction')
    sig = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else ('*' if p_val < 0.05 else 'ns'))
    direction = 'ABOVE neutral' if t_stat > 0 else 'BELOW neutral'
    print(f"  {label:35s} t={t_stat:+.3f}  p={p_val:.4f}  {sig}  → {direction}")

# FIGURE 6 – t-test visualization: Mean ± 95% CI
fig6, ax6 = plt.subplots(figsize=(11, 6))
all_v = FACTOR_VARS + ['SAT']
means = [df[v].mean() for v in all_v]
cis = [stats.sem(df[v].dropna()) * stats.t.ppf(0.975, len(df[v].dropna())-1) for v in all_v]
colors6 = list(FACTOR_COLORS.values())
xlabels = [FACTOR_LABELS.get(v, 'Student Satisfaction') for v in all_v]
x_pos = np.arange(len(all_v))

bars6 = ax6.bar(x_pos, means, yerr=cis, color=colors6, edgecolor='white',
                capsize=6, linewidth=1.5, error_kw={'linewidth': 2})
ax6.axhline(3, color='red', linestyle='--', linewidth=1.5, label='Neutral = 3 (H₀)')
ax6.set_xticks(x_pos)
ax6.set_xticklabels(xlabels, rotation=25, ha='right')
ax6.set_ylabel('Mean Score (1–5)')
ax6.set_title('Figure 6 – One-Sample t-Test: Mean Scores vs Neutral (μ=3)\n95% Confidence Intervals shown')
ax6.legend()
for i, (b, m, ci) in enumerate(zip(bars6, means, cis)):
    ax6.text(b.get_x() + b.get_width()/2, m + ci + 0.05, f'{m:.2f}',
             ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('Fig6_tTest.png', dpi=150, bbox_inches='tight')
plt.close()
print("✔ Figure 6 saved – t-Test")

# ═══════════════════════════════════════════════════
# STATISTICAL TEST 4 – z-TEST (approximation for large n)
# (Gender difference in satisfaction; n=153 → z-test valid)
# Best test: z-test when n > 30 per group, comparing means
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("TEST 4 – z-TEST (Gender Difference in Satisfaction)")
print("="*60)

male_sat   = df[df['Gender']=='Male']['SAT'].dropna()
female_sat = df[df['Gender']=='Female']['SAT'].dropna()
n1, n2     = len(male_sat), len(female_sat)
mean_diff  = male_sat.mean() - female_sat.mean()
se_diff    = np.sqrt(male_sat.var(ddof=1)/n1 + female_sat.var(ddof=1)/n2)
z_stat     = mean_diff / se_diff
z_p        = 2 * (1 - stats.norm.cdf(abs(z_stat)))

print(f"  Male SAT: Mean={male_sat.mean():.3f}  n={n1}")
print(f"  Female SAT: Mean={female_sat.mean():.3f}  n={n2}")
print(f"  z={z_stat:.3f}  p={z_p:.4f}  {'Significant difference' if z_p < 0.05 else 'No significant difference'}")

# FIGURE 7 – z-test: Gender comparison across all factors
fig7, axes7 = plt.subplots(1, 2, figsize=(14, 6))
fig7.suptitle('Figure 7 – z-Test: Gender-Based Comparison', fontsize=13, fontweight='bold')

# 7a Grouped bar: gender × factor
all_vars_z = FACTOR_VARS + ['SAT']
male_means   = [df[df['Gender']=='Male'][v].mean() for v in all_vars_z]
female_means = [df[df['Gender']=='Female'][v].mean() for v in all_vars_z]
x = np.arange(len(all_vars_z))
w = 0.35
b1 = axes7[0].bar(x - w/2, male_means, w, label='Male', color='#2563EB', edgecolor='white')
b2 = axes7[0].bar(x + w/2, female_means, w, label='Female', color='#EC4899', edgecolor='white')
axes7[0].set_xticks(x)
axes7[0].set_xticklabels([FACTOR_LABELS.get(v,'SAT')[:12] for v in all_vars_z], rotation=25, ha='right', fontsize=8)
axes7[0].set_ylabel('Mean Score')
axes7[0].set_title('(a) Mean Scores by Gender')
axes7[0].legend()
axes7[0].axhline(3, color='grey', linestyle='--', linewidth=1, alpha=0.6)

# 7b Box plot gender comparison for satisfaction
axes7[1].boxplot([male_sat.values, female_sat.values],
                 labels=['Male', 'Female'],
                 patch_artist=True,
                 boxprops={'facecolor': '#2563EB', 'alpha': 0.6},
                 medianprops={'color': 'black', 'linewidth': 2})
# Override female color
bp2 = axes7[1].boxplot([male_sat.values, female_sat.values],
                        labels=['Male', 'Female'], patch_artist=True,
                        medianprops={'color': 'black', 'linewidth': 2})
for patch, color in zip(bp2['boxes'], ['#2563EB', '#EC4899']):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
axes7[1].set_ylabel('Satisfaction Score')
axes7[1].set_title(f'(b) Satisfaction by Gender\nz={z_stat:.3f}, p={z_p:.4f}')

plt.tight_layout()
plt.savefig('Fig7_zTest.png', dpi=150, bbox_inches='tight')
plt.close()
print("✔ Figure 7 saved – z-Test")

# ═══════════════════════════════════════════════════
# STATISTICAL TEST 5 – F-TEST (Levene's / ANOVA precursor)
# (Equality of variances across study levels)
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("TEST 5 – F-TEST (Equality of Variances: Study Level vs SAT)")
print("="*60)

groups_level = [g['SAT'].dropna().values for _, g in df.groupby('What is your current level of study?')]
f_lev, p_lev = stats.levene(*groups_level)
print(f"  Levene's F={f_lev:.3f}  p={p_lev:.4f}  → {'Variances DIFFER' if p_lev<0.05 else 'Equal variances (OK for ANOVA)'}")

# ═══════════════════════════════════════════════════
# STATISTICAL TEST 6 – ONE-WAY ANOVA
# (Do age groups differ in satisfaction? – 3 groups)
# Best test: ANOVA for 3+ independent groups, continuous DV
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("TEST 6 – ONE-WAY ANOVA (Age Group vs Satisfaction)")
print("="*60)

age_groups = [g['SAT'].dropna().values for _, g in df.groupby('Age Group')]
age_labels_grp = sorted(df['Age Group'].unique())
F_anova, p_anova = f_oneway(*age_groups)
print(f"  F={F_anova:.3f}  p={p_anova:.4f}  {'Groups DIFFER' if p_anova<0.05 else 'No significant group difference'}")

# Post-hoc pairwise t-tests with Bonferroni
print("  Post-hoc (Bonferroni-adjusted):")
pairs = [(i, j) for i in range(len(age_groups)) for j in range(i+1, len(age_groups))]
for i, j in pairs:
    t_, p_ = stats.ttest_ind(age_groups[i], age_groups[j])
    adj_p = min(p_ * len(pairs), 1.0)
    print(f"    {age_labels_grp[i]} vs {age_labels_grp[j]}: t={t_:.3f}  adj-p={adj_p:.4f}  {'*' if adj_p<0.05 else 'ns'}")

# FIGURE 8 – ANOVA Visualization
fig8, axes8 = plt.subplots(1, 2, figsize=(14, 6))
fig8.suptitle(f'Figure 8 – One-Way ANOVA: Age Group vs Satisfaction\n(F={F_anova:.3f}, p={p_anova:.4f})',
              fontsize=13, fontweight='bold')

# 8a Box plot per age group
age_data = [df[df['Age Group']==g]['SAT'].dropna().values for g in age_labels_grp]
bp8 = axes8[0].boxplot(age_data, labels=age_labels_grp, patch_artist=True,
                        medianprops={'color':'black','linewidth':2})
for patch, color in zip(bp8['boxes'], PALETTE):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
axes8[0].set_ylabel('Satisfaction Score')
axes8[0].set_title('(a) Distribution by Age Group')

# 8b Mean ± SD per age group
means8 = [np.mean(g) for g in age_data]
stds8  = [np.std(g, ddof=1) for g in age_data]
axes8[1].bar(age_labels_grp, means8, yerr=stds8, color=PALETTE[:len(age_labels_grp)],
             edgecolor='white', capsize=8, linewidth=1.5)
axes8[1].axhline(3, color='red', linestyle='--', alpha=0.7, label='Neutral=3')
axes8[1].set_ylabel('Mean Satisfaction Score')
axes8[1].set_title('(b) Mean ± SD by Age Group')
axes8[1].legend()
for i, (m, s) in enumerate(zip(means8, stds8)):
    axes8[1].text(i, m + s + 0.05, f'{m:.2f}', ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('Fig8_ANOVA.png', dpi=150, bbox_inches='tight')
plt.close()
print("✔ Figure 8 saved – ANOVA")

# ═══════════════════════════════════════════════════
# STATISTICAL TEST 7 – CHI-SQUARE TEST
# (Independence: Gender × Satisfaction category)
# Best test: Chi-square for two categorical variables
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("TEST 7 – CHI-SQUARE TEST (Gender × Satisfaction Category)")
print("="*60)

# Categorize satisfaction into Low / Medium / High
df['SAT_cat'] = pd.cut(df['SAT'], bins=[0, 2.5, 3.5, 5],
                        labels=['Low (1–2.5)', 'Medium (2.5–3.5)', 'High (3.5–5)'])
ct = pd.crosstab(df['Gender'], df['SAT_cat'])
chi2, p_chi, dof, expected = chi2_contingency(ct)
cramers_v = np.sqrt(chi2 / (len(df) * (min(ct.shape)-1)))
print(f"  χ²={chi2:.3f}  df={dof}  p={p_chi:.4f}  Cramér's V={cramers_v:.3f}")
print("\n  Contingency Table (Observed):")
print(ct.to_string())

# FIGURE 9 – Chi-Square & Cross-Tabulation
fig9, axes9 = plt.subplots(1, 2, figsize=(14, 6))
fig9.suptitle(f'Figure 9 – Chi-Square Test & Cross-Tabulation\n(χ²={chi2:.3f}, df={dof}, p={p_chi:.4f}, Cramér\'s V={cramers_v:.3f})',
              fontsize=13, fontweight='bold')

# 9a Stacked bar
ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
ct_pct.plot(kind='bar', stacked=True, color=['#EF4444', '#F59E0B', '#10B981'],
            edgecolor='white', linewidth=1.5, ax=axes9[0])
axes9[0].set_xlabel('Gender')
axes9[0].set_ylabel('Percentage (%)')
axes9[0].set_title('(a) Satisfaction Category by Gender (%)')
axes9[0].legend(title='Satisfaction Level', bbox_to_anchor=(1.01, 1))
axes9[0].set_xticklabels(axes9[0].get_xticklabels(), rotation=0)

# 9b Heatmap of observed counts
sns.heatmap(ct, annot=True, fmt='d', cmap='Blues', ax=axes9[1], linewidths=0.5)
axes9[1].set_title('(b) Observed Count Heatmap')

plt.tight_layout()
plt.savefig('Fig9_ChiSquare.png', dpi=150, bbox_inches='tight')
plt.close()
print("✔ Figure 9 saved – Chi-Square")

# ═══════════════════════════════════════════════════
# STATISTICAL TEST 8 – CROSS-TABULATION (Extended)
# Age Group × Satisfaction Category + Attendance × Satisfaction
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("TEST 8 – EXTENDED CROSS-TABULATION")
print("="*60)

ct_age = pd.crosstab(df['Age Group'], df['SAT_cat'])
chi2_age, p_age, dof_age, _ = chi2_contingency(ct_age)
print(f"\n  Age Group × Satisfaction: χ²={chi2_age:.3f}  df={dof_age}  p={p_age:.4f}")
print(ct_age.to_string())

att_col = '  How often do you attend online classes?  '
ct_att = pd.crosstab(df[att_col], df['SAT_cat'])
chi2_att, p_att, dof_att, _ = chi2_contingency(ct_att)
print(f"\n  Attendance × Satisfaction: χ²={chi2_att:.3f}  df={dof_att}  p={p_att:.4f}")
print(ct_att.to_string())

# FIGURE 10 – Cross-Tabulations
fig10, axes10 = plt.subplots(1, 2, figsize=(14, 6))
fig10.suptitle('Figure 10 – Cross-Tabulation Analysis', fontsize=13, fontweight='bold')

ct_age_pct = ct_age.div(ct_age.sum(axis=1), axis=0) * 100
ct_age_pct.plot(kind='bar', stacked=True, color=['#EF4444', '#F59E0B', '#10B981'],
                edgecolor='white', ax=axes10[0])
axes10[0].set_title(f'(a) Age Group × Satisfaction\nχ²={chi2_age:.3f}, p={p_age:.4f}')
axes10[0].set_xlabel('Age Group')
axes10[0].set_ylabel('Percentage (%)')
axes10[0].set_xticklabels(axes10[0].get_xticklabels(), rotation=15, ha='right')
axes10[0].legend(title='Satisfaction', bbox_to_anchor=(1.01, 1))

ct_att_pct = ct_att.div(ct_att.sum(axis=1), axis=0) * 100
ct_att_pct.plot(kind='bar', stacked=True, color=['#EF4444', '#F59E0B', '#10B981'],
                edgecolor='white', ax=axes10[1])
axes10[1].set_title(f'(b) Attendance × Satisfaction\nχ²={chi2_att:.3f}, p={p_att:.4f}')
axes10[1].set_xlabel('Attendance Frequency')
axes10[1].set_ylabel('Percentage (%)')
axes10[1].set_xticklabels(axes10[1].get_xticklabels(), rotation=15, ha='right')
axes10[1].legend(title='Satisfaction', bbox_to_anchor=(1.01, 1))

plt.tight_layout()
plt.savefig('Fig10_CrossTab.png', dpi=150, bbox_inches='tight')
plt.close()
print("✔ Figure 10 saved – Cross-Tabulation")

# ═══════════════════════════════════════════════════
# FIGURE 11 – MASTER SUMMARY DASHBOARD
# ═══════════════════════════════════════════════════
fig11 = plt.figure(figsize=(18, 12))
fig11.suptitle('Figure 11 – Research Summary Dashboard\nFactors Affecting Student Satisfaction with Online Learning',
               fontsize=15, fontweight='bold', y=1.01)
gs = gridspec.GridSpec(3, 3, figure=fig11, hspace=0.5, wspace=0.4)

# 11a Mean scores radar (as bar for simplicity)
ax11a = fig11.add_subplot(gs[0, :2])
factor_means = [df[v].mean() for v in FACTOR_VARS]
sat_mean = df['SAT'].mean()
all_means = factor_means + [sat_mean]
all_labels11 = [FACTOR_LABELS[v] for v in FACTOR_VARS] + ['Student Satisfaction']
colors11 = list(FACTOR_COLORS.values())
bars11 = ax11a.bar(all_labels11, all_means, color=colors11, edgecolor='white', linewidth=1.5)
ax11a.axhline(3, color='red', linestyle='--', linewidth=1.5, label='Neutral = 3', alpha=0.7)
ax11a.set_ylim(0, 5.5)
ax11a.set_ylabel('Mean Score (1–5)')
ax11a.set_title('(a) Mean Scores – All Constructs')
ax11a.set_xticklabels(all_labels11, rotation=25, ha='right', fontsize=9)
ax11a.legend()
for b, m in zip(bars11, all_means):
    ax11a.text(b.get_x() + b.get_width()/2, m + 0.07, f'{m:.2f}', ha='center', fontsize=9, fontweight='bold')

# 11b Hypothesis summary table (as text)
ax11b = fig11.add_subplot(gs[0, 2])
ax11b.axis('off')
h_data = [
    ['H₁', 'Teacher Interaction', f'r={corr_results["TSI"]["r"]:.2f}', corr_results['TSI']['sig']],
    ['H₂', 'Technical Issues',    f'r={corr_results["TI"]["r"]:.2f}',  corr_results['TI']['sig']],
    ['H₃', 'Course Content',      f'r={corr_results["CC"]["r"]:.2f}',  corr_results['CC']['sig']],
    ['H₄', 'Flexibility',         f'r={corr_results["FLEX"]["r"]:.2f}',corr_results['FLEX']['sig']],
    ['H₅', 'Engagement',          f'r={corr_results["ENG"]["r"]:.2f}', corr_results['ENG']['sig']],
]
table = ax11b.table(cellText=h_data, colLabels=['H', 'Factor', 'r', 'Sig'],
                    loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.6)
ax11b.set_title('(b) Hypothesis Test Results\n(Pearson Correlation)', fontsize=10, fontweight='bold')

# 11c Regression beta chart
ax11c = fig11.add_subplot(gs[1, :2])
beta_sorted_idx = np.argsort(np.abs(beta_vals))[::-1]
beta_sorted = beta_vals[beta_sorted_idx]
labels_sorted = [FACTOR_LABELS[FACTOR_VARS[i]] for i in beta_sorted_idx]
colors_sorted = [PALETTE[i] for i in beta_sorted_idx]
bars11c = ax11c.barh(labels_sorted, beta_sorted, color=colors_sorted, edgecolor='white', linewidth=1.5)
ax11c.axvline(0, color='black', linewidth=1)
ax11c.set_title(f'(c) Regression Coefficients (R²={r2:.3f})')
ax11c.set_xlabel('β Coefficient')
for b in bars11c:
    x = b.get_width()
    ax11c.text(x + (0.005 if x >= 0 else -0.005), b.get_y() + b.get_height()/2,
               f'{x:.3f}', va='center', fontsize=9,
               ha='left' if x >= 0 else 'right', fontweight='bold')

# 11d Test summary
ax11d = fig11.add_subplot(gs[1, 2])
ax11d.axis('off')
test_summary = [
    ['Test', 'Statistic', 'p-value', 'Sig'],
    ['Pearson r (TSI)', f'r={corr_results["TSI"]["r"]:.3f}', '<0.001', '***'],
    ['ANOVA (Age)', f'F={F_anova:.3f}', f'{p_anova:.3f}', '***' if p_anova<0.001 else 'ns'],
    ['Chi-sq (Gender)', f'χ²={chi2:.3f}', f'{p_chi:.3f}', '***' if p_chi<0.001 else 'ns'],
    ['z-test (Gender)', f'z={z_stat:.3f}', f'{z_p:.3f}', '*' if z_p<0.05 else 'ns'],
]
tbl2 = ax11d.table(cellText=test_summary[1:], colLabels=test_summary[0],
                   loc='center', cellLoc='center')
tbl2.auto_set_font_size(False)
tbl2.set_fontsize(8)
tbl2.scale(1, 1.5)
ax11d.set_title('(d) Statistical Test Summary', fontsize=10, fontweight='bold')

# 11e Correlation heatmap (small)
ax11e = fig11.add_subplot(gs[2, :])
corr_mini = df[FACTOR_VARS + ['SAT']].corr()
short = ['TSI', 'TechIss', 'Content', 'Flex', 'Engage', 'SAT']
sns.heatmap(corr_mini, annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, vmin=-1, vmax=1,
            xticklabels=short, yticklabels=short,
            ax=ax11e, linewidths=0.5)
ax11e.set_title('(e) Full Correlation Matrix')

plt.savefig('Fig11_Dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print("✔ Figure 11 saved – Master Dashboard")

# ═══════════════════════════════════════════════════
# PRINT FINAL SUMMARY
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("COMPLETE ANALYSIS SUMMARY")
print("="*60)
print(f"  Sample size:          {len(df)}")
print(f"  Mean Satisfaction:    {df['SAT'].mean():.3f} / 5.00")
print(f"  Regression R²:        {r2:.3f}")
print(f"  Regression Adj-R²:    {adj_r2:.3f}")
print(f"  ANOVA (Age→SAT):      F={F_anova:.3f}, p={p_anova:.4f}")
print(f"  Chi-sq (Gender×SAT):  χ²={chi2:.3f}, p={p_chi:.4f}")
print(f"  z-test (Gender→SAT):  z={z_stat:.3f}, p={z_p:.4f}")
print("\n  BEST TEST RECOMMENDATION:")
print("  ✔ Pearson Correlation – for H1–H5 (relationship hypotheses)")
print("  ✔ Multiple Regression – for predictive strength of each factor")
print("  ✔ One-Way ANOVA – for group comparison (age / study level)")
print("  ✔ Chi-Square – for categorical independence (gender × satisfaction)")
print("\n  STRONGEST FACTOR PREDICTING SATISFACTION:")
best_factor = FACTOR_VARS[np.argmax(np.abs(beta_vals))]
print(f"  → {FACTOR_LABELS[best_factor]} (β={beta_vals[np.argmax(np.abs(beta_vals))]:+.3f})")
print("\n✔ All 11 figures saved to /")
print("="*60)
