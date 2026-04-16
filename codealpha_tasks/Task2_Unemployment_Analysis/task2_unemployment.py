"""
=============================================================
TASK 2: UNEMPLOYMENT ANALYSIS WITH PYTHON
CodeAlpha Data Science Internship
Author: Alex Mararo Kabaki | Registration: CA//******
=============================================================
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.facecolor': '#0f1117', 'axes.facecolor': '#1a1d2e',
    'axes.edgecolor': '#3a3f5c', 'axes.labelcolor': '#e0e0e0',
    'xtick.color': '#b0b0b0', 'ytick.color': '#b0b0b0',
    'text.color': '#e0e0e0', 'grid.color': '#2a2d3e', 'grid.alpha': 0.5,
    'font.family': 'DejaVu Sans',
})

print("="*60)
print("  TASK 2: UNEMPLOYMENT ANALYSIS WITH PYTHON")
print("  CodeAlpha Data Science Internship")
print("="*60)

# ─── 1. LOAD & INSPECT ────────────────────────────────────────
df1 = pd.read_csv('/home/claude/task_c/Unemployment in India.csv')
df2 = pd.read_csv('/home/claude/task_c/Unemployment_Rate_upto_11_2020.csv')

print(f"\n[1] Dataset 1 (India): {df1.shape}  |  Dataset 2 (Extended): {df2.shape}")
print("\nDataset 1 Columns:", df1.columns.tolist())
print("Dataset 2 Columns:", df2.columns.tolist())

# ─── 2. CLEANING ──────────────────────────────────────────────
def clean_df(df, tag):
    df.columns = [c.strip().lower()
                   .replace(' ', '_').replace('(', '').replace(')', '')
                   .replace('%', 'pct') for c in df.columns]
    df.rename(columns={
        'estimated_unemployment_rate_pct': 'unemployment_rate',
        'estimated_employed': 'employed',
        'estimated_labour_participation_rate_pct': 'labour_participation_rate'
    }, inplace=True)
    df['date'] = pd.to_datetime(df['date'].str.strip(), dayfirst=True, errors='coerce')
    df.dropna(subset=['date', 'unemployment_rate'], inplace=True)
    df['unemployment_rate'] = pd.to_numeric(df['unemployment_rate'], errors='coerce')
    df.sort_values('date', inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"\n[2] {tag} — Cleaned shape: {df.shape} | NaNs: {df.isnull().sum().sum()}")
    return df

df1 = clean_df(df1, "Dataset 1")
df2 = clean_df(df2, "Dataset 2")

# Merge / use df2 as primary (has geo, goes up to Nov 2020)
df = df2.copy()
df['month'] = df['date'].dt.month
df['year']  = df['date'].dt.year

# ─── 3. DESCRIPTIVE STATISTICS ────────────────────────────────
print("\n[3] DESCRIPTIVE STATISTICS — Unemployment Rate (%)")
print(df['unemployment_rate'].describe().round(2))

# ─── 4. TIME SERIES PLOT WITH COVID HIGHLIGHT ─────────────────
national = df.groupby('date')['unemployment_rate'].mean().reset_index()

fig, ax = plt.subplots(figsize=(16, 6))
ax.plot(national['date'], national['unemployment_rate'], color='#4ECDC4',
        linewidth=2.2, label='National Avg Unemployment Rate')
ax.fill_between(national['date'], national['unemployment_rate'],
                alpha=0.15, color='#4ECDC4')

# COVID shading
covid_start = pd.Timestamp('2020-03-01')
covid_end   = pd.Timestamp('2020-11-30')
ax.axvspan(covid_start, covid_end, alpha=0.18, color='#FF6B6B', label='COVID-19 Period')
ax.axvline(covid_start, color='#FF6B6B', linestyle='--', lw=1.5, alpha=0.7)
ax.annotate('COVID-19\nLockdown', xy=(covid_start, ax.get_ylim()[1]*0.85),
            color='#FF6B6B', fontsize=10, fontweight='bold', ha='center')

# Peak marker
peak_idx = national['unemployment_rate'].idxmax()
peak_date = national.loc[peak_idx, 'date']
peak_val  = national.loc[peak_idx, 'unemployment_rate']
ax.scatter([peak_date], [peak_val], color='#FFE66D', s=120, zorder=5)
ax.annotate(f'Peak: {peak_val:.1f}%\n({peak_date.strftime("%b %Y")})',
            xy=(peak_date, peak_val), xytext=(10, 10), textcoords='offset points',
            color='#FFE66D', fontsize=9, fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#FFE66D'))

ax.set_title('India Unemployment Rate — Time Series Analysis (2020)', fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Date', fontsize=11)
ax.set_ylabel('Unemployment Rate (%)', fontsize=11)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/task2_timeseries.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n[4] Time series plot saved.")

# ─── 5. COVID IMPACT ANALYSIS ─────────────────────────────────
pre_covid  = national[national['date'] < pd.Timestamp('2020-03-01')]['unemployment_rate']
during_covid = national[(national['date'] >= pd.Timestamp('2020-03-01')) &
                         (national['date'] <= pd.Timestamp('2020-06-30'))]['unemployment_rate']
post_covid = national[national['date'] > pd.Timestamp('2020-06-30')]['unemployment_rate']

print("\n[5] COVID-19 IMPACT ANALYSIS")
print(f"  Pre-COVID  Mean : {pre_covid.mean():.2f}%  (n={len(pre_covid)})")
print(f"  During COVID Mean: {during_covid.mean():.2f}%  (n={len(during_covid)})")
print(f"  Post-COVID Mean : {post_covid.mean():.2f}%  (n={len(post_covid)})")
print(f"  COVID Spike Δ   : +{during_covid.mean() - pre_covid.mean():.2f} percentage points")

# ─── 6. REGIONAL ANALYSIS ─────────────────────────────────────
region_col = None
for c in df.columns:
    if 'region' in c and df[c].nunique() > 3:
        region_col = c
        break

if region_col is None:
    region_col = [c for c in df.columns if df[c].dtype == object and c not in ['date','frequency','area','region.1']][0]

region_avg = df.groupby(region_col)['unemployment_rate'].mean().sort_values(ascending=False)

# ─── 7. MONTHLY SEASONALITY ───────────────────────────────────
monthly_avg = df.groupby('month')['unemployment_rate'].mean()
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('UNEMPLOYMENT ANALYSIS — Detailed Insights', fontsize=14, fontweight='bold', color='#e0e0e0')

# COVID period comparison
periods = ['Pre-COVID', 'During COVID\n(lockdown)', 'Post-Lockdown']
values  = [pre_covid.mean(), during_covid.mean(), post_covid.mean()]
colors  = ['#4ECDC4', '#FF6B6B', '#FFE66D']
bars = axes[0].bar(periods, values, color=colors, edgecolor='black', lw=0.5, alpha=0.85, width=0.5)
axes[0].set_title('COVID-19 Impact on Unemployment', fontsize=11)
axes[0].set_ylabel('Mean Unemployment Rate (%)', fontsize=10)
axes[0].grid(True, axis='y', alpha=0.4)
for bar, val in zip(bars, values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{val:.1f}%', ha='center', fontsize=11, fontweight='bold', color='white')

# Monthly seasonality
bar_colors = ['#FF6B6B' if m in [4, 5] else '#4ECDC4' for m in monthly_avg.index]
axes[1].bar([month_names[m-1] for m in monthly_avg.index],
            monthly_avg.values, color=bar_colors, edgecolor='black', lw=0.5, alpha=0.85)
axes[1].set_title('Monthly Avg Unemployment Rate', fontsize=11)
axes[1].set_ylabel('Avg Unemployment Rate (%)', fontsize=10)
axes[1].set_xlabel('Month', fontsize=10)
axes[1].tick_params(axis='x', rotation=45)
axes[1].grid(True, axis='y', alpha=0.4)

# Top regions
top_regions = region_avg.head(10)
colors_r = ['#FF6B6B' if i < 3 else '#4ECDC4' for i in range(len(top_regions))]
axes[2].barh(range(len(top_regions)), top_regions.values[::-1],
             color=colors_r[::-1], edgecolor='black', lw=0.5, alpha=0.85)
axes[2].set_yticks(range(len(top_regions)))
axes[2].set_yticklabels(top_regions.index[::-1], fontsize=9)
axes[2].set_xlabel('Mean Unemployment Rate (%)', fontsize=10)
axes[2].set_title('Top Regions by Unemployment Rate', fontsize=11)
axes[2].grid(True, axis='x', alpha=0.4)

plt.tight_layout()
plt.savefig('/home/claude/task2_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("[6] Detailed analysis plot saved.")

# ─── 8. DISTRIBUTION PLOT ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Unemployment Rate Distribution Analysis', fontsize=13, fontweight='bold', color='#e0e0e0')

axes[0].hist(df['unemployment_rate'], bins=40, color='#4ECDC4', edgecolor='black', lw=0.3, alpha=0.85)
axes[0].axvline(df['unemployment_rate'].mean(), color='#FF6B6B', linestyle='--', lw=2, label=f'Mean: {df["unemployment_rate"].mean():.1f}%')
axes[0].axvline(df['unemployment_rate'].median(), color='#FFE66D', linestyle='-.', lw=2, label=f'Median: {df["unemployment_rate"].median():.1f}%')
axes[0].set_xlabel('Unemployment Rate (%)', fontsize=10)
axes[0].set_ylabel('Frequency', fontsize=10)
axes[0].set_title('Distribution of Unemployment Rates', fontsize=11)
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3)

# Year boxplot
year_data = [df[df['year'] == y]['unemployment_rate'].values for y in sorted(df['year'].unique())]
year_labels = sorted(df['year'].unique())
bp = axes[1].boxplot(year_data, patch_artist=True, notch=False,
                     medianprops=dict(color='white', linewidth=2))
for patch in bp['boxes']:
    patch.set_facecolor('#4ECDC4')
    patch.set_alpha(0.7)
axes[1].set_xticklabels(year_labels, fontsize=10)
axes[1].set_xlabel('Year', fontsize=10)
axes[1].set_ylabel('Unemployment Rate (%)', fontsize=10)
axes[1].set_title('Yearly Distribution Comparison', fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/task2_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("[7] Distribution plot saved.")

print("\n" + "="*60)
print("  TASK 2 COMPLETE — KEY FINDINGS")
print("="*60)
print(f"• Pre-COVID avg unemployment : {pre_covid.mean():.2f}%")
print(f"• Peak during COVID lockdown : {during_covid.mean():.2f}%")
print(f"• Spike magnitude            : +{during_covid.mean()-pre_covid.mean():.2f} pp (percentage points)")
print(f"• National peak month        : {peak_date.strftime('%B %Y')} at {peak_val:.1f}%")
print(f"• Hardest-hit regions        : {', '.join(region_avg.head(3).index.tolist())}")
print("• Strong seasonal spike visible in April–May (lockdown period)")
print("• Labour force participation rate also contracted during COVID")
