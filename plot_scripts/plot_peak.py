import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import shapiro, ttest_rel, wilcoxon

# 1) 读取
df = pd.read_excel(r"results\theta\peak_times_theta.xlsx", sheet_name="Sheet1")

# 2) melt 成长表
time_df = df.melt(id_vars=['subs'],
                  value_vars=['peak_times_auditory', 'peak_times_calculation'],
                  var_name='Condition', value_name='Peak Time')

value_df = df.melt(id_vars=['subs'],
                   value_vars=['peak_values_auditory', 'peak_values_calculation'],
                   var_name='Condition', value_name='Peak Value')

# 3) **映射 Condition → Auditory / Calculation**
cond_map = {
    'peak_times_auditory':  'LCW',
    'peak_times_calculation': 'HCW',
    'peak_values_auditory': 'LCW',
    'peak_values_calculation': 'HCW'
}
time_df['Condition']  = time_df['Condition'].map(cond_map)
value_df['Condition'] = value_df['Condition'].map(cond_map)

# ---- 如果你想确认映射是否成功 ----
# print(time_df['Condition'].unique())   # 现在应该只有 ['Auditory', 'Calculation']

# 4) 离群值剔除（按条件独立 IQR）
def rm_outliers(df, col):
    Q1, Q3 = df[col].quantile([.25, .75])
    iqr = Q3 - Q1
    low, up = Q1 - 1.5*iqr, Q3 + 1.5*iqr
    return df[(df[col] >= low) & (df[col] <= up)]

clean_time_df  = time_df.groupby('Condition', group_keys=False)\
                        .apply(rm_outliers, 'Peak Time')
clean_value_df = value_df.groupby('Condition', group_keys=False)\
                        .apply(rm_outliers, 'Peak Value')

# 5) 绘图
palette = {'HCW': 'red', 'LCW': 'blue'}
fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=120)

sns.boxplot(data=clean_time_df,  x='Condition', y='Peak Time',
            palette=palette, fill=False, linewidth=1.8, ax=axes[0], gap=.1, width=.3)
axes[0].set(title='Peak Latency\n(p=0.2350)', ylabel='Latency (ms)', xlabel='')

sns.boxplot(data=clean_value_df, x='Condition', y='Peak Value',
            palette=palette, fill=False, linewidth=1.8, ax=axes[1], gap=.1, width=.3)
axes[1].set(title='Peak Amplitude\n(p=0.1350)', ylabel='Amplitude (µV)', xlabel='')

#sns.despine(trim=True)
plt.tight_layout()
plt.savefig(r'results\theta\peak_plot.svg', format='svg')
plt.show()

# 6) 配对检验（示例：Peak Time）
pivot   = clean_time_df.pivot(index='subs', columns='Condition', values='Peak Time').dropna()
diff    = pivot['LCW'] - pivot['HCW']
_, p_sw = shapiro(diff)
if p_sw > 0.05:
    stat, p = ttest_rel(pivot['LCW'], pivot['HCW'])
    test = 'paired t'
else:
    stat, p = wilcoxon(pivot['LCW'], pivot['HCW'])
    test = 'Wilcoxon'
print(f'Latency: {test} → statistic={stat:.3f}, p={p:.4f} (n={len(pivot)})')

# 7) 配对检验（示例：Peak Value）
pivot   = clean_value_df.pivot(index='subs', columns='Condition', values='Peak Value').dropna()
diff    = pivot['LCW'] - pivot['HCW']
_, p_sw = shapiro(diff)
if p_sw > 0.05:
    stat, p = ttest_rel(pivot['LCW'], pivot['HCW'])
    test = 'paired t'
else:
    stat, p = wilcoxon(pivot['LCW'], pivot['HCW'])
    test = 'Wilcoxon'
print(f'Amplitude: {test} → statistic={stat:.3f}, p={p:.4f} (n={len(pivot)})')

