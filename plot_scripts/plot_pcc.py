import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import seaborn as sns
import pandas as pd
# Set font
plt.rcParams['font.family'] = 'Times New Roman'

# ─── 1. Read data from CSV ───
df_raw = pd.read_csv('adtnetwork pcc.csv')

# ─── 2. Parse into arrays ───
# Ensure sorting by Index to guarantee correct pairing
df_raw = df_raw.sort_values('Index')

lcw_vals = df_raw[df_raw['Type'] == 'LCL']['pcc'].values
hcw_vals = df_raw[df_raw['Type'] == 'HCL']['pcc'].values


# ─── 3. Statistical test (Paired t-test or Wilcoxon, here using t-test) ───
_, p_val = stats.ttest_rel(lcw_vals, hcw_vals)

# ─── 4. Plotting ───
plt.figure(figsize=(6, 5))

# Convert data to DataFrame format (referencing calculate_se.py format)
df = pd.DataFrame({
    'LCL': lcw_vals,
    'HCL': hcw_vals
}).melt(var_name='Group', value_name='PCC')

# Print mean and standard deviation of both groups
print(f'LCL: {lcw_vals.mean()} ± {lcw_vals.std()}')
print(f'HCL: {hcw_vals.mean()} ± {hcw_vals.std()}')

# Draw boxplot (referencing calculate_se.py style)
sns.boxplot(x='Group', y='PCC', data=df, 
           palette=['blue', 'red'],  # Use the same colors as in calculate_se.py
           fill=False, gap=.1, width=.3)

# Axis labels and title
plt.ylabel('Pearson Correlation Coefficient', fontsize=11)
plt.title(f'ADT Network Decoding\n(p = {p_val:.3f})', fontsize=12, pad=8)

# Style cleanup
plt.tight_layout(pad=3.0)
plt.savefig('results/pcc.svg', format='svg')

plt.show()
