from turtle import width
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import numpy as np
import pandas as pd
# 设置字体
plt.rcParams['font.family'] = 'Times New Roman'

# fullband_acc = pd.read_excel('results copy/fullband_data/scores2_fullband.xlsx')
# delta_acc = pd.read_excel('results copy/delta_data/scores2_delta.xlsx')
# theta_acc = pd.read_excel('results copy/theta_data/scores2_theta.xlsx')
# alpha_acc = pd.read_excel('results copy/alpha_data/scores2_alpha.xlsx')
# beta_acc = pd.read_excel('results copy/beta_data/scores2_beta.xlsx')
# gamma_acc = pd.read_excel('results copy/gamma_data/scores2_gamma.xlsx')

# # 去除第一行第一列并转变为numpy数组
# fullband_acc = fullband_acc.iloc[0:,1:].values
# delta_acc = delta_acc.iloc[0:,1:].values
# theta_acc = theta_acc.iloc[0:,1:].values
# alpha_acc = alpha_acc.iloc[0:,1:].values
# beta_acc = beta_acc.iloc[0:,1:].values
# gamma_acc = gamma_acc.iloc[0:,1:].values

# def process(data):
#     return np.mean(data[:, :6], axis=1), np.mean(data[:, 6:], axis=1)

# fullband_se_auditory, fullband_se_calculation = process(fullband_acc)
# delta_se_auditory, delta_se_calculation = process(delta_acc)
# theta_se_auditory, theta_se_calculation = process(theta_acc)
# alpha_se_auditory, alpha_se_calculation = process(alpha_acc)
# beta_se_auditory, beta_se_calculation = process(beta_acc)
# gamma_se_auditory, gamma_se_calculation = process(gamma_acc)

fullband_se = np.load('results/fullband_data/se_fullband.npy')
delta_se = np.load('results/delta_data/se_delta.npy')
theta_se = np.load('results/theta_data/se_theta.npy')
alpha_se = np.load('results/alpha_data/se_alpha.npy')
beta_se = np.load('results/beta_data/se_beta.npy')
gamma_se = np.load('results/gamma_data/se_gamma.npy')

selected = [24, 33, 41, 50]#[16, 25, 34, 42]# False#[8, 9, 13, 14, 17, 18, 22, 23, 26, 27, 30, 31]

def mean_process(data, selected):
    if selected:
        data = data[:, :, selected]
    mean_temp = np.mean(data, axis=2)
    return np.mean(mean_temp[:, :6], axis=1), np.mean(mean_temp[:, 6:], axis=1)

fullband_se_auditory, fullband_se_calculation = mean_process(fullband_se, selected)
delta_se_auditory, delta_se_calculation = mean_process(delta_se, selected)
theta_se_auditory, theta_se_calculation = mean_process(theta_se, selected)
alpha_se_auditory, alpha_se_calculation = mean_process(alpha_se, selected)
beta_se_auditory, beta_se_calculation = mean_process(beta_se, selected)
gamma_se_auditory, gamma_se_calculation = mean_process(gamma_se, selected)


# creat data constructure (group1: lcl, group2:hcl)
bands = {
    'Fullband': (fullband_se_auditory, fullband_se_calculation),
    'Delta': (delta_se_auditory, delta_se_calculation),
    'Theta': (theta_se_auditory, theta_se_calculation),
    'Alpha': (alpha_se_auditory, alpha_se_calculation),
    'Beta': (beta_se_auditory, beta_se_calculation),
    'Gamma': (gamma_se_auditory, gamma_se_calculation)
}

plt.figure(figsize=(15, 8))
for i, (name, (group1, group2)) in enumerate(bands.items()):
    plt.subplot(2, 3, i+1)
    
    # convert data to dataframe
    df = pd.DataFrame({
        'LCL': group1,
        'HCL': group2
    }).melt(var_name='Group', value_name='SE')
    
    # plot boxplot
    # sns.violinplot(x='Group', y='SE', data=df, 
    #               palette=['blue', 'red'],  
    #               alpha=0.5)  
    sns.boxplot(x='Group', y='SE', data=df, palette=['blue', 'red'], fill=False, gap=.1, width=.3)
    
    # add statistical annotation
    t, p = stats.ttest_ind(group1, group2)
    plt.title(f"{name}\n(p={p:.3f})")
    plt.ylabel("Spectral Entropy")
    
plt.tight_layout(pad=3.0)
plt.savefig('results/se_righttemp.svg', format='svg')
plt.show()

