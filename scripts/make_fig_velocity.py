"""3.3절 그림. 값은 이미 측정해 둔 것 (SportsMOT train 40개 영상, KARMA_1단계_앵커실험.ipynb 5번 셀과 같은 정의)."""
import os
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'font.size': 8, 'axes.linewidth': .6, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
C = np.array([1, .647, .608, .578, .558, .564, .521, .493, .494, .477, .473, .427, .404, .387, .372, .369, .295, .315, .296, .25, .27,
              .239, .221, .207, .194, .189, .188, .152, .14, .129, .122, .104, .092, .082, .073, .097, .056, .048, .04, .032, .028])
s = np.arange(41); x = s[1:31]
rmse = np.sqrt(((.71 * np.exp(-x / 19.8) - C[1:31]) ** 2).mean())
assert abs(rmse - .0230) < 5e-4, rmse                     # 노트북에 기록된 맞춤 오차와 같은지 확인
B, G = '#2a78d6', '#777777'
fig, ax = plt.subplots(1, 2, figsize=(3.3, 1.65), width_ratios=[1.15, 1.35])
b = ax[0].bar([0, 1, 2], [55, 31, 14], color=[B, '#b9b9b9', '#b9b9b9'], width=.62)
ax[0].bar_label(b, fmt='%d%%', padding=1.5)
ax[0].set(xticks=[0, 1, 2], xticklabels=['Less', 'Further', 'Opposite'], ylim=(0, 66), yticks=[0, 20, 40, 60], ylabel='Cases (%)')
ax[0].tick_params(axis='x', length=0, labelsize=6.5); ax[0].set_title('(a) Motion vs. CV forecast', fontsize=8)
ax[1].axhline(0, c='k', lw=.6)
ax[1].plot(s, C, 'o', c=B, ms=2, label='Measured')
ax[1].plot(s[1:], .71 * np.exp(-s[1:] / 19.8), c=G, lw=1, label='Exponential fit')
ax[1].set(xlim=(-1, 41), ylim=(-.12, 1.05), xticks=[0, 10, 20, 30, 40], yticks=[0, .5, 1], xlabel='Lag $s$ (frames)', ylabel='$C(s)$')
ax[1].legend(frameon=False, fontsize=7, loc='upper right'); ax[1].set_title('(b) Velocity autocorrelation', fontsize=8)
fig.tight_layout(pad=.3, w_pad=.9)
o = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(o, 'fig_velocity.pdf')); fig.savefig(os.path.join(o, 'fig_velocity.png'), dpi=300)
