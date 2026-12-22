"""3장 전체 구조도. 기호는 본문 식 (2)~(6)과 같다. 궤적은 설명용 그림."""
import os
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix', 'font.size': 8.5, 'pdf.fonttype': 42})
INK, FIX, LRN, BLUE, ORG = '#1a1a1a', '#e3edf9', '#fdebd8', '#0b5fa5', '#c8641b'
W, H = 6.9, 1.95
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, W), ylim=(0, H)); ax.axis('off')
TOP, BOT, MID = 1.62, .62, 1.1

def box(x, y, w, text, fc, ec, h=.46):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0,rounding_size=.05', fc=fc, ec=ec, lw=.9, zorder=3))
    ax.text(x, y, text, ha='center', va='center', zorder=4, linespacing=1.15)
def line(*p, head=True):
    p = np.array(p, float)
    if len(p) > 2: ax.plot(*p[:-1].T, c=INK, lw=.9, zorder=2, solid_joinstyle='miter')
    ax.annotate('', p[-1], p[-2], arrowprops=dict(arrowstyle='-|>' if head else '-', lw=.9, color=INK, shrinkA=0, shrinkB=0, mutation_scale=8), zorder=2)
def plus(x, y):
    ax.add_patch(Circle((x, y), .09, fc='white', ec=INK, lw=.9, zorder=4))
    for a in ((.05, 0), (0, .05)): ax.plot([x - a[0], x + a[0]], [y - a[1], y + a[1]], c=INK, lw=.9, zorder=5)
def lab(x, y, t, **k): ax.text(x, y, t, ha=k.pop('ha', 'center'), va=k.pop('va', 'center'), **k)

# 입력: 관측한 박스
tx = np.linspace(.13, 1.07, 10); ty = 1.0 + .34 * np.sin((tx - .13) * 1.5)
for i, (a, b) in enumerate(zip(tx, ty)):
    c = BLUE if i >= 4 else '#9a9a9a'
    ax.add_patch(Rectangle((a - .045, b - .1), .09, .2, fill=False, ec=c, lw=.8, zorder=3)); ax.plot(a, b, '.', c=c, ms=2.5, zorder=3)
lab(.6, 1.75, 'Observed boxes\nup to frame $t$', linespacing=1.1)
lab(.8, .93, r'$\mathbf{x}_{t-5:t}$', color=BLUE)
# 위: 앵커 (학습 없음)
box(2.0, TOP, .86, 'Kalman\nfilter', FIX, BLUE); box(3.5, TOP, .98, 'OU decay\n' + r'$\mathbf{p}_{\rm KF}+\Phi(g)\,\mathbf{v}_{\rm KF}$', FIX, BLUE); box(4.78, TOP, .74, 'Anchor\n' + r'$\mathbf{A}(g)$', FIX, BLUE)
line((1.2, 1.36), (1.38, 1.36), (1.38, TOP), (1.57, TOP)); line((2.43, TOP), (3.01, TOP)); line((3.99, TOP), (4.41, TOP))
lab(2.72, TOP + .12, r'$\mathbf{p}_{\rm KF},\mathbf{v}_{\rm KF}$', fontsize=8)
# 아래: 네트워크 (학습)
box(2.0, BOT, .86, 'History\nencoder', LRN, ORG); box(3.72, BOT, .8, 'HMINet', LRN, ORG); box(4.78, BOT, .74, 'Scale\n' + r'$\times\,\mathbf{\sigma}(g)$', FIX, BLUE)
line((1.2, 1.22), (1.38, 1.22), (1.38, BOT), (1.57, BOT)); lab(1.3, .46, 'last six', color=BLUE, fontsize=8)
plus(2.85, BOT); line((2.43, BOT), (2.76, BOT)); line((2.94, BOT), (3.32, BOT)); line((4.12, BOT), (4.41, BOT))
lab(4.27, BOT + .11, r'$\hat{\mathbf{z}}_0$')
line((4.78, TOP - .23), (4.78, MID), (3.5, MID)); lab(4.13, MID + .1, r'anchor offset $\mathbf{d}$', fontsize=8)
box(3.3, MID, .4, 'MLP', LRN, ORG, .2); line((3.1, MID), (2.85, MID), (2.85, BOT + .09))
box(2.85, .24, .4, 'MLP', LRN, ORG, .2); line((2.85, .34), (2.85, BOT - .09)); line((2.4, .24), (2.65, .24)); lab(2.36, .24, 'gap $g$', ha='right', fontsize=8)
# 합과 출력
plus(5.5, 1.12); line((5.15, TOP), (5.5, TOP), (5.5, 1.21)); line((5.15, BOT), (5.5, BOT), (5.5, 1.03)); line((5.59, 1.12), (5.86, 1.12))
lab(5.56, BOT - .02, 'correction', ha='left', va='top', fontsize=8)
p0, a1, x1 = (5.98, .98), (6.42, 1.1), (6.62, 1.28)
ax.plot(*zip(p0, a1), '--', c=BLUE, lw=.9); line(a1, x1)
for (a, b), c, ls in ((p0, '#9a9a9a', '-'), (a1, BLUE, '--'), (x1, ORG, '-')):
    ax.add_patch(Rectangle((a - .06, b - .13), .12, .26, fill=False, ec=c, lw=1, ls=ls, zorder=3))
lab(5.98, .75, r'$\mathbf{x}_t$', color='#666666'); lab(6.42, .86, r'$\mathbf{A}(g)$', color=BLUE); lab(6.62, 1.52, r'$\hat{\mathbf{x}}_{t+g}$', color=ORG)
lab(6.35, 1.8, 'Predicted box')
# 범례
for x, fc, ec, t in ((.12, FIX, BLUE, 'Fixed (set before training)'), (.12, LRN, ORG, 'Learned')):
    y = .26 if fc == FIX else .1
    ax.add_patch(Rectangle((x, y - .045), .13, .09, fc=fc, ec=ec, lw=.8)); lab(x + .19, y, t, ha='left', fontsize=7.5)
o = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(o, 'fig_overview.pdf')); fig.savefig(os.path.join(o, 'fig_overview.png'), dpi=300)
