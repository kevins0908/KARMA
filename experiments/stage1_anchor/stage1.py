"""1단계: 학습 없이 앵커만으로 g프레임 뒤 위치 예측 (val GT, 인공 마스킹).
사용: python stage1.py <train_gt_root(40개)> <val_gt_root> <out_prefix>
p0 = 마지막 관측 박스, 가린 동안 관측 없음, g = 1..16 프레임 뒤 박스를 맞춘다."""
import os, sys, json
import numpy as np

TR, VA, OUT = sys.argv[1:4]
G, HIST = 16, 5                         # 최소 관측 이력 5프레임 (DiffMOT 조건 길이와 같음)
A_OU, TAU = 0.71, 19.8                  # vacf 40개 시퀀스 맞춤값


class KF:  # ByteTrack 칼만 (xyah, 등속), 노이즈 설정 원본 그대로
    sp, sv = 1 / 20, 1 / 160
    F = np.eye(8); F[:4, 4:] = np.eye(4); Hm = np.eye(4, 8)

    def __init__(self, z):
        self.x = np.r_[z, np.zeros(4)]
        s = [2 * self.sp * z[3], 2 * self.sp * z[3], 1e-2, 2 * self.sp * z[3],
             10 * self.sv * z[3], 10 * self.sv * z[3], 1e-5, 10 * self.sv * z[3]]
        self.P = np.diag(np.square(s))

    def step(self, z):
        h = self.x[3]
        Q = np.diag(np.square([self.sp * h, self.sp * h, 1e-2, self.sp * h, self.sv * h, self.sv * h, 1e-5, self.sv * h]))
        self.x = self.F @ self.x; self.P = self.F @ self.P @ self.F.T + Q
        h = self.x[3]
        R = np.diag(np.square([self.sp * h, self.sp * h, 1e-1, self.sp * h]))
        S = self.Hm @ self.P @ self.Hm.T + R
        K = np.linalg.solve(S, self.Hm @ self.P).T
        self.x = self.x + K @ (z - self.Hm @ self.x); self.P = self.P - K @ S @ K.T


xyah = lambda b: np.c_[b[:, 0], b[:, 1], b[:, 2] / b[:, 3], b[:, 3]]
cxcywh = lambda s: np.c_[s[:, 0], s[:, 1], s[:, 2] * s[:, 3], s[:, 3]]


def collect(root):
    """각 시점 t의 (관측 박스, 직전 박스들, 칼만 상태, 미래 박스 g=1..16) 모음. 박스는 cx,cy,w,h 픽셀."""
    rows = {k: [] for k in ['b0', 'b1', 'b4', 'kx', 'fut', 'valid']}
    for seq in sorted(os.listdir(root)):
        gt = np.loadtxt(os.path.join(root, seq, 'gt', 'gt.txt'), delimiter=',')
        for tid in np.unique(gt[:, 1]):
            t = gt[gt[:, 1] == tid]; t = t[np.argsort(t[:, 0])]
            for s in np.split(t, np.where(np.diff(t[:, 0]) != 1)[0] + 1):
                if len(s) < HIST + 2:
                    continue
                b = np.c_[s[:, 2] + s[:, 4] / 2, s[:, 3] + s[:, 5] / 2, s[:, 4], s[:, 5]]
                z = xyah(b); kf = KF(z[0]); kx = [kf.x.copy()]
                for i in range(1, len(b)):
                    kf.step(z[i]); kx.append(kf.x.copy())
                kx = np.array(kx); n = len(b)
                idx = np.arange(HIST, n - 1)
                fi = idx[:, None] + np.arange(1, G + 1)[None]
                rows['valid'].append(fi < n)
                rows['fut'].append(b[np.minimum(fi, n - 1)])
                rows['b0'].append(b[idx]); rows['b1'].append(b[idx - 1]); rows['b4'].append(b[idx - 4]); rows['kx'].append(kx[idx])
    return {k: np.concatenate(v) for k, v in rows.items()}


def iou(a, b):
    a1, a2 = a[..., :2] - a[..., 2:] / 2, a[..., :2] + a[..., 2:] / 2
    b1, b2 = b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2
    inter = np.prod(np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None), -1)
    return inter / (np.prod(a[..., 2:], -1) + np.prod(b[..., 2:], -1) - inter)


g = np.arange(1, G + 1)
C = lambda k: A_OU * np.exp(-k / TAU)
phi = {'cv': g.astype(float),
       'ou_doc': np.array([1 + C(np.arange(1, k)).sum() for k in g]),   # 기록한 식: 1 + Σ_{k=1}^{g-1} C(k)
       'ou_lag': np.array([C(np.arange(1, k + 1)).sum() for k in g])}   # 마지막 관측 속도 기준: Σ_{k=1}^{g} C(k)

vel = {'last': lambda d: d['b0'] - d['b1'], 'avg4': lambda d: (d['b0'] - d['b4']) / 4,
       'kf': lambda d: cxcywh(d['kx'][:, :4] + d['kx'][:, 4:]) - cxcywh(d['kx'][:, :4])}

tr, va = collect(TR), collect(VA)


def ls_phi(d, v):  # train에서 g별 최소제곱 Φ (중심 좌표만): 선형 앵커가 낼 수 있는 최선
    v = v[:, :2]; out = []
    for j in range(G):
        m = d['valid'][:, j]; dd = d['fut'][m, j, :2] - d['b0'][m, :2]
        out.append((dd * v[m]).sum() / (v[m] ** 2).sum())
    return np.array(out)


phi_ls = {k: ls_phi(tr, f(tr)) for k, f in vel.items()}

methods = {'정지 (Φ=0)': ('last', np.zeros(G)),
           '등속 last (Φ=g)': ('last', phi['cv']),
           'OU 기록식 last': ('last', phi['ou_doc']),
           'OU 시차보정 last': ('last', phi['ou_lag']),
           '최소제곱 Φ last': ('last', phi_ls['last']),
           '최소제곱 Φ avg4': ('avg4', phi_ls['avg4']),
           '최소제곱 Φ 칼만v': ('kf', phi_ls['kf'])}

res = {'n_val_windows': int(va['valid'][:, 0].sum()), 'n_train_windows': int(tr['valid'][:, 0].sum()),
       'phi': {k: v.tolist() for k, v in phi.items()}, 'phi_ls': {k: v.tolist() for k, v in phi_ls.items()}, 'methods': {}}


def score(pred):  # pred: (N,G,4)
    err = np.linalg.norm(pred[..., :2] - va['fut'][..., :2], axis=-1); io = iou(pred, va['fut'])
    m = va['valid']
    return [float(err[:, j][m[:, j]].mean()) for j in range(G)], [float(io[:, j][m[:, j]].mean()) for j in range(G)]


for name, (vk, ph) in methods.items():
    v = vel[vk](va)
    pred = np.repeat(va['b0'][:, None], G, 1).copy()
    pred[..., :2] += ph[None, :, None] * v[:, None, :2]            # 위치만 앵커로 이동, 크기는 마지막 관측 유지
    res['methods'][name] = dict(zip(['center_err_px', 'iou'], score(pred)))
# 실제 칼만 (ByteTrack): 상태 전체를 g번 등속 전파
kx = va['kx']; pred = np.stack([cxcywh(kx[:, :4] + j * kx[:, 4:]) for j in g], 1)
res['methods']['칼만 ByteTrack'] = dict(zip(['center_err_px', 'iou'], score(pred)))

json.dump(res, open(OUT + '.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
assert abs(phi['cv'][0] - 1) < 1e-12 and np.allclose(cxcywh(xyah(va['b0'][:5])), va['b0'][:5])
print('windows train/val', res['n_train_windows'], res['n_val_windows'])
for k in ['last', 'avg4', 'kf']:
    print('LS phi', k, np.round(phi_ls[k][[0, 3, 7, 11, 15]], 2))
print('ou_doc', np.round(phi['ou_doc'][[0, 3, 7, 11, 15]], 2), 'ou_lag', np.round(phi['ou_lag'][[0, 3, 7, 11, 15]], 2))
print(f"{'method':22s}" + ''.join(f'  g={x:<5d}' for x in [1, 4, 8, 12, 16]) + '   (center err px / IoU)')
for k, r in res['methods'].items():
    print(f'{k:22s}' + ''.join(f"  {r['center_err_px'][x-1]:5.1f}/{r['iou'][x-1]:.2f}" for x in [1, 4, 8, 12, 16]))
