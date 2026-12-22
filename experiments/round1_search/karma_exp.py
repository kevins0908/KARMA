"""KARMA 발표용 실험 4개. 같은 데이터, 같은 epoch, 같은 채점으로 비교한다.
  diffmot : 원본 DiffMOT (다음 1프레임 예측을 이어 붙여 16프레임까지)
  ou      : ① KARMA   앵커 = 칼만 + OU
  cv      : ② OU 제거  앵커 = 칼만 + 등속
  none    : ③ 앵커 제거 마지막으로 본 위치에서 시작
사용법 (순서대로, 시험할 때는 끝에 --quick):
  python karma_exp.py check  --work 폴더 --out 결과폴더   기준 숫자와 같은지 점검
  python karma_exp.py search --work 폴더 --out 결과폴더   학습률·λ·α를 결과로 고르기
  python karma_exp.py final  --work 폴더 --out 결과폴더   고른 값으로 네 모델 본 학습
  python karma_exp.py score  --work 폴더 --out 결과폴더   val 채점
데이터 쓰임: train 40개 = 학습용 + 선택용(같은 경기는 한쪽에만), val 45개 = 마지막 채점에만 사용
우리가 쓴 코드: 이 파일, karma_model.py / 원본 코드: DiffMOT 폴더 (수정하지 않음)"""
import argparse, csv, json, os, sys, time
from types import SimpleNamespace
import numpy as np
import torch
from scipy.optimize import curve_fit

ap = argparse.ArgumentParser()
ap.add_argument('cmd', choices=['check', 'search', 'final', 'score'])
ap.add_argument('--work', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--quick', action='store_true', help='오류 확인용: 데이터 일부, 1~2 epoch')
ap.add_argument('--models', default='diffmot,ou,cv,none')
a = ap.parse_args()
sys.path[:0] = [os.path.join(a.work, 'DiffMOT'), os.path.dirname(os.path.abspath(__file__))]
from karma_model import KARMA
from models.autoencoder import D2MP                                  # DiffMOT 원본
from models.condition_embedding import History_motion_embedding      # DiffMOT 원본

assert torch.cuda.is_available(), 'GPU가 꺼져 있어요. Colab: 런타임 > 런타임 유형 변경 > T4 GPU'
G, HIST, BS, LR, SEED = 16, 5, 2048, 1e-4, 0          # BS, LR: 원본 DiffMOT 설정
SHORT = 1 if a.quick else 40                            # 탐색할 때 후보 하나의 epoch
LONG, EVERY, PATIENCE = (2, 1, 10) if a.quick else (1200, 10, 10)   # 본 학습 최대 epoch(원본 설정), 확인 간격, 기다리는 횟수
WH = np.array([1280., 720.]); WH4 = np.r_[WH, WH]
LABEL = {'diffmot': 'DiffMOT (원본)', 'ou': '① KARMA (칼만+OU)', 'cv': '② 칼만+등속', 'none': '③ 앵커 없음'}
os.makedirs(a.out, exist_ok=True)
CFG = os.path.join(a.out, 'cfg.json')
dev = 'cuda'
T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)


# ---------- 데이터: 1단계 노트북 4, 6번 셀과 같은 계산 ----------
class KF:
    """ByteTrack 칼만 (xyah, 등속), 노이즈 설정 원본 그대로."""
    sp, sv = 1 / 20, 1 / 160
    F = np.eye(8); F[:4, 4:] = np.eye(4); Hm = np.eye(4, 8)

    def __init__(self, z):
        h = z[3]; self.x = np.r_[z, np.zeros(4)]
        self.P = np.diag(np.square([2*self.sp*h, 2*self.sp*h, 1e-2, 2*self.sp*h, 10*self.sv*h, 10*self.sv*h, 1e-5, 10*self.sv*h]))

    def step(self, z):
        h = self.x[3]
        Q = np.diag(np.square([self.sp*h, self.sp*h, 1e-2, self.sp*h, self.sv*h, self.sv*h, 1e-5, self.sv*h]))
        self.x = self.F @ self.x; self.P = self.F @ self.P @ self.F.T + Q
        h = self.x[3]; R = np.diag(np.square([self.sp*h, self.sp*h, 1e-1, self.sp*h]))
        S = self.Hm @ self.P @ self.Hm.T + R; K = np.linalg.solve(S, self.Hm @ self.P).T
        self.x = self.x + K @ (z - self.Hm @ self.x); self.P = self.P - K @ S @ K.T


def prepare(split, exclude=()):
    """시점마다: lag(최근 6박스, lag[:,k]=k프레임 전), pos·vel(칼만 추정), fut(1~16프레임 뒤 정답), valid."""
    out = {k: [] for k in ['lag', 'pos', 'vel', 'fut', 'valid', 'vid']}
    root = os.path.join(a.work, 'karma_data', 'gt', split)
    for seq in sorted(os.listdir(root)):
        if any(e in seq for e in exclude): continue
        gt = np.loadtxt(os.path.join(root, seq, 'gt', 'gt.txt'), delimiter=',')
        for tid in np.unique(gt[:, 1]):
            t = gt[gt[:, 1] == tid]; t = t[np.argsort(t[:, 0])]
            box = np.c_[t[:, 2] + t[:, 4] / 2, t[:, 3] + t[:, 5] / 2, t[:, 4], t[:, 5]]
            for b in np.split(box, np.where(np.diff(t[:, 0]) != 1)[0] + 1):   # 끊긴 곳에서 나누기
                n = len(b)
                if n < HIST + 2: continue
                z = np.c_[b[:, :2], b[:, 2] / b[:, 3], b[:, 3]]
                kf = KF(z[0]); kx = [kf.x.copy()]
                for i in range(1, n): kf.step(z[i]); kx.append(kf.x.copy())
                kx = np.array(kx); idx = np.arange(HIST, n - 1); fi = idx[:, None] + np.arange(1, G + 1)[None]
                out['lag'].append(np.stack([b[idx - k] for k in range(HIST + 1)], 1))
                out['pos'].append(kx[idx, :2]); out['vel'].append(kx[idx, 4:6])
                out['fut'].append(b[np.minimum(fi, n - 1)]); out['valid'].append(fi < n)
                out['vid'].append(np.full(len(idx), seq.rsplit('_c', 1)[0]))   # 원본 경기 이름
    return {k: np.concatenate(v) for k, v in out.items()}


def load(split):
    f = os.path.join(a.work, f'cache2_{split}.npz')
    if not os.path.exists(f):
        print(f'{split} 데이터 준비 중 (처음 한 번만)...', flush=True)
        np.savez(f, **prepare(split, ['HdiyOtliFiw'] if split == 'train' else []))
    return dict(np.load(f))


def take(d, i): return {k: v[i] for k, v in d.items()}


def learn_hold():
    """train 40개를 학습용과 선택용으로 나눈다. 경기 5개 중 1개꼴로 선택용, 같은 경기는 한쪽에만."""
    d = load('train'); games = np.unique(d['vid']); h = np.isin(d['vid'], games[::5])
    print(f"경기 {len(games)}개 중 선택용 {len(games[::5])}개 | 시점: 학습용 {(~h).sum()}, 선택용 {h.sum()}", flush=True)
    learn, hold = take(d, ~h), take(d, h)
    if a.quick: learn = take(learn, slice(None, None, 10))
    return learn, take(hold, slice(None, None, 40 if a.quick else 4))    # 이웃 시점은 거의 같아서 띄엄띄엄 채점


# ---------- 앵커와 채점 ----------
def phi_ou(B, A, tau): return B + np.r_[0, np.cumsum(A * np.exp(-np.arange(1, G) / tau))]


def fit_ou(d):
    """train에서 g별 최소제곱 Φ를 구하고 OU 곡선(b, a, τ)을 맞춘다."""
    v, ls = d['vel'], []
    for j in range(G):
        m = d['valid'][:, j]; dd = d['fut'][m, j, :2] - d['pos'][m]
        ls.append((dd * v[m]).sum() / (v[m] ** 2).sum())
    p, _ = curve_fit(lambda x, B, A, tau: phi_ou(B, A, tau)[x.astype(int) - 1], np.arange(1, G + 1), ls,
                     p0=[1, .7, 20], bounds=([0, 0, .5], [2, 2, 1e4]))
    return [float(x) for x in p]


def anchors(d, kind, ou):
    """(N, 16, 4) px. 중심만 움직이고 너비·높이는 마지막으로 본 값."""
    p = np.repeat(d['lag'][:, :1], G, 1).copy()
    if kind != 'none':
        phi = phi_ou(*ou) if kind == 'ou' else np.arange(1, G + 1.)
        p[..., :2] = d['pos'][:, None] + phi[None, :, None] * d['vel'][:, None]
    return p


def score(pred, d):
    """g별 (중심 오차 px, IoU)."""
    t, m = d['fut'], d['valid']; wh = np.clip(pred[..., 2:], 1e-3, None)
    err = np.linalg.norm(pred[..., :2] - t[..., :2], axis=-1)
    lo = np.maximum(pred[..., :2] - wh / 2, t[..., :2] - t[..., 2:] / 2)
    hi = np.minimum(pred[..., :2] + wh / 2, t[..., :2] + t[..., 2:] / 2)
    inter = np.prod(np.clip(hi - lo, 0, None), -1)
    iou = inter / (np.prod(wh, -1) + np.prod(t[..., 2:], -1) - inter)
    return np.array([[x[:, j][m[:, j]].mean() for j in range(G)] for x in (err, iou)])


def conditions(d):
    """DiffMOT 원본과 같은 입력 (N, 5, 8): 최근 5박스와 그 변화량. 0~1 좌표."""
    b = d['lag'][:, ::-1] / WH4
    return np.concatenate([b[:, 1:], np.diff(b, axis=1)], 2)


# ---------- 모델 ----------
def build(kind, cfg, lam=1.0, alpha=1.0, seed=SEED):
    """lam: 점검 때 구한 기준 λ에 곱할 배수."""
    torch.manual_seed(seed)
    if kind == 'diffmot':     # 원본 sportsmot.yaml 설정
        c = SimpleNamespace(diffnet='HMINet', encoder_dim=256, tf_layer=3, eps=1e-3)
        return D2MP(c, encoder=History_motion_embedding()).to(dev)
    return KARMA(np.array(cfg['SIG']), lam=cfg['LAM'] * lam, alpha=alpha).to(dev)


@torch.no_grad()
def rollout(step, cond):
    """1프레임 예측을 16번 이어 붙이기. step: (B,5,8) → 다음 프레임까지의 변화량 (B,4)."""
    out = []
    for _ in range(G):
        delta = step(cond); box = cond[:, -1, :4] + delta
        cond = torch.cat([cond[:, 1:], torch.cat([box, delta], 1)[:, None]], 1); out.append(box)
    return torch.stack(out, 1)


@torch.no_grad()
def predict(model, kind, d, ou, bs=8192):
    model.eval(); cond = conditions(d); out = np.empty((len(cond), G, 4))
    anc = None if kind == 'diffmot' else anchors(d, kind, ou) / WH4
    for i in range(0, len(cond), bs):
        c = T(cond[i:i + bs])
        if kind == 'diffmot':
            p = rollout(lambda x: model.diffusion.sample(model.encoder(x), 1, False)[0], c)
        else:
            p = torch.stack([model.predict(c, torch.full((len(c),), j + 1., device=dev), T(anc[i:i + bs, j])) for j in range(G)], 1)
        out[i:i + bs] = p.cpu().numpy()
    return out * WH4


def train_tensors(d, kind, ou):
    """학습 데이터를 통째로 GPU에 올린다 (작아서 가능, DataLoader보다 빠름)."""
    x = {'cond': T(conditions(d)), 'fut': T(d['fut'] / WH4), 'last': T(d['lag'][:, 0] / WH4),
         'gmax': torch.as_tensor(d['valid'].sum(1), device=dev)}
    if kind != 'diffmot': x['anc'] = T(anchors(d, kind, ou) / WH4)
    return x


def loss_of(model, kind, x, i):
    if kind == 'diffmot':     # 원본 학습: 바로 다음 프레임까지의 변화량
        return {'loss': model({'condition': x['cond'][i], 'delta_bbox': x['fut'][i, 0] - x['last'][i]})}
    g = (torch.rand(len(i), device=dev) * x['gmax'][i]).long() + 1       # 1 ~ min(16, 남은 프레임)
    tgt, anc = x['fut'][i, g - 1], x['anc'][i, g - 1]
    return model({'condition': x['cond'][i], 'g': g.float(), 'anchor': anc, 'target': tgt, 'residual': tgt - anc})


# ---------- 명령 ----------
def check():
    tr, va = load('train'), load('val'); ok = []
    def near(name, got, want, tol):
        good = abs(got - want) <= tol; ok.append(good)
        print(f"  {'✔' if good else '✘'} {name}: {got:.3f} (기준 {want:.3f})")
    print('\n[1] 데이터와 앵커가 1단계 결과와 같은가')
    near('train 시점 수', len(tr['lag']), 254974, 0); near('val 시점 수', len(va['lag']), 289285, 0)
    ou = fit_ou(tr)
    for n, got, want, tol in zip(['b', 'a', 'τ'], ou, [0.900, 0.996, 18.61], [.002, .002, .05]): near('OU ' + n, got, want, tol)
    base = {k: score(anchors(va, k, ou), va) for k in ['none', 'cv', 'ou']}
    near('val 칼만+등속 평균 px', base['cv'][0].mean(), 30.24, .02)
    near('val 칼만+OU 평균 px', base['ou'][0].mean(), 28.80, .02)
    print(f"    참고: 마지막 위치 그대로 {base['none'][0].mean():.2f}px")

    d2 = ((tr['fut'][..., :2] - tr['lag'][:, :1, :2]) ** 2).sum(-1)      # σ(g): g프레임 동안 움직인 거리의 RMS
    sig = np.sqrt([d2[:, j][tr['valid'][:, j]].mean() for j in range(G)])
    cfg = {'OU': ou, 'SIG': (sig[:, None] / WH4[None]).tolist(), 'LAM': 0.0}

    print('\n[2] 학습 전 KARMA = 칼만+OU 앵커인가')
    m = build('ou', cfg)
    vs = take(va, slice(None, None, 10))
    near('val 10분의 1 평균 px', score(predict(m, 'ou', vs, ou), vs)[0].mean(), score(anchors(vs, 'ou', ou), vs)[0].mean(), .01)

    print('\n[3] 이어 붙이기 코드가 맞는가 (모델 대신 쉬운 규칙을 넣어 확인)')
    c = T(conditions(va))
    run = lambda f: score(np.concatenate([rollout(f, c[i:i + 65536]).cpu().numpy() for i in range(0, len(c), 65536)]) * WH4, va)[0]
    near('"움직이지 않음" 평균 px', run(lambda x: torch.zeros_like(x[:, -1, 4:])).mean(), base['none'][0].mean(), .01)
    near('"직전 속도 유지" g=16 px', run(lambda x: x[:, -1, 4:])[-1], 58.7, .06)

    print('\n[4] 기준 λ: 두 로스의 크기가 같아지는 값 (최종 값은 탐색에서 고름)')
    x = train_tensors(tr, 'ou', ou); torch.manual_seed(SEED); m.train(); s = np.zeros(2)
    with torch.no_grad():
        for _ in range(20):                                              # 배치 하나는 값이 흔들려서 20개 평균
            o = loss_of(m, 'ou', x, torch.randint(len(x['cond']), (BS,), device=dev)); s += [o['d2mp'].item(), o['giou'].item()]
    cfg['LAM'] = float(s[0] / s[1]); print(f'    λ = {cfg["LAM"]:.4f}')
    assert all(ok), '✘ 표시가 있어요. 학습하지 말고 이 화면을 보내 주세요.'
    if os.path.exists(CFG): print('    cfg.json이 이미 있어서 기존 값을 유지해요. λ =', json.load(open(CFG))['LAM'])
    else: json.dump(cfg, open(CFG, 'w'), indent=1)
    print('\n모두 통과 ✔ 다음 셀로 넘어가세요.')


def fit(kind, cfg, learn, hold, od, epochs, every, patience, lr=1.0, lam=1.0, alpha=1.0, seed=SEED):
    """학습하면서 every epoch마다 선택용 영상으로 채점. patience번 연속 나아지지 않으면 멈춘다.
    가장 좋았던 모델은 best.pt, 이어 하기용은 last.pt. 반환: 채점 기록 [epoch, 중심오차px, IoU]."""
    os.makedirs(od, exist_ok=True); ck = os.path.join(od, 'last.pt')
    model = build(kind, cfg, lam, alpha, seed); opt = torch.optim.Adam(model.parameters(), lr=LR * lr); hist, start = [], 1
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev); model.load_state_dict(s['model']); opt.load_state_dict(s['opt']); hist, start = s['hist'], s['epoch'] + 1
        print('이어서 학습: epoch', start, flush=True)
    stalled = lambda: len(hist) > 0 and len(hist) - 1 - int(np.argmin([h[1] for h in hist])) >= patience
    x = train_tensors(learn, kind, cfg['OU']); n = len(x['cond']) // BS
    for ep in range(start, epochs + 1):
        if stalled(): break
        torch.manual_seed(seed * 100000 + ep)                            # 끊겼다 이어 해도 같은 순서
        model.train(); t0 = time.time(); acc = torch.zeros((), device=dev); perm = torch.randperm(len(x['cond']), device=dev)
        for k in range(n):
            loss = loss_of(model, kind, x, perm[k * BS:(k + 1) * BS])['loss']
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); acc += loss.detach()
        avg, sec = acc.item() / n, time.time() - t0
        assert np.isfinite(avg), f'{kind} epoch {ep}: 로스가 숫자가 아니에요'
        msg = f'  epoch {ep:4d}/{epochs}  loss {avg:.4f}  {sec:.1f}초'
        if ep % every == 0 or ep == epochs:
            e, i = score(predict(model, kind, hold, cfg['OU']), hold); hist.append([ep, float(e.mean()), float(i.mean())])
            if hist[-1][1] <= min(h[1] for h in hist): torch.save({'model': model.state_dict(), 'epoch': ep}, os.path.join(od, 'best.pt'))
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'epoch': ep, 'hist': hist}, ck + '.tmp'); os.replace(ck + '.tmp', ck)
            with open(os.path.join(od, 'history.csv'), 'w', newline='') as f: csv.writer(f).writerows([['epoch', 'px', 'iou'], *hist])
            msg += f'  | 선택용 {e.mean():.2f}px, IoU {i.mean():.3f}'
        print(msg, flush=True)
    del x, model, opt; torch.cuda.empty_cache()
    return hist


def search():
    """한 번에 하나씩 바꿔 가며 비교. 시드만 바꾼 차이(우연)보다 크게 좋아질 때만 기본값에서 바꾼다."""
    cfg = json.load(open(CFG)); learn, hold = learn_hold(); rows = []; sd = os.path.join(a.out, 'search')
    def run(kind, **h):
        h = {'lr': 1.0, 'lam': 1.0, 'alpha': 1.0, 'seed': SEED, **h}
        name = '_'.join([kind] + [f'{k}{v:g}' for k, v in h.items()]); f = os.path.join(sd, name, 'done.json')
        if not os.path.exists(f):
            print(f'\n=== {name} ===', flush=True)
            res = fit(kind, cfg, learn, hold, os.path.join(sd, name), SHORT, SHORT, 10, **h)[-1]
            json.dump(res, open(f, 'w'))
            for p in ('last.pt', 'best.pt'): os.remove(os.path.join(sd, name, p))     # 탐색용 모델은 다시 안 씀
        res = json.load(open(f)); row = [LABEL[kind], h['lr'], h['lam'], h['alpha'], h['seed'], round(res[1], 3), round(res[2], 4)]
        if row not in rows: rows.append(row)
        return res[1]
    def choose(title, vals, default, noise, f):
        r = {v: f(v) for v in vals}; b = min(r, key=r.get); pick = b if r[default] - r[b] > noise else default
        note = '' if pick == b else f' (가장 낮은 값은 {b:g}배/값이지만 차이가 우연 크기 {noise:.2f}px 이내라 기본값 유지)'
        picks.append(f'{title}: ' + ', '.join(f'{v:g} → {p:.2f}px' for v, p in r.items()) + f'  ⇒ {pick:g} 선택{note}'); return pick
    picks = []
    nd = abs(run('diffmot') - run('diffmot', seed=1)); no = abs(run('ou') - run('ou', seed=1))
    best = {'lr_diffmot': choose('원본 DiffMOT 학습률 배수', [.5, 1., 2.], 1., nd, lambda v: run('diffmot', lr=v))}
    best['lr'] = choose('KARMA 학습률 배수', [.5, 1., 2.], 1., no, lambda v: run('ou', lr=v))
    best['lam'] = choose('λ 배수', [0., .5, 1., 2.], 1., no, lambda v: run('ou', lr=best['lr'], lam=v))
    best['alpha'] = choose('α', [0., 1., 2.], 1., no, lambda v: run('ou', lr=best['lr'], lam=best['lam'], alpha=v))
    json.dump(best, open(os.path.join(a.out, 'best.json'), 'w'), indent=1)
    with open(os.path.join(a.out, 'search.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerows([['모델', '학습률 배수', 'λ 배수', 'α', '시드', '선택용 중심오차px', '선택용 IoU'], *rows])
    print('\n모델 | 학습률배수 | λ배수 | α | 시드 | 오차px | IoU'); [print(' | '.join(map(str, r))) for r in rows]
    print(f'\n우연 크기(시드만 바꾼 차이): 원본 {nd:.2f}px, KARMA {no:.2f}px'); print('\n'.join(picks))
    print(f"최종 학습률 {LR * best['lr']:g} (원본 {LR * best['lr_diffmot']:g}), λ {cfg['LAM'] * best['lam']:.4f}, α {best['alpha']:g}\n탐색 끝 ✔", flush=True)


def final():
    cfg = json.load(open(CFG)); best = json.load(open(os.path.join(a.out, 'best.json'))); learn, hold = learn_hold()
    for kind in a.models.split(','):
        print(f'\n=== {LABEL[kind]} ===', flush=True)
        h = {'lr': best['lr_diffmot']} if kind == 'diffmot' else {k: best[k] for k in ('lr', 'lam', 'alpha')}
        hist = fit(kind, cfg, learn, hold, os.path.join(a.out, 'final', kind), LONG, EVERY, PATIENCE, **h)
        b = min(hist, key=lambda r: r[1]); print(f'{LABEL[kind]} 끝: epoch {hist[-1][0]}까지 학습, 가장 좋은 epoch {b[0]} ({b[1]:.2f}px)'
              + ('  ⚠ 최대 epoch까지 계속 좋아졌어요' if b[0] == LONG else ''), flush=True)
    print('\n본 학습 끝 ✔', flush=True)


def final_score():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.font_manager as fm
    for f in fm.findSystemFonts():
        if 'NanumGothic' in f: fm.fontManager.addfont(f)
    plt.rcParams['font.family'] = ['NanumGothic', 'DejaVu Sans']; plt.rcParams['axes.unicode_minus'] = False
    cfg = json.load(open(CFG)); va = load('val')
    if a.quick: va = take(va, slice(None, None, 20))
    R = {'마지막 위치 (학습 없음)': score(anchors(va, 'none', cfg['OU']), va), '칼만+등속 (학습 없음)': score(anchors(va, 'cv', cfg['OU']), va),
         '칼만+OU (학습 없음)': score(anchors(va, 'ou', cfg['OU']), va)}
    epochs, curves = {}, {}
    for kind in a.models.split(','):
        fd = os.path.join(a.out, 'final', kind); ck = os.path.join(fd, 'best.pt')
        if not os.path.exists(ck): print('아직 없음:', LABEL[kind]); continue
        s = torch.load(ck, map_location=dev); m = build(kind, cfg); m.load_state_dict(s['model']); epochs[kind] = s['epoch']
        R[LABEL[kind]] = score(predict(m, kind, va, cfg['OU']), va)
        curves[kind] = np.loadtxt(os.path.join(fd, 'history.csv'), delimiter=',', skiprows=1, ndmin=2); del m
        print('채점 끝:', LABEL[kind], flush=True)
    with open(os.path.join(a.out, 'results.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['방법', '지표', '평균'] + [f'g={j}' for j in range(1, G + 1)])
        for k, (e, i) in R.items(): w.writerow([k, '중심오차px', round(e.mean(), 3), *e.round(3)]); w.writerow([k, 'IoU', round(i.mean(), 4), *i.round(4)])
    print(f'\nval 45개 영상, 선택된 epoch {epochs}\n평균 px |  g=1  |  g=8  | g=16  | IoU   | 방법')
    for k, (e, i) in R.items(): print(f'{e.mean():7.2f} | {e[0]:5.2f} | {e[7]:5.2f} | {e[15]:5.2f} | {i.mean():.3f} | {k}')
    fig, ax = plt.subplots(1, 2, figsize=(14, 5)); gs = np.arange(1, G + 1)
    for k, r in R.items():
        st = dict(ls='--', alpha=.7) if '학습 없음' in k else dict(marker='o', ms=4, lw=3 if '①' in k else 1.8)
        for q in (0, 1): ax[q].plot(gs, r[q], label=k, **st)
    ax[0].set(title='중심 오차 (낮을수록 좋음)', xlabel='안 보인 프레임 수 g', ylabel='px'); ax[1].set(title='IoU (높을수록 좋음)', xlabel='안 보인 프레임 수 g')
    for q in ax: q.grid(alpha=.3); q.legend(fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(a.out, 'results.png'), dpi=180)
    fig, ax = plt.subplots(figsize=(9, 5))                               # epoch를 고른 근거
    for k, c in curves.items(): ax.plot(c[:, 0], c[:, 1], label=LABEL[k]); ax.plot(epochs[k], c[:, 1].min(), 'k*', ms=10)
    ax.set(title='선택용 영상의 중심 오차 (별: 고른 epoch)', xlabel='epoch', ylabel='px', yscale='log'); ax.grid(alpha=.3); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(a.out, 'curves.png'), dpi=180)


{'check': check, 'search': search, 'final': final, 'score': final_score}[a.cmd]()
