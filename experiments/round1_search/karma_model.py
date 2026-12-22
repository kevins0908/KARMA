"""KARMA 모델: DiffMOT 인코더 + D2MP 확산망(HMINet)을 그대로 쓰고, g 임베딩을 더해 잔차 r = GT - A(g)를 예측한다.
최종 예측 x̂(g) = A(g) + r_θ. 원본 DiffMOT 코드는 수정하지 않는다."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.condition_embedding import History_motion_embedding   # DiffMOT 원본
from models.diffusion import HMINet                               # DiffMOT 원본


class GEmbed(nn.Module):
    """g(1~16) → 사인 임베딩 → MLP → 256. 마지막 층을 0으로 시작해서 처음엔 원본 DiffMOT와 같은 context."""
    def __init__(self, d=256):
        super().__init__()
        self.d = d
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, g):
        half = self.d // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=g.device) / half)
        ang = g.float()[:, None] * freqs[None]
        return self.mlp(torch.cat([ang.sin(), ang.cos()], -1))


def giou_cxcywh(a, b, eps=1e-7):
    """박스 [cx, cy, w, h]의 GIoU. 크기가 음수로 예측돼도 터지지 않게 w, h를 아주 작은 양수로 자른다."""
    aw, ah = a[:, 2].clamp(min=1e-6), a[:, 3].clamp(min=1e-6)
    bw, bh = b[:, 2].clamp(min=1e-6), b[:, 3].clamp(min=1e-6)
    ax1, ay1, ax2, ay2 = a[:, 0] - aw / 2, a[:, 1] - ah / 2, a[:, 0] + aw / 2, a[:, 1] + ah / 2
    bx1, by1, bx2, by2 = b[:, 0] - bw / 2, b[:, 1] - bh / 2, b[:, 0] + bw / 2, b[:, 1] + bh / 2
    inter = (torch.min(ax2, bx2) - torch.max(ax1, bx1)).clamp(min=0) * (torch.min(ay2, by2) - torch.max(ay1, by1)).clamp(min=0)
    union = aw * ah + bw * bh - inter
    iou = inter / (union + eps)
    hull = (torch.max(ax2, bx2) - torch.min(ax1, bx1)) * (torch.max(ay2, by2) - torch.min(ay1, by1))
    return iou - (hull - union) / (hull + eps)


class KARMA(nn.Module):
    def __init__(self, sig_scale, lam=0.0, alpha=1.0, eps=1e-3, d=256):
        """sig_scale: (G, 4) 정규화 좌표에서 g프레임 이동 크기 σ(g). 잔차를 σ(g)로 나눠 크기 1 근처에서 학습
        (잔차는 0.01 수준이라 그대로 두면 확산 노이즈(크기 1)에 묻힘). g별로 공평하게 만드는 ÷σ(g)와 같은 역할.
        lam: GIoU 항 비중 λ, alpha: 긴 g 가중치 w(g) = 1 + α·(g-1)/15."""
        super().__init__()
        self.encoder = History_motion_embedding()                              # 원본과 같은 인코더
        self.gemb = GEmbed(d)                                                  # 새로 추가
        self.net = HMINet(point_dim=4, context_dim=d, tf_layer=3, residual=False)  # 원본 sportsmot.yaml 설정
        # 마지막 출력층을 0으로 시작 → 처음 예측 = 앵커 그대로 (무작위 초기값이면 정규화 좌표 ±1, 약 1,000px 벗어남)
        last = self.net.linear
        nn.init.zeros_(last._layer.weight); nn.init.zeros_(last._layer.bias); nn.init.zeros_(last._hyper_bias.weight)
        self.register_buffer('sig', torch.as_tensor(sig_scale, dtype=torch.float32))
        self.lam, self.alpha, self.eps = lam, alpha, eps

    def context(self, cond, g):
        return self.encoder(cond).view(cond.shape[0], -1) + self.gemb(g)

    def forward(self, batch):
        """원본 D2MP_OB.forward와 같은 확산 로스에서 정답만 r*/σ(g)로 바꾸고, GIoU를 더한다."""
        g = batch['g']; s = self.sig[g.long() - 1]
        x0 = batch['residual'] / s
        ctx = self.context(batch['condition'], g)
        t = torch.rand(x0.shape[0], device=x0.device) * (1. - self.eps) + self.eps
        noise = torch.randn_like(x0); C = -x0; tt = t[:, None]
        x_noisy = x0 + C * tt + tt.sqrt() * noise
        C_pred = self.net(x_noisy, beta=t.log() / 4, context=ctx)
        noise_pred = (x_noisy - (tt - 1) * C_pred) / tt.sqrt()
        w1, w2 = (tt ** 2 - tt + 1) / tt, (tt ** 2 - tt + 1) / (1 - tt + self.eps)   # 원본 가중치 그대로
        per = (w1 * F.smooth_l1_loss(C_pred, C, reduction='none') + w2 * F.smooth_l1_loss(noise_pred, noise, reduction='none')).mean(1)
        d2mp = per.mean()
        x_hat = batch['anchor'] - C_pred * s                   # x0 예측 = -C_pred → x̂ = A(g) + σ(g)·x0
        wg = 1 + self.alpha * (g - 1) / 15
        giou = (wg * (1 - giou_cxcywh(x_hat, batch['target']))).mean()
        return {'loss': d2mp + self.lam * giou, 'd2mp': d2mp.detach(), 'giou': giou.detach()}

    @torch.no_grad()
    def predict(self, cond, g, anchor):
        """원본 sample()의 1스텝, 시작점 0 (결정적): x0 = -C_pred. 원본은 [-1,1]로 자르지만 여기선 σ 단위라 ±5."""
        ctx = self.context(cond, g)
        zeros = torch.zeros_like(anchor)
        C_pred = self.net(zeros, beta=torch.zeros(anchor.shape[0], device=anchor.device), context=ctx)
        return anchor + (-C_pred).clamp(-5., 5.) * self.sig[g.long() - 1]
