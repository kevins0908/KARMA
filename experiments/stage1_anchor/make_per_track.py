"""공식 gt.txt -> DiffMOT 학습용 per-track 파일 (dancetrack_data_process.py 형식 + 프레임 끊김에서 _partNNN 분할).
사용: python make_per_track.py <gt_root/train> <out_dir> [제외할 문자열 ...]"""
import os, sys
import numpy as np

src, out, excl = sys.argv[1], sys.argv[2], sys.argv[3:]
W, H = 1280, 720   # SportsMOT seqinfo.ini: 전 시퀀스 1280x720
nseq = nfile = 0
for seq in sorted(os.listdir(src)):
    if any(e in seq for e in excl):
        continue
    gt = np.loadtxt(os.path.join(src, seq, 'gt', 'gt.txt'), delimiter=',')
    gt = gt[(gt[:, 6] != 0) & (gt[:, 7] == 1)]
    d = os.path.join(out, seq, 'img1'); os.makedirs(d, exist_ok=True); nseq += 1
    for tid in np.unique(gt[:, 1]):
        t = gt[gt[:, 1] == tid]; t = t[np.argsort(t[:, 0])]
        parts = np.split(t, np.where(np.diff(t[:, 0]) != 1)[0] + 1)
        for k, p in enumerate(parts, 1):
            name = f'{int(tid):06d}' + (f'_part{k:03d}' if len(parts) > 1 else '') + '.txt'
            with open(os.path.join(d, name), 'w', newline='\n') as f:
                for fid, _, x, y, w, h, _, _, vis in p[:, :9]:
                    f.write('0 {:d} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f}\n'.format(
                        int(fid), (x + w / 2) / W, (y + h / 2) / H, w / W, h / H, vis))
            nfile += 1
print('sequences', nseq, 'files', nfile)
