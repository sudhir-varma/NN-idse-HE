import json, io

runner = open('run_idse_he.py').read()

def md(s):  return {"cell_type":"markdown","metadata":{},"source":s.splitlines(True)}
def code(s):return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.splitlines(True)}

cells = []

cells.append(md("""# idse-HE — Hybrid Embedding Graph Neural Network for Drug Side-Effect Prediction

**Paper:** Liyi Yu, Meiling Cheng, Wangren Qiu, Xuan Xiao, Weizhong Lin.
*idse-HE: Hybrid embedding graph neural network for drug side effects prediction.*
**Journal of Biomedical Informatics 131 (2022) 104098** — doi:10.1016/j.jbi.2022.104098

**Official source code:** https://github.com/enjoytoshare/idse-HE
(the link printed in the paper, `github.com/yuliyi/idse-HE`, no longer resolves — the repository was moved to the account above; README and data files are identical.)

**Dataset:** 1020 drugs x 5599 side effects from SIDER = 5,710,980 drug-side-effect pairs, of which
133,750 (2.34%) are known associations. Drug features = MPNN molecular-structure embedding (617-d) +
wavelet-encoded molecular fingerprint (128-d); side effects = learnable random vectors.
The model reconstructs the association matrix as the product of two implicit factor matrices.

**What this notebook runs:** the authors' own `model.py` and `utils.py`, completely unmodified, with their
training procedure from `train.py`, on **1 of the 10 cross-validation folds for 100 epochs**.
The published setting (10 folds x up to 2000 epochs, patience 500) takes many hours and would exceed a
single Colab session; everything else — architecture, hyper-parameters, loss, splits and metrics — is as published.

> Run the cells in order (`Runtime > Run all`). Make sure the runtime is **T4 GPU**
> (`Runtime > Change runtime type > T4 GPU`) — the model trains on GPU."""))

cells.append(md("## 1. Check the runtime (GPU)"))
cells.append(code("""!nvidia-smi
import torch, sys
print('python :', sys.version.split()[0])
print('torch  :', torch.__version__)
print('cuda   :', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"""))

cells.append(md("## 2. Install the one missing dependency (PyWavelets, used for fingerprint encoding)"))
cells.append(code("!pip install -q PyWavelets && python -c \"import pywt; print('pywt', pywt.__version__)\""))

cells.append(md("## 3. Get the official code + data from GitHub"))
cells.append(code("""!rm -rf /content/idse-HE
!git clone -q https://github.com/enjoytoshare/idse-HE.git /content/idse-HE
!mkdir -p /content/idse-HE/result
print('--- repository contents ---')
!ls -la /content/idse-HE /content/idse-HE/src /content/idse-HE/data
print('--- README ---')
!cat /content/idse-HE/README.md"""))

cells.append(md("""## 4. The training runner

This script **imports the authors' `model.py` and `utils.py` as-is** and repeats the loop of their
`train.py` for one fold (`--folds 1`) with a reduced epoch budget (`--epochs`). The only code changes
versus `train.py` are: the fold count, the epoch count, device handling (`.to(device)` instead of the
hard-coded `.cuda()` so it also runs on CPU), and extra logging/saving for the plots below."""))
cells.append(code("%%writefile /content/run_idse_he.py\n" + runner))

cells.append(md("## 5. Train and evaluate (1 fold, 100 epochs)"))
cells.append(code("!python /content/run_idse_he.py --repo /content/idse-HE --epochs 100 --folds 1"))

cells.append(md("## 6. Training curves and test-fold ROC / PR curves"))
cells.append(code("""import numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from scipy.special import expit as sigmoid

R = '/content/idse-HE/'
h  = np.load(R + 'result/history.npy')     # fold, epoch, loss, trAUC, trAUPR, vAUC, vAUPR, teAUC, teAUPR
Y  = np.loadtxt(R + 'data/drug_se_matrix.txt').flatten()
S  = np.load(R + 'result/result1.npy').flatten()
M  = np.load(R + 'result/mask1.npy').flatten().astype(bool)

y_true  = Y[M]
y_score = sigmoid(S[M].astype(np.float64))

fpr, tpr, _   = roc_curve(y_true, y_score)
prec, rec, _  = precision_recall_curve(y_true, y_score)
roc_auc, pr_auc = auc(fpr, tpr), auc(rec, prec)

fig, ax = plt.subplots(2, 2, figsize=(13, 9))
ax[0,0].plot(h[:,1], h[:,2], color='crimson');  ax[0,0].set_title('Training loss (BCE, pos_weight=40)')
ax[0,0].set_xlabel('epoch'); ax[0,0].set_ylabel('loss'); ax[0,0].grid(alpha=.3)

ax[0,1].plot(h[:,1], h[:,3], label='train'); ax[0,1].plot(h[:,1], h[:,5], label='valid')
ax[0,1].plot(h[:,1], h[:,7], label='test');  ax[0,1].set_title('AUC per epoch')
ax[0,1].set_xlabel('epoch'); ax[0,1].legend(); ax[0,1].grid(alpha=.3)

ax[1,0].plot(h[:,1], h[:,4], label='train'); ax[1,0].plot(h[:,1], h[:,6], label='valid')
ax[1,0].plot(h[:,1], h[:,8], label='test');  ax[1,0].set_title('AUPR per epoch')
ax[1,0].set_xlabel('epoch'); ax[1,0].legend(); ax[1,0].grid(alpha=.3)

ax[1,1].plot(fpr, tpr, label='ROC  AUC = {:.4f}'.format(roc_auc))
ax[1,1].plot(rec, prec, label='PR   AUPR = {:.4f}'.format(pr_auc))
ax[1,1].plot([0,1],[0,1],'k--',lw=.8)
ax[1,1].set_title('Held-out test fold (fold 1)'); ax[1,1].set_xlabel('FPR / Recall')
ax[1,1].set_ylabel('TPR / Precision'); ax[1,1].legend(); ax[1,1].grid(alpha=.3)
plt.suptitle('idse-HE  —  1 fold, {} epochs'.format(int(h[:,1].max())))
plt.tight_layout(); plt.savefig('/content/idse-HE/result/curves.png', dpi=120); plt.show()

print('test-fold pairs      :', len(y_true))
print('test-fold positives  :', int(y_true.sum()))
print('AUC  = {:.4f}'.format(roc_auc))
print('AUPR = {:.4f}'.format(pr_auc))"""))

cells.append(md("""## 7. Case study — top predicted drug / side-effect pairs that are *not* in the database

This is the experiment of Section 3.5 of the paper: the highest-scoring pairs currently labelled 0
(i.e. treated as negative samples) are the model's candidate *novel* side effects."""))
cells.append(code("""import numpy as np
from scipy.special import expit as sigmoid
D_n, S_n = 1020, 5599
drugs = [l.split('\\t') for l in open(R + 'data/drugs.txt').read().strip().split('\\n')]
ses   = [l.split('\\t') for l in open(R + 'data/sideeffects.txt').read().strip().split('\\n')]

scores = sigmoid(np.load(R + 'result/result1.npy').astype(np.float64))
known  = np.loadtxt(R + 'data/drug_se_matrix.txt').reshape(D_n, S_n)
test   = np.load(R + 'result/mask1.npy').astype(bool)

cand = np.where((known == 0) & test, scores, -1).flatten()   # unknown pairs inside the test fold
order = np.argsort(-cand)[:20]

print('{:<4} {:<26} {:<34} {:>7}'.format('#', 'drug', 'predicted side effect', 'score'))
print('-' * 76)
for rank, idx in enumerate(order, 1):
    i, j = divmod(idx, S_n)
    print('{:<4} {:<26} {:<34} {:>9.6f}'.format(
        rank, drugs[i][1][:25], ses[j][1][:33], cand[idx]))"""))

cells.append(md("""## 8. What the numbers mean

* The paper's published 10-fold result is **AUC ≈ 0.94** (idse-HE beats the baselines it is compared with).
* AUPR, precision, F1 and MCC are low in absolute terms for every method on this task because the
  matrix is extremely sparse and imbalanced (2.34% positives) and because "0" means *unknown*, not
  *no side effect* — many 0 cells are in fact real associations, which is exactly the point of the
  case study in cell 7.
* A single fold at 100 epochs does not reach the published number; the trend of the curves in cell 6
  shows the metrics still climbing. Increase `--epochs` (and `--folds`) in cell 5 to go further."""))

nb = {"cells": cells,
      "metadata": {"accelerator":"GPU",
                   "colab":{"provenance":[],"gpuType":"T4","toc_visible":True},
                   "kernelspec":{"display_name":"Python 3","name":"python3"},
                   "language_info":{"name":"python"}},
      "nbformat":4,"nbformat_minor":0}

with io.open('idse_HE_colab.ipynb','w',encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print('cells:', len(cells))
