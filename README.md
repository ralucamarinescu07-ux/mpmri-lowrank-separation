# mpMRI low-rank separation

Implementare de cercetare a modelului matematic din documentul *„Separarea matematică a proceselor inflamatorii și a leziunilor prostatice suspecte în imagistica RMN multiparametrică”*:

```
X = L + S + E
```

- `X` – tensorul mpMRI observat `I1 × I2 × I3 × I4` (3 dimensiuni spațiale + canale T2W / ADC / DCE)
- `L` – componenta coerentă, de rang redus (fundal + BPH/Ca)
- `S` – componenta rară / localizată (inflamație)
- `E` – zgomot

> ⚠️ **Cod de cercetare. Nu este dispozitiv medical și nu a fost validat clinic.** Demo-ul folosește exclusiv date sintetice. Nu încărcați date de pacienți (DICOM/NIfTI) în repository.

## Conținut

| Modul | Metodă | Secțiunea din document |
|---|---|---|
| `svd.py` | SVD trunchiat, erori Eckart–Young–Mirsky, alegerea rangului | 3 |
| `rpca.py` | RPCA / Principal Component Pursuit (Inexact ALM) | 4 |
| `tensor.py` | matricizare, produs de mod n, **CP-ALS**, **Tucker/HOSVD**, separare tensorială L+S | 5 |
| `synthetic.py` | fantomă mpMRI sintetică cu focare „inflamatorii” și nodul BPH/Ca | – |
| `metrics.py` | eroare relativă, Dice | – |

## Instalare

```bash
git clone <url-repo>
cd mpmri-lowrank-separation
pip install -r requirements.txt
pip install -e .
```

## Rulare

```bash
python examples/demo.py   # compară SVD / RPCA / Tucker+S, salvează examples/demo_output.png
pytest                    # teste
```

## Exemplu de utilizare

```python
import numpy as np
from mpmri_separation import rpca_pcp, unfold, tensor_lowrank_sparse, hosvd, cp_als

# X: tensor (I1, I2, I3, I4) încărcat de dumneavoastră (ex. cu nibabel), normalizat per canal
X_mat = unfold(X, 3).T                 # (voxeli x parametri)
res = rpca_pcp(X_mat)                  # res.L, res.S
sep = tensor_lowrank_sparse(X, ranks=(8, 8, 4, 2), lam=0.1)   # păstrează structura 3D
cp = cp_als(sep.L, rank=2)             # semnături tisulare pe modul parametric: cp.factors[3]
```

## Note de modelare

- RPCA pe matricea `m × p` cu `p = 4` canale are puțină redundanță pe axa parametrică. Pe fantoma sintetică din `demo.py`, RPCA matriceal cu `lam` implicit detectează slab focarele (Dice ≈ 0.15; ≈ 0.6 cu `lam = 0.05` și prag 0.5), în timp ce varianta tensorială (`tensor_lowrank_sparse`, Dice ≈ 1.0) folosește corelația spațială 3D și este mult mai robustă. Rezultatele depind de fantomă și de parametri; nu sunt o dovadă de performanță clinică.
- Garanțiile teoretice ale PCP cer condiția de incoerență (Propoziția 4.1). Pe date reale ea nu este garantată.
- Pragul `lam` și rangurile multilineare trebuie calibrate pe date; canalele trebuie normalizate/înregistrate (registration) înainte.
- Identificabilitatea CP (criteriul Kruskal) este o proprietate a tensorului ideal; semnăturile estimate nu sunt automat „semnături histopatologice”.

## Licență

MIT
