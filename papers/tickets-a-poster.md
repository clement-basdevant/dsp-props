# Tickets à poster

Brouillons prêts, à poster depuis le compte GitHub du projet. Une fois posté, remplacer « à poster » par le lien.

| # | Où | Statut |
| --- | --- | --- |
| 0 | scipy/scipy : lfilter/sosfilt sur bloc vide | posté : [scipy#26406](https://github.com/scipy/scipy/issues/26406), corrigé par [scipy#26415](https://github.com/scipy/scipy/pull/26415) (fusionnée le 23/10/2026, SciPy 2.0.0) |
| 1 | pytorch/audio : deemphasis écrête à [-1, 1] | posté : [pytorch/audio#4238](https://github.com/pytorch/audio/issues/4238) |
| 2 | scipy/scipy : tf2sos supprime les retards purs | posté : [scipy#26417](https://github.com/scipy/scipy/issues/26417) |
| 3 | commentaire sur scipy#26406 : impact librosa | posté le 15/10/2026 sur [scipy#26406](https://github.com/scipy/scipy/issues/26406) |
| 4 | scipy/scipy : filtfilt(method="gust") et zéros en fin de `a` ou `b` | posté le 04/11/2026 : [scipy#26610](https://github.com/scipy/scipy/issues/26610), correctif proposé dans [scipy#26624](https://github.com/scipy/scipy/pull/26624) (ouverte le 05/11/2026, en attente de revue) |
| 5 | scipy/scipy : filtfilt(method="gust") imprécis avec des pôles proches de zéro | posté le 18/11/2026 : [scipy#26755](https://github.com/scipy/scipy/issues/26755) |
| 6 | scipy/scipy : decimate avec un filtre `dlti` IIR réel passe par `lfilter(b, a)` | posté le 25/11/2026 : [scipy#26832](https://github.com/scipy/scipy/issues/26832) |
| 7 | scipy/scipy : `upfirdn` (et `resample_poly`) tue l'interpréteur sur un signal d'un échantillon en mode `reflect` | posté le 03/12/2026 : [scipy#26968](https://github.com/scipy/scipy/issues/26968), corrigé par [scipy#26969](https://github.com/scipy/scipy/pull/26969) (fusionnée le 04/12/2026, SciPy 2.0.0) ; le cas de l'entrée vide reste ouvert (brouillon 9) |
| 8 | scipy/scipy : `decimate` avec un `dlti` strictement propre perd son retard (`zero_phase=False`) | posté : [scipy#26980](https://github.com/scipy/scipy/issues/26980) |
| 9 | scipy/scipy : `upfirdn` (et `resample_poly`) sur une entrée vide : plantage ou mémoire lue hors du tableau | à poster |

---

## 1. pytorch/audio

Lien : https://github.com/pytorch/audio/issues/new (modèle Bug report)

**Titre :** deemphasis silently clamps output to [-1, 1], so it is not the inverse of preemphasis

### 🐛 Describe the bug

`torchaudio.functional.deemphasis` is documented as the "Inverse of `preemphasis`", but it calls `lfilter` with the default `clamp=True`, so its output is silently clamped to [-1, 1]. As a result `deemphasis(preemphasis(x))` does not return `x` as soon as `|x| > 1`, and the clamping is not mentioned in the documentation.

```python
import torch
import torchaudio.functional as F

x = torch.tensor([1000.0, 500.0], dtype=torch.float64)
print(F.deemphasis(F.preemphasis(x, 0.0), 0.0))
# tensor([1., 1.], dtype=torch.float64)   expected: tensor([1000., 500.])

x = torch.tensor([0.9, 0.9, 0.9], dtype=torch.float64)
print(F.deemphasis(x, 0.97))
# tensor([0.9000, 1.0000, 1.0000]): values above 1 are clamped although the input is a valid waveform
```

Suggested fix: pass `clamp=False` to `lfilter` in `deemphasis` (or expose a `clamp` argument and document it).

### Versions

torchaudio 2.11.0, PyTorch 2.14.1, Python 3.13, Linux x86_64 (CPU).

Found with dsp-props (https://github.com/clement-basdevant/dsp-props), a property-based testing layer for DSP code, through the relation `deemphasis(preemphasis(x)) == x`.

Related: #3730 (same silent clamping in `transforms.Vol`) and #596 (which made `clamp` optional in `lfilter`, default kept to True).

AI disclosure: the reproducer above was found with dsp-props and the text of this report was drafted with an AI assistant (Claude); I ran the code and checked the outputs myself on the versions below.

---

## 2. scipy/scipy

**Le texte doit être écrit par toi** : la politique IA de SciPy (https://docs.scipy.org/doc/scipy/dev/conduct/ai_policy.html) interdit d'utiliser une IA « pour parler à ta place » dans une issue, sauf pour traduire ou corriger la langue. Tu peux l'écrire en français et me demander la traduction. Pas de déclaration IA exigée pour une issue.

Lien : https://github.com/scipy/scipy/issues/new/choose (Bug report)

Faits vérifiés le 15/10/2026 sur SciPy 1.18.1, NumPy 2.5.4, Python 3.13 :
- Pour un filtre avec plus de pôles que de zéros, par exemple le retard pur `y[n] = x[n-2]` (`b = [0, 0, 1]`, `a = [1, 0, 0]`), `tf2sos` renvoie la section identité `[[1, 0, 0, 1, 0, 0]]`.
- Résultat : `lfilter(b, a, np.arange(5.))` donne `[0, 0, 0, 1, 2]` et `sosfilt(tf2sos(b, a), np.arange(5.))` donne `[0, 1, 2, 3, 4]`. Le retard est perdu, le module de la réponse en fréquence est conservé.
- Même chose avec `b = [0, 1, 0.5]`, `a = [1, -0.5]` : `[0, 0, 1, 3, 5.5]` contre `[0, 1, 3, 5.5, 8.25]`.
- Pas d'erreur. Pour `b = [0, 0, 1]`, SciPy émet seulement un avertissement `BadCoefficients` (« Badly conditioned filter coefficients (numerator) »), qui ne parle pas du retard.
- La doc de `zpk2sos` dit qu'elle ajoute « poles or zeros to the origin as necessary to obtain the same number of poles and zeros ». N'ajouter que des zéros à l'origine multiplie H(z) par z^k.
- Le cas a déjà été signalé dans #13375 (`tf2sos([1], [1, 0])`) puis retiré par son auteur sans réponse des mainteneurs. Ce n'est pas un doublon ouvert, mais il faut le citer.
- Aucun autre ticket ou PR ouvert ne couvre ce cas (recherche du 15/10/2026).

Code pour te reproduire le problème (à lancer toi-même) :

```python
import numpy as np
import scipy.signal as ss

b, a = [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]   # y[n] = x[n-2]
print(ss.tf2sos(b, a))
x = np.arange(5.0)
print(ss.lfilter(b, a, x))
print(ss.sosfilt(ss.tf2sos(b, a), x))
```

---

## 3. Commentaire sur scipy#26406

Lien : https://github.com/scipy/scipy/issues/26406

Additional impact downstream: `librosa.effects.preemphasis` (librosa 1.0.0) uses `scipy.signal.lfilter` and inherits the FIR case, so streaming pre-emphasis fails on an empty block:

```python
import numpy as np, librosa
librosa.effects.preemphasis(np.array([]), coef=0.5, zi=np.zeros(1), return_zf=True)
# ValueError: v cannot be empty   (from scipy/signal/_signaltools.py, lfilter FIR path)
```

---

## 5. scipy/scipy : filtfilt(method="gust") et pôles proches de zéro

Posté le 18/11/2026 : https://github.com/scipy/scipy/issues/26755

**Le texte doit être écrit par toi** (politique IA de SciPy, comme pour la section 2). Ci-dessous,
les faits et le code ; à toi la rédaction.

Lien : https://github.com/scipy/scipy/issues/new/choose (Bug report). Un nouveau ticket plutôt
qu'un commentaire sur #26610 : la PR #26624 ferme #26610 en retirant les zéros exacts, et ce cas
n'est pas couvert par elle. Le citer comme lié.

Faits vérifiés le 18/11/2026 sur SciPy 1.18.1, NumPy 2.5.3, Python 3.13
(script complet : `benchmarks/gust_near_zero_poles.py`) :
- Filtre a = poly([0.5, p, p]) (un pôle à 0,5 et un pôle double en p), b = [1], N = 97.
  Quand p tend vers 0, la sortie exacte tend vers celle de a = [1, -0.5] (écart d'environ 3,6 p
  en relatif). Celle de SciPy s'en éloigne : 5,4e-3 en relatif pour p = 1e-7, contre 3,6e-7
  attendu.
- La propriété documentée y_fb == y_bf (et donc le renversement temporel) est cassée : écart
  2,6e-7 (p = 1e-6) et 6,5e-5 (p = 1e-7) en relatif.
- Le problème est bien conditionné (nombre de conditionnement d'environ 1 en x et 2 en `a`,
  mesuré en 80 chiffres). C'est l'algorithme qui perd les chiffres : erreur de 7,3e9 ε pour
  p = 1e-6 contre une référence en précision étendue de l'algorithme de SciPy lui-même.
- Cause : la matrice M du moindre carré de `_filtfilt_gust` devient quasi singulière
  (cond ≈ 5e12 pour p = 1e-6) ; les arrondis du second membre `y_bf - y_fb` sont amplifiés
  par 1/σ_min. Une troncature de la SVD (`cond=` de `lstsq`) ne corrige pas, elle dégrade.
- C'est la version continue de #26610 : p = 0 exactement donne des zéros en fin de `a`.
- Trouvé par la campagne dsp-props (relation : filtfilt gust commute avec le renversement
  temporel) sur un filtre d'ordre 6 à deux pôles à 0,001.
- Pas de correctif évident à proposer : le seuil « coefficient négligeable » n'a pas de valeur
  naturelle ; une formulation mieux conditionnée des états initiaux serait la vraie réparation.
  On peut le dire dans le ticket sans proposer de PR.

Code pour reproduire (sans dépendance autre que SciPy) :

```python
import numpy as np
from scipy.signal import filtfilt

x = np.random.default_rng(0).standard_normal(97)
y0 = filtfilt([1.0], [1.0, -0.5], x, method="gust")   # limit p -> 0
for p in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]:
    a = np.poly([0.5, p, p])
    y = filtfilt([1.0], a, x, method="gust")
    yr = filtfilt([1.0], a, x[::-1], method="gust")[::-1]
    print(f"p={p:.0e}  |y - y0|/|y0| = {np.linalg.norm(y - y0) / np.linalg.norm(y0):.1e}"
          f"   reversal gap = {np.linalg.norm(y - yr) / np.linalg.norm(y0):.1e}")
# |y - y0|/|y0| should be about 3.6 p; it is 7.0e-06 at p=1e-6 and 5.4e-03 at p=1e-7
```

Sortie obtenue :

```
p=1e-02  |y - y0|/|y0| = 3.7e-02   reversal gap = 6.7e-15
p=1e-03  |y - y0|/|y0| = 3.6e-03   reversal gap = 9.2e-13
p=1e-04  |y - y0|/|y0| = 3.6e-04   reversal gap = 1.4e-10
p=1e-05  |y - y0|/|y0| = 3.6e-05   reversal gap = 9.1e-09
p=1e-06  |y - y0|/|y0| = 7.0e-06   reversal gap = 2.6e-07
p=1e-07  |y - y0|/|y0| = 5.4e-03   reversal gap = 6.5e-05
```

## 6. scipy/scipy : decimate avec un filtre `dlti` IIR réel passe par `lfilter(b, a)`

**Pas posté.** Comme pour les sections 2 et 5, le texte est à écrire par toi (politique IA de
SciPy). Avant de poster : chercher un ticket existant (« decimate dlti iscomplex », « decimate
sosfilt dlti ») ; #17845 et la PR #17881 sont les plus proches.

Trouvé pendant la campagne de redécouverte (action 3.1, `benchmarks/rediscovery.py`) : le membre
`dlti-iir` de la famille `decimate` sortait de la tolérance du filtre déclaré sur les deux versions
(1.10.1 et 1.11.0), donc ce n'était pas le bug #17845 mais autre chose.

Faits vérifiés le 18/11/2026 sur SciPy 1.18.1, NumPy 2.5.3, Python 3.13 (script :
`benchmarks/decimate_dlti_route.py`, résultat `benchmarks/decimate_dlti_route.json`) :
- Dans `decimate` (`scipy/signal/_signaltools.py`, toujours présent sur `main` le 16/11/2026),
  un filtre `dlti` IIR passe par `lfilter(b, a)` au lieu de `sosfilt` si
  `any(np.iscomplex(system.poles)) or any(np.iscomplex(system.poles)) or np.iscomplex(system.gain)`.
  Le commentaire dit « sosfilt & sosfiltfilt don't handle complex coeffs » : le test voulu porte
  sur des *coefficients* complexes, mais il teste les *pôles*. Les pôles d'un filtre réel vont par
  paires conjuguées : tout passe-bas IIR réel d'ordre ≥ 2 prend la forme (b, a).
- La forme (b, a) est justement celle que scipy#16096 (SciPy 1.10) a remplacée par des sections
  du second ordre pour le filtre par défaut, parce qu'elle perd en précision quand q grandit.
- La ligne vérifie deux fois les pôles et jamais les zéros (c'est le bug « complex zeros » du
  corpus, corrigé sur `main`). Il reste le choix du test lui-même.
- Mesure, filtre par défaut documenté (Chebyshev I d'ordre 8, 0,05 dB, coupure 0,8/q), N = 1024,
  erreur relative contre les mêmes sections du second ordre appliquées en `long double` :

  | q | `ftype=dlti(z, p, k)` | filtre par défaut (`sosfilt`) |
  |---|---|---|
  | 2 | 2,0e-14 | 2,7e-16 |
  | 4 | 5,1e-13 | 3,9e-16 |
  | 8 | 4,6e-11 | 6,3e-16 |
  | 12 | 2,0e-9 | 7,9e-16 |
  | 16 | 2,4e-8 | 7,9e-16 |
  | 20 | 1,6e-7 | 9,1e-16 |

  Même filtre, même signal : passer le filtre par défaut sous forme `dlti` coûte jusqu'à 8 ordres
  de grandeur de précision.
- Correctif possible : tester les coefficients plutôt que les racines, c'est-à-dire passer par
  `zpk2sos` dès que `np.poly(zeros)`, `np.poly(poles)` et `gain` sont réels (à tolérance près),
  et garder `lfilter` seulement pour des coefficients vraiment complexes. À discuter dans le
  ticket plutôt qu'à imposer.

Code pour reproduire :

```python
import numpy as np
import scipy.signal as ss

x = np.random.default_rng(0).standard_normal(1024)
for q in [2, 8, 20]:
    z, p, k = ss.cheby1(8, 0.05, 0.8 / q, output="zpk")
    y_dlti = ss.decimate(x, q, ftype=ss.dlti(z, p, k), zero_phase=False)
    y_sos = ss.sosfilt(ss.zpk2sos(z, p, k), x)[::q]     # what decimate does for its own filter
    print(q, np.linalg.norm(y_dlti - y_sos) / np.linalg.norm(x))
# grows from about 1e-14 (q=2) to about 2e-7 (q=20)
```

## 7. scipy/scipy : `upfirdn` tue l'interpréteur sur un signal d'un échantillon en mode `reflect`

**Pas posté.** Texte à écrire par toi (politique IA de SciPy). Recherche faite le 03/12/2026 :
aucun ticket ouvert ou fermé sur `upfirdn` et `reflect`, ni sur « Floating point exception » dans
`signal`.

Trouvé par les déclarations qui tirent les options (idée 1.3,
`benchmarks/automutation/dsp_tests_options/`), sur la version publiée : la famille
`resample_poly_linear` tire `padtype="reflect"` et un signal d'un échantillon, et pytest meurt
(« Fatal Python error: Floating-point exception »).

Faits vérifiés le 03/12/2026 sur SciPy 1.18.1, NumPy 2.5.3, Python 3.13, Linux x86-64 :
- `scipy.signal.upfirdn(h, x, mode="reflect")` avec `len(x) == 1` et `len(h) >= 2` tue le
  processus par SIGFPE (code de sortie 136), sans exception Python. Pareil avec
  `mode="antireflect"`. Les autres modes passent (`line` donne NaN, voir plus bas).
- Cause probable : `scipy/signal/_upfirdn_apply.pyx`, toujours sur `main` le 03/12/2026, calcule
  l'indice réfléchi par `idx % (2 * (len_x - 1))` (lignes 133, 160, 195, 223 de `main`) : modulo
  par zéro quand `len_x == 1`, en C (`cdivision`). `numpy.pad(x, 3, mode="reflect")` renvoie
  `x` répété pour un seul échantillon.
- `resample_poly(x, up, down, padtype="reflect")` passe par `upfirdn` : même plantage pour un
  signal d'un échantillon, avec tout rapport.
- À côté, moins grave : `padtype="line"` sur un seul échantillon donne NaN (pente 0/0), là où
  une constante serait le prolongement naturel. À mentionner ou non.

Code pour reproduire (dans un sous-processus, puisqu'il tue l'interpréteur) :

```python
import numpy as np
import scipy.signal as ss

ss.upfirdn([1.0, 1.0], [1.0], mode="reflect")              # Floating point exception (core dumped)
# ss.resample_poly(np.ones(1), 1, 2, padtype="reflect")    # same
```

Correctif possible : traiter `len_x == 1` à part (l'échantillon répété, comme `numpy.pad`), ou
refuser l'entrée par une `ValueError` avant d'entrer dans le code Cython.

## 8. scipy/scipy : `decimate` avec un `dlti` strictement propre perd son retard (`zero_phase=False`)

**Pas posté.** Texte à écrire par toi. Nouveau ticket plutôt qu'un commentaire sur #26832 : le
défaut ne dépend pas du chemin (`lfilter` ou `sosfilt`) que #26832 discute. Recherche faite le
03/12/2026 (« decimate dlti », « decimate dlti delay ») : rien d'autre que #26832, #7345 et
#17845 (fermé, FIR en 1.10), qui ne couvrent pas ce cas. Au plus, une ligne sur #26832 pour que la
PR de yash-8923 garde le degré relatif.

**Diagnostic corrigé le 03/12/2026** (la première version de ce brouillon disait que seul le chemin
`zpk2sos` des pôles réels perdait le retard : c'était faux, les pôles complexes le perdent aussi).

Trouvé par la famille `decimate_dlti` (idée 1.3), sur la version publiée.

Faits vérifiés sur SciPy 1.18.1 (code identique sur `main`) :
- Un `dlti` donne `num` et `den` en puissances décroissantes de z. `dlti([0, 1], [1, 0.5])` est
  H(z) = 1/(z + 0.5) = z⁻¹/(1 + 0.5 z⁻¹) : un échantillon de retard. `dlti` lui-même le sait :
  `dimpulse` donne `[0, 1, -0.5, ...]` et `dlsim` sort la réponse retardée. Retirer les zéros de tête
  du numérateur (normalisation, avertissement `BadCoefficients`) ne change pas H(z) ; ce n'est pas
  la cause.
- `decimate` passe ensuite ces coefficients, de longueurs différentes, à des fonctions qui les lisent
  en puissances de z⁻¹ : `lfilter(system.num, system.den)` (pôles complexes) ou
  `zpk2sos(zeros, poles, gain)` puis `sosfilt` (pôles réels, voir #26417 : `zpk2sos` complète par des
  zéros à l'origine). Dans les deux cas, le retard de deg(den) − deg(num) échantillons disparaît.
- Donc tout `dlti` strictement propre (plus de pôles que de zéros) sort avancé de ce nombre
  d'échantillons, pôles réels ou complexes, zéros de tête écrits ou non : `dlti([1], [1, -0.9, 0.5])`
  perd 2 échantillons.
- Avec `zero_phase=True` (défaut), le retard s'annule dans l'aller-retour de `filtfilt` : pas
  d'effet visible. Seul `zero_phase=False` est touché.
- Un `dlti` propre (deg num = deg den) passe bien. Le chemin FIR (`dlti(b, [1])`, sans pôle) n'est
  pas concerné de la même façon : en puissances de z, `b` y est un filtre non causal que `decimate`
  applique comme un FIR causal ; c'est un choix d'interprétation, à mentionner au plus.

Référence naturelle pour le ticket : `dlsim`, la simulation du même objet par SciPy.

```python
import numpy as np
import scipy.signal as ss

x = np.arange(1.0, 9.0)
for b, a in [([0, 1], [1, 0.5]),          # pôle réel
             ([0, 0, 1], [1, 0, 0.5]),    # pôles complexes
             ([1], [1, -0.9, 0.5])]:      # aucun zéro écrit, pôles complexes
    sys = ss.dlti(b, a)
    print(ss.decimate(x, 2, ftype=sys, zero_phase=False),   # [1. 2.25 ...], [1. 2.5 ...], [1. 5.11 ...]
          ss.dlsim(sys, x)[1].ravel()[::2])                 # [0. 1.5 ...],  [0. 1. ...],  [0. 1. ...]
```

Correctif possible : avant `lfilter` ou `zpk2sos`, compléter `num` par des zéros de tête jusqu'à la
longueur de `den` (ou, en zpk, ajouter deg(den) − deg(num) zéros à l'infini, c'est-à-dire un retard),
pour lire le même H(z) en puissances de z⁻¹.

Remarque, plus mineure, notée dans les déclarations : `decimate` convertit un signal float16 en
float64 pour le filtrage, mais avec `zero_phase=True` (IIR), `sosfiltfilt` prolonge le signal en
float16 avant : la sortie diffère d'environ 5e-5 (relatif) de celle des mêmes valeurs en float64.

## 9. scipy/scipy : `upfirdn` sur une entrée vide : plantage ou lecture hors du tableau

**Pas posté.** Texte à écrire par toi (politique IA de SciPy). Suite de #26968 : nickodell (membre)
y a signalé le cas `len(x) == 0` avec `mode="symmetric"` ; tu as confirmé sous Windows et demandé
une `ValueError`, sans réponse. #26969 ne traite que `len(x) == 1`. Recherche faite le 06/12/2026
(« upfirdn empty », « upfirdn symmetric », « upfirdn crash », « resample_poly empty », PR
« upfirdn ») : rien d'autre que #26968/#26969 ; seule PR ouverte sur ce code, #26272 (`restrict`),
sans rapport.

Faits vérifiés le 06/12/2026 sur la nightly SciPy 2.0.0.dev0+git20261201.9542bb9 (NumPy 2.5.5,
Python 3.13, Linux x86-64). Cette nightly précède #26969, mais `main` (9707c90, 06/12) n'a toujours
aucune garde pour `len_x == 0` : `_single_sample_mode` ne teste que `len_x == 1`, et
`_upfirdn.py` est identique à la nightly.

Entrée `x = np.array([])`, `upfirdn(h, x, mode=...)` (up = down = 1) :

| `len(h)` | `symmetric`, `wrap`, `antisymmetric` | `reflect`, `edge`, `smooth`, `antireflect`, `line` | `constant` |
| --- | --- | --- | --- |
| 1 | `[]` | `[]` | `[]` |
| ≥ 2 | SIGFPE (code 136), pas d'exception | `len(h) - 1` valeurs **non initialisées**, différentes à chaque exécution (1e+161, 6.9e-310…) | `len(h) - 1` zéros |

- Le plus grave n'est pas le plantage signalé par nickodell mais le second groupe : pas d'erreur,
  des valeurs lues hors du tableau vide (`x[0]`, `x[len_x - 1]`), donc une lecture mémoire hors
  limites (`boundscheck(False)`). Même chose en n-D : `upfirdn([1., 1.], np.zeros((3, 0)),
  mode="edge")` renvoie un tableau (3, 1) de valeurs arbitraires.
- Cause : `idx % len_x` (`wrap`) et `idx % (2 * len_x)` (`symmetric`, `antisymmetric`) font un
  modulo par zéro ; les autres modes calculent avec `len_x - 1 = -1` et lisent hors du tableau.
- `resample_poly(x, 2, 1, padtype=...)` sur `x` vide : SIGFPE pour `symmetric`, `wrap`,
  `antisymmetric` ; `[]` pour les autres ; `minimum`/`maximum` lèvent déjà une `ValueError` de
  NumPy (réduction vide).
- Précédent naturel pour la `ValueError` : `np.pad(np.array([]), 2, mode="symmetric")` lève
  « can't extend empty axis 0 using modes other than 'constant' or 'empty' », et
  `np.convolve([], [1, 1])` lève « a cannot be empty ».
- Mineur, à mentionner au plus : avec `up=2` et `len(h) == 1`, l'entrée vide donne
  « ValueError: negative dimensions are not allowed » (`_output_len` vaut -1), un message peu clair.

Notes pour le ticket (en anglais, à réécrire avec tes mots) :

- Title idea: `BUG: signal.upfirdn: empty input crashes or returns uninitialized values with
  non-constant modes`
- Follow-up to #26968 (fixed by #26969 for one-sample input); empty input was pointed out there by
  @nickodell (credit him), not covered by the fix.
- Observed (len(h) >= 2): `symmetric`, `wrap`, `antisymmetric` kill the process (SIGFPE on Linux,
  0xC0000094 on Windows); `reflect`, `edge`, `smooth`, `antireflect`, `line` return `len(h) - 1`
  arbitrary values that change between runs (out-of-bounds read). Same through
  `resample_poly(..., padtype=...)` for the crashing modes.
- Expected: `ValueError` for an empty signal axis with any mode other than `constant`, as
  `np.pad` does.
- Repro (run in a subprocess):

```python
import numpy as np
from scipy.signal import upfirdn

print(upfirdn([1., 1., 1.], np.array([]), mode="edge"))  # 2 arbitrary values, differ between runs
upfirdn([1., 1., 1.], np.array([]), mode="symmetric")     # Floating point exception (core dumped)
```

- Versions: nightly 2.0.0.dev0+git20261201.9542bb9 on Linux; main 9707c90 has no guard for
  `len_x == 0`. Ajoute ta config Windows si tu la vérifies.
- Correctif possible : dans `upfirdn` (Python), lever `ValueError` si `x.shape[axis] == 0` et
  `mode != "constant"` ; ou une garde `len_x == 0` dans `_extend_left`/`_extend_right`.

