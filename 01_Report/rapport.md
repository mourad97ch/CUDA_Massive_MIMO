# GEI1084 — Mini-projet 2
## Accélération CUDA de la détection ZF basée sur NSE


Équipe : (Groupe_01)  ·  `MP2_TOKEN` : `MP2-EFD1F5FF`  ·  `SEED` : `98046872`

---

## Plan des étapes

| Étape | Contenu | État |
|---|---|---|
| 0 | Le problème et le modèle | décrit ci-dessous |
| 1 | Identité reproductible : jeton et graine | fait |
| 2 | Réalisation figée : canal, symboles, bruit | fait |
| 3 | Matrices de référence | fait |
| 4 | Fichiers d'échange avec CUDA | fait |
| 5 | Lot de canaux pour la V4 | fait (taille provisoire) |
| 6 | Résultats de référence du récepteur | fait |
| 7 | Vérification de la reproductibilité | fait |
| 8 et suivantes | V1, V2, V3, V4, validation système, analyses | à faire |

---

## Étape 0 — Le problème et le modèle

### Le signal reçu
Une station de base à `N_BS = 256` antennes reçoit en même temps les symboles de `K = 32` utilisateurs :

```text
y = H x + n
```

| Symbole | Dimension | Rôle |
|---|---|---|
| `H` | 256 × 32 | canal montant, réel dans ce projet |
| `x` | 32 × 1 | symboles transmis (4-QAM) |
| `n` | 256 × 1 | bruit |
| `y` | 256 × 1 | signal reçu aux antennes |

Le projet fixe un SNR de 15 dB, comme dans le MATLAB de l'enseignant.

### Le détecteur Zero-Forcing (ZF)
Pour retrouver `x`, on projette le signal reçu et on inverse la matrice de Gram :

```text
A = HᵀH                    (32 × 32)
x̂ = A⁻¹ Hᵀ y
```

En remplaçant `y`, on obtient `x̂ = x + A⁻¹ Hᵀ n` : même avec une inversion exacte, le bruit reste présent, donc
`x̂` est une **estimation** de `x`.

Inverser `A` est coûteux quand il faut traiter beaucoup d'estimations de canal. On l'approxime donc.

### L'approximation de Neumann d'ordre 2 (NSE2)
On sépare `A` en sa diagonale `D` et le reste `E` :

```text
A = D + E,        D = diag(diag(A)),        E = A − D
A = D (I + D⁻¹E)
A⁻¹ = (I + D⁻¹E)⁻¹ D⁻¹
```

Pour une matrice `X` assez petite, `(I + X)⁻¹ = I − X + X² − …`. Avec `X = D⁻¹E` et en gardant deux termes :

```text
A⁻¹₍₂₎ = D⁻¹ − D⁻¹ E D⁻¹
x̂_NSE2 = A⁻¹₍₂₎ Hᵀ y
```

Ce calcul se décompose en quatre matrices intermédiaires, qui serviront de référence aux versions CUDA :

| Matrice | Définition | Dimension |
|---|---|---|
| `D⁻¹` | inverse de la diagonale de `A` | 32 × 32 |
| `T1` | `D⁻¹ E` | 32 × 32 |
| `T2` | `T1 D⁻¹` | 32 × 32 |
| `A⁻¹₍₂₎` | `D⁻¹ − T2` | 32 × 32 |

### Partage des rôles : MATLAB et CUDA
Le GPU ne reçoit pas le signal reçu `Y` et ne supprime pas le bruit. Il reçoit seulement `H` et calcule la matrice
`A⁻¹₍₂₎`. MATLAB garde `Y` et calcule ensuite `X̂ = A⁻¹₍₂₎ Hᵀ Y`, puis le BER, l'EVM et la constellation.
Le bruit est inclus dans `Y` ; il n'intervient pas dans la construction de `A⁻¹₍₂₎`.

```mermaid
flowchart TD
    M["MATLAB : H, X, bruit, Y"] --> H["H.bin / H_lot.bin"]
    M --> R["NSE2 MATLAB : référence"]
    H --> G["CUDA : calcul NSE2"]
    G --> C["Comparaison des matrices"]
    R --> C
    G --> F["MATLAB : estimation de X"]
    M --> F
    F --> V["BER, EVM et constellation"]
```

### Pourquoi une validation est nécessaire
Comme `N_BS / K = 8`, la matrice `A` a en général une diagonale forte, ce qui favorise la série de Neumann. Cela
ne garantit pas que l'approximation soit bonne pour toutes les réalisations : elle doit être **comparée à une
référence**. C'est le rôle de MATLAB.

---

## Étape 1 — Identité reproductible

Le projet demande de dériver `MP2_TOKEN` et `SEED` des 8 chiffres du code permanent, sans jamais remettre celui-ci.
Les documents fournis ne donnent aucune formule. Nous reprenons celle du laboratoire 6, avec le préfixe `MP2` :

```text
empreinte = FNV-1a 32 bits des 8 chiffres
MP2_TOKEN = "MP2-" + empreinte en hexadécimal
SEED      = (empreinte XOR 0x6A09E667) AND 0x7FFFFFFF
```

| Valeur | Résultat |
|---|---|
| empreinte | `EFD1F5FF` |
| `MP2_TOKEN` | `MP2-EFD1F5FF` |
| `SEED` | `98046872` |

- Le jeton et la graine sont dans `05_Reproducibility/MP2_identity.txt`. Le code permanent n'est dans aucun fichier.
- `mp2_deriver_identite.m` recalcule ces valeurs à partir d'une variable d'environnement locale, pour vérification.
- **À confirmer avec le professeur** : cette règle n'est pas imposée par l'énoncé.
- Limite : il n'existe que 100 millions de codes à 8 chiffres ; le jeton ne cache donc pas le code de façon forte.
  Le dépôt doit rester privé.

---

## Étape 2 — Réalisation figée

`mp2_realisation.m` génère toutes les données à partir de la graine, dans cet ordre :

1. **Bits** : `3000 × 2 × 32 = 192 000` bits aléatoires.
2. **Symboles 4-QAM** : deux bits par symbole, 32 symboles par vecteur, 3 000 vecteurs.
   Correspondance : `0 → −1+1i`, `1 → −1−1i`, `2 → 1+1i`, `3 → 1−1i`.
3. **Canal** `H` : 256 × 32, tirage gaussien réel, **arrondi à la simple précision** pour qu'il soit exactement le
   même en MATLAB et en CUDA (qui travaille en `float`).
4. **Signal reçu** : `Y = H X + bruit`, avec un bruit gaussien complexe dont la variance est fixée par le SNR de
   15 dB (corrigé de `10·log10(2)` pour le nombre de bits par symbole), comme dans le script de l'enseignant.

Pour une même graine, ces données sont toujours les mêmes. Il serait invalide de comparer MATLAB et CUDA sur deux
réalisations tirées séparément.

**Différence avec le script de l'enseignant** : `qammod`, `awgn` et `qamdemod` (Communications Toolbox) sont
remplacées par un code court équivalent, car la boîte à outils n'est pas disponible sur notre poste. Le bruit n'est
donc pas identique à celui du script original. L'exécution du script original reste à faire (tâche INIT.1).

---

## Étape 3 — Matrices de référence

`mp2_matrices.m` calcule, en double précision, à partir de `H` : `A`, `D⁻¹`, `E`, `T1`, `T2` et `A⁻¹₍₂₎`
(formules de l'étape 0). Il calcule aussi le **rayon spectral** de `D⁻¹E` : la série de Neumann converge s'il est
inférieur à 1. `mp2_reference.m` s'arrête si ce n'est pas le cas.

Cette fonction est utilisée à chaque calcul de matrices (canal principal et canaux du lot), pour que la formule
n'existe qu'à un seul endroit.

---

## Étape 4 — Fichiers d'échange avec CUDA

`mp2_reference.m` écrit le dossier `03_Validation/MATLAB_Comparison/reference/` :

| Fichier | Contenu | Type |
|---|---|---|
| `H.bin` | canal 256 × 32 | `float` (entrée de CUDA) |
| `A_ref.bin`, `Dinv_ref.bin`, `T1_ref.bin`, `T2_ref.bin`, `Ainv2_ref.bin` | références 32 × 32 | `double` |

Règles du format :
- binaire brut, sans en-tête, petit-boutiste ;
- matrices écrites **ligne par ligne** (ordre du C) : MATLAB les range par colonnes, `mp2_ecrire.m` transpose donc
  avant d'écrire, ce qui évite une **transposition silencieuse** ;
- les entrées de CUDA sont en `float` ; les références restent en `double` pour mesurer l'erreur de CUDA.

Un binaire exact est préféré à un fichier texte : il n'y a ni arrondi à l'écriture ni conversion à la lecture.

---

## Étape 5 — Lot de canaux pour la V4

La V4 traite un lot de `B` canaux indépendants. `mp2_reference.m` génère :

| Fichier | Contenu |
|---|---|
| `H_lot.bin` | `B` canaux 256 × 32 (`float`) |
| `Ainv2_lot_ref.bin` | `B` matrices `A⁻¹₍₂₎` de 32 × 32 (`double`) |

Le canal `r` du lot est tiré avec la graine `SEED + r`, donc chaque canal est reproductible indépendamment des
autres. `B = 16` est une valeur **provisoire** : le responsable de la V4 doit choisir et justifier la taille du
lot.

---

## Étape 6 — Résultats de référence du récepteur

`mp2_metriques.m` décide chaque symbole par le signe de ses parties réelle et imaginaire, puis calcule le taux
d'erreur binaire (BER) et la grandeur d'erreur vectorielle (EVM, normalisée par la puissance moyenne des symboles
transmis).

Résultats obtenus avec `MP2-EFD1F5FF`, `SEED = 98046872`, `B = 16`, sur 192 000 bits :

| Détecteur | Erreurs de bits | BER | EVM efficace | EVM maximale |
|---|---|---|---|---|
| ZF exact | 0 | 0 | 4,82 % | 16,84 % |
| NSE d'ordre 2 | 0 | 0 | 19,10 % | 73,95 % |

Autres valeurs :

| Grandeur | Valeur |
|---|---|
| rayon spectral de `D⁻¹E` | 0,7145 (inférieur à 1 : la série converge) |
| conditionnement de `A` | 4,33 |
| erreur relative entre `A⁻¹₍₂₎` et l'inverse exacte | 19,65 % |

Définitions :

```text
BER     = bits incorrects / bits transmis
EVM_RMS = 100 · sqrt( Σ|x̂ − x|² / Σ|x|² )   (en %)
```

Un BER nul peut coexister avec un EVM non nul : un symbole légèrement déformé reste bien démodulé.

Interprétation provisoire : avec un SNR de 15 dB, les deux détecteurs ne font aucune erreur de bit sur cet essai.
L'approximation d'ordre 2 dégrade nettement l'EVM (environ quatre fois plus) : elle déforme la constellation sans
la faire franchir la frontière de décision. Les versions CUDA devront **reproduire le comportement NSE2**, pas
celui du ZF exact. Un seul tirage ne permet pas de conclure sur le BER en général.

---

## Étape 7 — Vérification de la reproductibilité

- Régénérer la référence depuis un dossier vide redonne les mêmes fichiers, **octet pour octet** (9 fichiers
  comparés lors des essais).
- `git status` doit donc n'afficher aucun fichier `.bin` modifié après un nouveau lancement.
- Le code permanent n'apparaît dans aucun fichier du dépôt.

---

## Ce qui reste à confirmer

| Point | Qui |
|---|---|
| règle de dérivation du jeton et de la graine | professeur |
| exécution du script MATLAB original (Communications Toolbox) et comparaison des dimensions, BER, EVM | équipe |
| taille `B` du lot V4 et justification | responsable V4 |
| tolérance de comparaison CUDA / MATLAB et sa justification | équipe |

## Provenance et assistance

- Le script `uplink_massive_MIMO_detection.m` est une ressource de l'enseignant. Les scripts MATLAB du dépôt en sont
  adaptés et ont été rédigés avec l'assistance de Claude (voir `docs/journal_assistance_IA.md`). Le contenu a été
  relu et lancé par l'équipe.
- La formule d'identité provient de `lab6_identity.h`, fichier fourni par l'enseignant pour le laboratoire 6.

## Étapes suivantes

Validation prévue : comparer les matrices CUDA aux fichiers `_ref` (erreur absolue maximale, erreur relative de
Frobenius, verdict PASS/FAIL ; seuil par défaut 10⁻⁵, **à justifier**). Pour la validation système, `X`, `Y` et le
bruit sont générés en mémoire par `mp2_reference.m` mais **non sauvegardés** : il faudra les conserver ou les
régénérer de façon identique avant de calculer `X̂`, le BER, l'EVM et la constellation.

1. Comparer les sorties CUDA à cette référence (V1).
2. V2 : exploiter la structure diagonale.
3. V3 : fusionner des noyaux.
4. V4 : traiter le lot avec 1, 2 et 4 flux.
5. Validation au niveau système, analyses d'ingénierie et conclusion.
