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
| 8 | V1 : version générique sur GPU | fait (voir plus bas) |
| 9 | V2 : exploiter la diagonale | fait |
| 10 | V3 : fusion de noyaux | fait |
| 11 | V4 : lot de canaux et flux CUDA | fait |
| 12 | Validation au niveau système (V1 à V3) | fait |
| 13 | Comparaison consolidée V1 à V4 (§9) | fait |
| 14 | Décision d'architecture (§10) | fait |
| 15 | Limites et améliorations (§11) | fait |
| 16 et suivantes | Contributions, responsabilité, impacts, éthique, économie, apprentissage (§12 à §18) | à faire |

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

## Étape 8 — V1 : version générique sur GPU

V1 calcule `A⁻¹₍₂₎` sur le GPU avec des noyaux génériques, un par étape, sans exploiter la structure diagonale ni
fusionner de noyaux. Elle sert de point de départ à V2, V3 et V4. Environnement : CUDA 11.2, MSVC 19.29 (VS 2019),
RTX 2080 Ti (capacité 7.5, 68 multiprocesseurs).

### 8.1 Dimensions

| Matrice | Dimension | Octets (`float`) |
|---|---|---|
| `H` | 256 × 32 | 32 768 |
| `Hᵀ` | 32 × 256 | 32 768 |
| `A`, `D⁻¹`, `E`, `T1`, `T2`, `A⁻¹₍₂₎` | 32 × 32 | 4 096 chacune |

Toutes les matrices sont en `float`, rangées ligne par ligne.

### 8.2 Flot de données

```text
CPU : H (256x32) --H2D (une fois)--> GPU

GPU : H --transposée--> Hᵀ
      Hᵀ, H --produit générique--> A = Hᵀ·H
      A --décomposition--> D⁻¹, E
      D⁻¹, E --produit générique--> T1 = D⁻¹·E
      T1, D⁻¹ --produit générique--> T2 = T1·D⁻¹
      D⁻¹, T2 --soustraction--> A⁻¹₍₂₎ = D⁻¹ − T2

GPU --D2H (validation)--> CPU : D⁻¹, T1, T2, A⁻¹₍₂₎
```

`H` est transférée une seule fois. `Hᵀ`, `A`, `D⁻¹`, `E`, `T1` et `T2` restent sur le GPU entre les noyaux. Seules
les quatre matrices à valider reviennent au CPU.

| Noyau | Sortie | Fils utiles | Travail par fil | Grille (blocs 8 × 8) |
|---|---|---|---|---|
| transposée | `Hᵀ` 32 × 256 | 8 192 | 1 copie | 32 × 4 |
| produit (`A`) | 32 × 32 | 1 024 | 256 multiplications-additions | 4 × 4 |
| décomposition | `D⁻¹`, `E` | 1 024 | 2 écritures | 4 × 4 |
| produit (`T1`) | 32 × 32 | 1 024 | 32 multiplications-additions | 4 × 4 |
| produit (`T2`) | 32 × 32 | 1 024 | 32 multiplications-additions | 4 × 4 |
| soustraction | `A⁻¹₍₂₎` | 1 024 | 1 soustraction | 4 × 4 |

Le même noyau `produit` sert trois fois ; un fil calcule un élément de la matrice de sortie.

### 8.3 Validation contre MATLAB

`mp2_comparer('v1', ...)` compare les sorties du GPU (`float`) aux références MATLAB (`double`), avec un seuil de
10⁻⁵ sur l'erreur relative de Frobenius (valeur par défaut du script, **à justifier**).

| Matrice | Erreur absolue max | Erreur relative (Frobenius) | Verdict |
|---|---|---|---|
| `D⁻¹` | 1,98·10⁻⁹ | 2,21·10⁻⁷ | PASS |
| `T1` | 1,99·10⁻⁷ | 3,78·10⁻⁷ | PASS |
| `T2` | 9,03·10⁻¹⁰ | 4,47·10⁻⁷ | PASS |
| `A⁻¹₍₂₎` | 1,98·10⁻⁹ | 2,58·10⁻⁷ | PASS |

Les erreurs sont de l'ordre de 10⁻⁷, la précision de la simple précision, soit environ 40 fois sous le seuil. Fichier :
`03_Validation/MATLAB_Comparison/v1_validation.csv`. En détection, la matrice du GPU donne le même résultat que celle de
MATLAB : 0 erreur de bits et un EVM efficace de 19,0968 % dans les deux cas (`mp2_graphiques`).

### 8.4 Vérification mémoire (compute-sanitizer)

`compute-sanitizer --tool memcheck` (version 2020.3.1), avec les données de référence et une répétition, a indiqué
`ERROR SUMMARY: 0 errors` (`03_Validation/Sanitizer/v1_memcheck.txt`).

Ce résultat établit qu'**aucun accès mémoire illégal** (hors limites, mal aligné) n'a eu lieu pendant cette
exécution avec ce canal `H`. Il n'établit pas :
- que le code soit correct pour d'autres tailles ou d'autres données ;
- l'absence de fuites mémoire (non testée avec `--leak-check full`) ;
- l'absence de conditions de concurrence (outil `racecheck` non utilisé) ;
- que les résultats numériques soient justes (c'est le rôle de la validation de la section 8.3).

Les temps relevés sous memcheck (1,67 ms pour la chaîne) ne sont pas représentatifs et sont rangés à part.

### 8.5 Temps (événements CUDA)

Moyenne sur 100 répétitions, après une chaîne d'échauffement (`04_Performance/CUDA_Events/v1_timing.csv` : fichier
actuellement dans `02_CUDA/V1/out/v1_timing.csv`).

| Étape | Temps moyen (ms) |
|---|---|
| transfert de `H` (H2D) | 0,0194 |
| transposée | 0,0090 |
| produit `A` (`gram_A`) | 0,0107 |
| décomposition | 0,0092 |
| produit `T1` | 0,0091 |
| produit `T2` | 0,0091 |
| soustraction | 0,0082 |
| **chaîne des 6 noyaux** | **0,0522** |
| **bout en bout (H2D, noyaux, D2H)** | **0,0837** |

Une seule série de mesures a été faite ; le protocole (échauffement, nombre de répétitions) reste à confirmer avant de
citer ces valeurs comme définitives. La somme des six étapes mesurées séparément (0,0554 ms) dépasse la chaîne
(0,0522 ms) car, en chaîne, les latences de lancement se recouvrent en partie.

### 8.6 Profil Nsight Compute

Noyau profilé : `produit` pour `A = Hᵀ·H`, le plus lourd (256 multiplications-additions par fil). Fichiers :
`04_Performance/Nsight_Compute/v1_gram.ncu-rep`, `v1_gram_raw.csv`, `v1_ncu_summary.csv`.

| Mesure | Valeur |
|---|---|
| grille / bloc | 4 × 4 = 16 blocs / 8 × 8 = 64 fils |
| durée | 9,66 µs |
| registres par fil | 49 |
| occupation théorique / atteinte | 100 % / 6,17 % |
| débit de calcul (SM) | 3,82 % |
| débit DRAM | 1,26 % (8,01 Go/s) |
| coalescence des lectures globales | 9,6 octets utilisés sur 32 par secteur |
| vagues par multiprocesseur | 0,01 |

Nsight signale lui-même une grille trop petite : 16 blocs pour 68 multiprocesseurs.

### 8.7 Diagnostic : coût dominant et faiblesse structurelle

**Aucun noyau ne domine.** Les six étapes coûtent entre 8 et 11 µs. `gram_A` fait huit fois plus de calcul par fil que
`T1` et `T2` (256 contre 32 multiplications-additions) mais ne dure que 18 % de plus : le temps n'est pas proportionnel
au travail. Les transferts pèsent aussi : le bout en bout dépasse la chaîne de 0,031 ms, soit environ 38 % de son
temps.

**Le GPU est sous-utilisé.** D'après Nsight, le noyau n'occupe que 6 % des warps, 3,8 % du calcul et 1,3 % de la
mémoire. Cela suggère que les 10 µs relèvent surtout de la latence et du lancement, pas du calcul (interprétation à
confirmer, par exemple en mesurant un noyau vide).

**Trois faiblesses structurelles, une par version suivante :**
1. **Produits denses par une matrice diagonale.** `T1 = D⁻¹E` et `T2 = T1·D⁻¹` effectuent 32 multiplications par
   élément alors que `D⁻¹` n'a qu'un terme non nul par ligne : 31 sur 32 sont inutiles. → **V2** exploite la diagonale.
2. **Six lancements de noyaux**, chacun avec un coût fixe de l'ordre de 9 µs, et des matrices intermédiaires écrites
   puis relues en mémoire globale. → **V3** fusionne des étapes.
3. **Un seul canal à la fois** : 1 024 fils ne remplissent pas 68 multiprocesseurs. → **V4** traite un lot de canaux
   en parallèle, avec 1, 2 et 4 flux.

**Limites.** Un seul canal `H`, une seule machine, une seule série de mesures ; le profil porte sur un seul noyau.

## Étape 9 — V2 : exploiter la structure diagonale

*Compilée, validée et mesurée sur la RTX 2080 Ti (CUDA 11.2, MSVC 19.29).*

### 9.1 Dérivation

`D⁻¹` est diagonale : `D⁻¹ = diag(d)` avec `d_i = 1 / A_ii`. Pour une matrice `M`, `(D⁻¹M)_ij = d_i M_ij` (chaque ligne
est multipliée par `d_i`) et `(M D⁻¹)_ij = M_ij d_j` (chaque colonne par `d_j`). Comme `E = A − D` n'a que des zéros sur
sa diagonale et vaut `A_ij` ailleurs :

```text
T1_ij = d_i A_ij       (i ≠ j),   T1_ii = 0
T2_ij = T1_ij d_j = d_i A_ij d_j
A⁻¹₍₂₎_ij = −d_i A_ij d_j   (i ≠ j),   A⁻¹₍₂₎_ii = d_i
```

### 9.2 Travail : produits denses contre mises à l'échelle

| Étape | V1 (produit dense 32 × 32 × 32) | V2 (mise à l'échelle) |
|---|---|---|
| `T1` | 32 768 multiplications-additions | 1 024 multiplications |
| `T2` | 32 768 multiplications-additions | 1 024 multiplications |
| total | 65 536 | 2 048 (+ 32 divisions pour `d`) |

Réduction théorique d'un facteur 32 sur ces deux étapes. Le produit `A = HᵀH` (256 multiplications-additions par
élément, 262 144 au total) reste dense et domine donc le calcul restant : le gain global sera bien inférieur à 32.
De plus, `E` n'est plus stockée, et `D⁻¹` passe de 1 024 valeurs à 32.

### 9.3 Deux organisations CUDA envisagées

| | Organisation A | Organisation B |
|---|---|---|
| Principe | un fil par élément de la sortie, blocs de 8 × 8 ; un noyau par étape (`T1`, `T2`, soustraction) | un bloc de 32 fils par ligne `i` ; `d` en mémoire partagée, un fil par colonne `j` |
| Parallélisme | 1 024 fils par noyau | 32 blocs de 32 fils |
| Mémoire | lecture de `d` en mémoire globale (32 valeurs, en cache) | `d` chargé une fois par bloc en mémoire partagée |
| Matrices intermédiaires | `T1` et `T2` gardées, donc validables séparément | pourraient rester en registres, mais alors non validables |
| Comparaison avec V1 | même grille que V1 : la seule différence est la suppression du produit dense | change la grille et l'accès mémoire en même temps |

### 9.4 Choix : organisation A

On retient A : elle isole l'effet de la structure diagonale (même grille, même nombre de lancements que V1), conserve
`T1` et `T2` pour la validation étape par étape, et reste simple. Fusionner les trois étapes (ce que permettrait B)
est précisément l'objet de V3. Code : `02_CUDA/V2/src/`.

### 9.5 Validation

| Contrôle | Résultat |
|---|---|
| `A⁻¹₍₂₎` contre MATLAB (`mp2_comparer('v2', ...)`) | erreur absolue max 1,98·10⁻⁹, erreur relative de Frobenius 2,58·10⁻⁷ : **PASS** (seuil 10⁻⁵) |
| V2 contre V1 | `Ainv2.bin`, `T1.bin` et `T2.bin` sont **identiques octet pour octet** |
| memcheck (`compute-sanitizer`) | `ERROR SUMMARY: 0 errors` (`03_Validation/Sanitizer/v2_memcheck.txt`) |

Fichier : `03_Validation/MATLAB_Comparison/v2_validation.csv`. V2 ne produit pas `Dinv.bin` (la diagonale est un vecteur) :
seule `A⁻¹₍₂₎` est comparée à MATLAB, `T1` et `T2` l'étant à travers V1. L'identité avec V1 est attendue : les produits
denses de V1 par une matrice diagonale n'ajoutent que des zéros exacts, donc les valeurs ne changent pas. Les limites du
memcheck sont celles de la section 8.4.

### 9.6 Temps et profil

Moyenne sur 100 répétitions, même protocole que V1 (`04_Performance/CUDA_Events/v2_timing.csv`).

| Étape | V1 (ms) | V2 (ms) |
|---|---|---|
| transfert de `H` | 0,0194 | 0,0222 |
| transposée | 0,0090 | 0,0090 |
| produit `A` (`gram_A`) | 0,0107 | 0,0111 |
| décomposition (V1) / inverse de la diagonale (V2) | 0,0092 | 0,0078 |
| `T1` (produit dense / mise à l'échelle) | 0,0091 | 0,0082 |
| `T2` (produit dense / mise à l'échelle) | 0,0091 | 0,0077 |
| soustraction | 0,0082 | 0,0084 |
| **chaîne des 6 noyaux** | **0,0522** | **0,0503** |
| **bout en bout** | **0,0837** | **0,0892** |

Les trois étapes remplacées passent de 0,0274 à 0,0236 ms (−14 %) ; la chaîne gagne 3,8 % (facteur 1,04). Le bout en
bout est 6,5 % plus lent, à cause d'un transfert de `H` plus long, sans rapport avec le code des noyaux. L'écart de la
chaîne (0,002 ms) est du même ordre que les variations du transfert (0,003 ms) : avec une seule série de mesures, on
ne peut pas affirmer un gain réel sur la chaîne.

Profil Nsight Compute de l'étape `T1`, noyau V1 (`produit`, `K = 32`) contre noyau V2 (`echelleT1`) :

| Mesure | V1 `produit` | V2 `echelleT1` |
|---|---|---|
| durée du noyau | 3,01 µs | 2,21 µs |
| instructions exécutées | 5 824 | 872 |
| registres par fil | 49 | 16 |
| débit de calcul (SM) | 1,57 % | 0,16 % |
| débit DRAM | 0,90 % | 0,57 % |
| occupation atteinte | 6,10 % | 6,25 % |
| coalescence (octets utilisés par secteur) | 9,6 sur 32 | 28 sur 32 |
| grille | 4 × 4 = 16 blocs | 4 × 4 = 16 blocs |

Fichiers : `04_Performance/Nsight_Compute/v1_produitT1*`, `v2_echelleT1*` et `v2_ncu_summary.csv`.

### 9.7 Travail théorique contre gain mesuré

| Niveau | Réduction |
|---|---|
| multiplications de `T1` et `T2` (théorie) | 65 536 → 2 048 : facteur 32 |
| chaîne complète, en multiplications (théorie) | 327 680 → 264 192 : facteur 1,24 au plus, car `A = HᵀH` (262 144) reste dense |
| instructions exécutées par le noyau `T1` | 5 824 → 872 : facteur 6,7 |
| durée du noyau `T1` sur le GPU (Nsight) | 3,01 → 2,21 µs : facteur 1,36 |
| temps de l'étape `T1` (événements CUDA) | 9,08 → 8,15 µs : facteur 1,11 |
| chaîne des 6 noyaux (événements CUDA) | 52,2 → 50,3 µs : facteur 1,04 |

Le facteur 32 se dilue à chaque niveau :
- les instructions ne baissent que d'un facteur 6,7, car le calcul des indices et les tests de bornes restent ;
- sur le GPU, le noyau dure 2,2 µs, mais l'étape en coûte 8,15 mesurée par événements : environ les trois quarts de l'étape
  sont un coût de lancement, que la diagonale ne change pas ;
- à l'échelle de la chaîne, `A = HᵀH` et le coût de lancement des six noyaux dominent.

Le noyau ne sature rien : occupation 6 %, calcul 0,2 %, DRAM 0,6 %, avec 16 blocs pour 68 multiprocesseurs.
Réserve : Nsight verrouille les fréquences et vide les caches pendant le profilage, donc ses durées (µs) ne se
comparent qu'en tendance aux temps par événements. L'idée que le coût de lancement domine reste une interprétation, qu'un
noyau vide mesuré dans les mêmes conditions permettrait de confirmer.

### 9.8 Ce qui reste et motive V3

1. **Six lancements de noyaux** subsistent, chacun avec un coût fixe d'environ 8 µs.
2. **Matrices intermédiaires en mémoire globale.** `T1` et `T2` (4 096 octets chacune) sont écrites puis relues, alors
   que chaque élément de `A⁻¹₍₂₎` ne dépend que de `A_ij`, `d_i` et `d_j` : `A⁻¹₍₂₎_ij = d_i` si `i = j`,
   `−d_i A_ij d_j` sinon.
3. **Frontière CPU/GPU.** Les transferts `H2D` et `D2H` représentent 0,039 ms sur 0,089 ms de bout en bout (environ
   44 %) : V3 ne les réduit pas ; seul le traitement d'un lot de canaux (V4) peut les amortir.

→ **V3** fusionnera l'inverse de la diagonale, `T1`, `T2` et la soustraction en un seul noyau, ce qui supprime des
lancements et le trafic des matrices intermédiaires. Contrepartie à anticiper : `T1` et `T2` ne seront plus
disponibles pour la validation étape par étape, et seule `A⁻¹₍₂₎` pourra être comparée à MATLAB.

**Limites.** Un seul canal `H`, une seule machine, une seule série de mesures ; le profil porte sur un seul noyau par
version.

## Étape 10 — V3 : fusion de noyaux

*Compilée, validée, mesurée et profilée sur la RTX 2080 Ti.*

### 10.1 Intermédiaires de V2, trafic en mémoire globale et frontières de noyaux

V2 enchaîne six noyaux ; les cinq frontières entre eux passent par la mémoire globale. Octets lus et écrits par
noyau (quantités logiques, avant tout effet de cache) :

| Noyau V2 | Lit | Écrit |
|---|---|---|
| transposée | `H` : 32 768 | `Hᵀ` : 32 768 |
| `gram_A` | `Hᵀ` et `H` : 65 536 | `A` : 4 096 |
| inverse de la diagonale | diagonale de `A` : 128 utiles | `d` : 128 |
| `T1` | `A` : 4 096, `d` : 128 | `T1` : 4 096 |
| `T2` | `T1` : 4 096, `d` : 128 | `T2` : 4 096 |
| soustraction | `d` : 128, `T2` : 4 096 | `A⁻¹₍₂₎` : 4 096 |

Les intermédiaires `d`, `T1` et `T2` (8 320 octets) sont écrits puis relus, alors que chaque élément de `A⁻¹₍₂₎` ne
dépend que de `A_ii`, `A_jj` et `A_ij`. Les quatre derniers noyaux ne manipulent que des matrices 32 × 32 : leur
travail est minuscule devant leur coût de lancement (section 9.7).

### 10.2 Candidats de fusion et compromis

| | F1 : fusionner inverse, `T1`, `T2`, soustraction | F2 : tout fusionner, transposée et `A` compris | F3 : fusionner `T1`, `T2`, soustraction seulement |
|---|---|---|---|
| Noyaux | 6 → 3 | 6 → 1 | 6 → 4 |
| Parallélisme | 1 024 fils (comme V2) | 1 seul bloc de 1 024 fils : 1 multiprocesseur utilisé sur 68 | 1 024 fils |
| Intermédiaires supprimés | `d`, `T1`, `T2` | `d`, `T1`, `T2`, `Hᵀ`, `A` | `T1`, `T2` |
| Avantage | supprime 3 lancements sans changer la parallélisation | supprime le plus de lancements ; `A` reste en mémoire partagée | simple |
| Risque | chaque fil recalcule `d_i` et `d_j` (2 divisions, 2 lectures de plus) | calcul de `A` (256 itérations par fil) concentré sur **un seul multiprocesseur**, au lieu de 16 ; synchronisation `__syncthreads` | `d` reste un noyau à part ; gain plus faible |
| Validation | `T1` et `T2` perdus | `T1`, `T2` et `A` perdus | `T1` et `T2` perdus |

### 10.3 Choix : F1

On retient F1 : elle supprime la majeure partie du coût de lancement (3 noyaux en moins) sans toucher au produit `A`,
qui garde ses 16 blocs répartis sur plusieurs multiprocesseurs. Les opérations et leur ordre sont ceux de V2
(`T1 = d_i A_ij`, `T2 = T1 d_j`, `0 − T2`) : le résultat doit être identique à celui de V2, ce qui rend la validation
simple. F2 n'a pas été retenue : le calcul de `A` sur un seul multiprocesseur risque d'être plus lent que la somme des
lancements économisés (hypothèse non testée). F3 supprime moins de lancements. Code : `02_CUDA/V3/src/`.

**Hypothèse à tester.** Si chaque noyau coûte environ 8 µs de lancement (section 9.7), supprimer trois noyaux devrait
ramener la chaîne de 50 à environ 25 µs. Un gain nettement plus faible, ou nul, serait un résultat négatif à
expliquer (section 10.8).

### 10.4 Comparaison V2 / V3 (noyaux et stockage)

| | V2 | V3 |
|---|---|---|
| nombre de lancements de noyaux | 6 | 3 |
| matrices intermédiaires en mémoire globale | `Hᵀ` (32 768 o), `A` (4 096), `d` (128), `T1` (4 096), `T2` (4 096) | `Hᵀ` (32 768), `A` (4 096) |
| octets d'intermédiaires | 45 184 | 36 864 |
| résultat | `A⁻¹₍₂₎` (4 096 o) | `A⁻¹₍₂₎` (4 096 o) |

### 10.5 Validation

| Contrôle | Résultat |
|---|---|
| `A⁻¹₍₂₎` contre MATLAB (`mp2_comparer('v3', ...)`) | erreur absolue max 1,98·10⁻⁹, erreur relative de Frobenius 2,58·10⁻⁷ : **PASS** (seuil 10⁻⁵) |
| V3 contre V2 | `Ainv2.bin` **identique octet pour octet** |
| memcheck (`compute-sanitizer`) | `ERROR SUMMARY: 0 errors` (`03_Validation/Sanitizer/v3_memcheck.txt`) |

Fichier : `03_Validation/MATLAB_Comparison/v3_validation.csv`. Les limites du memcheck sont celles de la section 8.4. L'identité avec V2 était attendue, puisque les opérations
et leur ordre sont les mêmes (`T1 = d_i A_ij`, `T2 = T1 d_j`, `0 − T2`). Seule `A⁻¹₍₂₎` est comparée : `T1` et `T2` n'existent
plus en mémoire.

### 10.6 Comparaison des temps V1 / V2 / V3

Moyenne sur 100 répétitions, même protocole pour les trois versions (`mp2_comparaison_versions.m`, figure
`figures/08_comparaison_versions.png`).

| | V1 | V2 | V3 |
|---|---|---|---|
| lancements de noyaux | 6 | 6 | 3 |
| chaîne de noyaux (µs) | 52,2 | 50,3 | 24,0 |
| bout en bout (µs) | 83,7 | 89,2 | 68,8 |
| chaîne : gain contre V2 | | | × 2,09 |
| bout en bout : gain contre V2 | | | × 1,30 |

Le gain sur la chaîne confirme l'hypothèse de la section 10.3 : environ 25 µs attendus, 24 µs mesurés. Le noyau fusionné
(8,0 µs) coûte autant qu'un seul des petits noyaux de V2 (7,8 à 8,4 µs), ce qui est cohérent avec un temps dominé par le
coût de lancement.

La part « transferts » (bout en bout moins chaîne) vaut 31 µs en V1, 39 en V2 et 45 en V3. Elle devrait être identique ;
elle varie donc d'une exécution à l'autre, et la comparaison du bout en bout est moins fiable que celle de la chaîne.
Avec une seule série de mesures, seul l'ordre de grandeur du gain de V3 (environ un facteur 2 sur les noyaux) est
établi.

### 10.7 Profil Nsight Compute

Noyau fusionné `ainv2Fusionne` contre le noyau V2 `echelleT1` (le seul des quatre noyaux de V2 profilé) :

| Mesure | V2 `echelleT1` | V3 `ainv2Fusionne` |
|---|---|---|
| durée du noyau | 2,21 µs | 2,88 µs |
| instructions exécutées | 872 | 1 952 |
| registres par fil | 16 | 17 |
| débit de calcul (SM) | 0,16 % | 0,20 % |
| débit DRAM | 0,57 % | 0,57 % |
| occupation atteinte | 6,25 % | 6,23 % |
| coalescence des lectures | 28 sur 32 | 10,75 sur 32 |
| grille | 4 × 4 = 16 blocs | 4 × 4 = 16 blocs |

Fichiers : `04_Performance/Nsight_Compute/v3_ainv2Fusionne*` et `v3_ncu_summary.csv`. Nsight signale des accès globaux non
coalescés : la lecture de `A(j,j)` (ligne 48 de `v3_kernels.cu`) concentre 84 % des secteurs en excès, car les fils
d'un même groupe lisent la diagonale avec un pas de 33 éléments.

### 10.8 Interprétation

**La fusion marche, mais par le nombre de lancements, pas par le trafic mémoire.**
- La chaîne passe de 50,3 à 24,0 µs : trois lancements supprimés, soit environ 8 µs chacun.
- Le noyau fusionné est un peu plus lourd qu'un seul petit noyau de V2 (2,88 contre 2,21 µs sur le GPU ; 1 952 contre
  872 instructions, car chaque fil recalcule `d_i` et `d_j`), mais il en remplace quatre. Côté événements CUDA, il coûte
  7,99 µs, comme un seul des petits noyaux de V2 (7,8 à 8,4 µs) : un noyau de 2 à 3 µs en coûte environ 8 une fois
  lancé, ce qui laisse environ 5 µs de coût fixe par lancement (interprétation : les durées de Nsight, mesurées à fréquence
  verrouillée, ne se comparent qu'en tendance aux temps par événements).
- Les 8 320 octets d'intermédiaires supprimés sont négligeables devant la bande passante : le débit DRAM est de 0,57 %
  avant comme après. Le gain ne vient donc pas de la réduction du trafic.

**Ce que V3 ne change pas.** La grille reste de 16 blocs pour 68 multiprocesseurs et l'occupation de 6 % : le GPU est toujours
sous-utilisé. Le noyau fusionné ajoute même des lectures non coalescées de la diagonale ; sans effet à cette taille
(0,57 % de DRAM), elles compteraient pour de plus grandes matrices (piste : charger la diagonale en mémoire partagée).

**Il n'y a pas de résultat négatif sur la chaîne de noyaux** ; seule F2 (tout fusionner) pourrait en donner un (calcul de
`A` sur un seul multiprocesseur) et elle n'a pas été testée. Sur le bout en bout, le gain est moins net (section 10.6), car
la part des transferts varie d'une exécution à l'autre.

**Ce qui reste pour V4.** Ce que V3 laisse :
- la transposition (8,4 µs) pourrait disparaître si le produit lisait `H` directement ;
- le produit `A = HᵀH` (11,1 µs) reste dense ;
- les transferts CPU/GPU, environ 45 µs, dominent maintenant le bout en bout (les deux tiers) : seul le traitement d'un lot
  de canaux, en parallèle sur plusieurs flux, permet de les amortir et de mieux remplir les 68 multiprocesseurs → **V4**.

**Limites.** Un seul canal `H`, une seule machine, une seule série de mesures ; le profil porte sur un seul noyau par
version, et V2 n'a été profilée que sur `echelleT1`.

*Formules vérifiées par émulation en Python contre la référence MATLAB (erreur relative de l'ordre de 4·10⁻⁸).*

## Étape 11 — V4 : lot de canaux et flux CUDA

*Compilée, validée et mesurée sur la RTX 2080 Ti.*

### 11.1 Définition de `r` et indépendance des travaux

`r` est l'indice d'un **canal** du lot : une réalisation `H_r` de 256 × 32, tirée avec la graine `SEED + r` (étape 5).
Physiquement, c'est un autre état du canal (autre instant ou autre sous-porteuse). Un **travail** CUDA est le calcul de
`A⁻¹₍₂₎(r)` à partir de `H_r` : copie de `H_r`, transposée, produit `A = HᵀH`, noyau fusionné de V3, copie du résultat.

Les travaux sont indépendants : `A⁻¹₍₂₎(r)` ne dépend que de `H_r`. Dans le code, chaque canal possède ses propres tampons
GPU (`H`, `Hᵀ`, `A`, `A⁻¹₍₂₎`) et son propre bloc de la sortie hôte ; aucun noyau ne lit ce qu'un autre canal écrit. Aucune
synchronisation entre canaux n'est donc nécessaire.

```text
canal r :  H2D(H_r) -> transposée -> produit (A = Hᵀ H) -> noyau fusionné -> D2H(A⁻¹₍₂₎(r))
```

### 11.2 Choix du lot : B = 16

| Raison | Détail |
|---|---|
| partage équitable | 16 est divisible par 1, 2 et 4 : chaque flux reçoit 16, 8 ou 4 canaux, sans reste |
| assez de travail par flux | avec 4 flux, chaque flux enchaîne 4 canaux : le recouvrement a de quoi se produire |
| coût de la référence | `H_lot.bin` = 524 288 octets, `Ainv2_lot_ref.bin` = 131 072 octets ; génération instantanée |
| déterminisme | canal `r` tiré avec `SEED + r` (`RandStream('mt19937ar')`), identique à chaque exécution |

C'est un choix de l'équipe, pas un résultat : un lot plus grand donnerait des mesures plus stables, un lot plus petit
sous-alimenterait 4 flux. Le programme déduit `B` de la taille de `H_lot.bin`.

### 11.3 Plannings à 1, 2 et 4 flux

Le canal `r` est placé sur le flux `r mod S`. Les quatre étapes d'un canal sont mises en file sur le même flux, donc dans
l'ordre. Chaque case ci-dessous est un canal complet (H2D, trois noyaux, D2H).

```text
S = 1 : flux 0 | c0 | c1 | c2 | c3 | c4 | ... | c15 |

S = 2 : flux 0 | c0 | c2 | c4 | ... | c14 |
        flux 1 | c1 | c3 | c5 | ... | c15 |

S = 4 : flux 0 | c0 | c4 | c8  | c12 |
        flux 1 | c1 | c5 | c9  | c13 |
        flux 2 | c2 | c6 | c10 | c14 |
        flux 3 | c3 | c7 | c11 | c15 |
```

Ce schéma décrit l'**ordre de mise en file**, pas une exécution simultanée garantie : le pilote décide de ce qui se
recouvre réellement (section 11.8).

### 11.4 Ordre, événements et synchronisation

| Besoin | Mécanisme |
|---|---|
| H2D avant les noyaux, noyaux dans l'ordre, D2H après | même flux : ordre de mise en file garanti |
| copies asynchrones vraiment asynchrones | mémoire hôte **épinglée** (`cudaMallocHost`) pour `H_lot` et la sortie |
| deux canaux sans conflit d'écriture | tampons GPU et zone de sortie distincts par canal |
| mesurer le lot complet | `cudaEventRecord(debut, 0)` avant et `cudaEventRecord(fin, 0)` après le lot : le flux 0 est synchronisé avec les flux bloquants, donc `debut` précède tout le travail et `fin` suit tout le travail |
| lire la sortie sur l'hôte | `cudaEventSynchronize(fin)` avant de lire |

Extrait de `main_v4.cpp` :

```cpp
void traiterCanal(const float* hoteH, float* hoteSortie, const CanalGPU& c, cudaStream_t flux)
{
    cudaMemcpyAsync(c.H, hoteH, ..., cudaMemcpyHostToDevice, flux);
    lancerTransposee(c.H, c.Ht, NBS, KU, flux);
    lancerProduit(c.Ht, c.H, c.A, KU, NBS, KU, flux);
    lancerAinv2Fusionne(c.A, c.Ainv2, KU, flux);
    cudaMemcpyAsync(hoteSortie, c.Ainv2, ..., cudaMemcpyDeviceToHost, flux);
}
// lot : pour r = 0..B-1, traiterCanal(..., flux[r % S])
```

Les noyaux sont ceux de V3, sans modification : seul le paramètre de flux est ajouté. L'algorithme est donc inchangé.

### 11.5 Validation

| Contrôle | Résultat |
|---|---|
| 16 canaux × 3 configurations contre MATLAB (`mp2_comparer('v4', ...)`) | **48 PASS**, 0 FAIL |
| erreur absolue maximale | 2,83·10⁻⁹ |
| erreur relative de Frobenius maximale | 2,94·10⁻⁷ (seuil 10⁻⁵) |
| sorties à 1, 2 et 4 flux | **identiques octet pour octet** (`cmp`, et contrôle dans le programme) |
| memcheck (`compute-sanitizer`, 2 répétitions) | `ERROR SUMMARY: 0 errors` (`03_Validation/Sanitizer/v4_memcheck.txt`) |

Fichier : `03_Validation/MATLAB_Comparison/v4_batch_validation.csv`. Les limites du memcheck sont celles de la section 8.4 :
aucun accès illégal dans cette exécution, mais ni fuites ni courses de données ne sont couvertes. L'indépendance des canaux
repose sur la conception (tampons séparés), pas sur un outil.

**Seuil de tolérance 10⁻⁵ (justification).** Une erreur relative de `float` simple vaut quelques 10⁻⁷ ; les erreurs
observées sont de 1,9 à 2,9·10⁻⁷ (V4) et 2,6·10⁻⁷ (V1 à V3). Le seuil laisse une marge d'environ 30 fois sur ces valeurs, et
reste très inférieur à l'erreur d'approximation de NSE₂ elle-même (19,65 %) : un vrai défaut d'algorithme serait détecté,
un simple arrondi ne produit pas de faux échec. Le même seuil sert pour V1 à V4. C'est un choix de l'équipe, à confirmer.

### 11.6 Mesures

Lot de 16 canaux, 100 répétitions, un lot d'échauffement, événements CUDA autour du lot complet (copies comprises).
Une seule série de mesures. Fichiers : `04_Performance/V4_Throughput/v4_1stream.csv`, `v4_2stream.csv`, `v4_4stream.csv`,
`v4_throughput_summary.csv`.

| Flux | Lot, moyenne (ms) | Lot, minimum (ms) | Par canal, moyenne (µs) | Débit (canaux/s) | Gain contre 1 flux (moyenne) | Gain (minimum) |
|---|---|---|---|---|---|---|
| 1 | 1,757 | 1,690 | 109,8 | 9 107 | 1,00 | 1,00 |
| 2 | 1,040 | 0,967 | 65,0 | 15 380 | 1,69 | 1,75 |
| 4 | 0,886 | 0,773 | 55,4 | 18 050 | 1,98 | 2,19 |

Débit = `B` / temps moyen du lot. L'écart entre moyenne et minimum est de 4 % (1 flux), 8 % (2 flux) et 15 % (4 flux) :
la variabilité augmente avec le nombre de flux.

### 11.7 Interprétation

- **Le débit augmente avec le nombre de flux** : × 1,69 avec 2 flux, × 1,98 avec 4 (efficacité de 84 % puis 50 % par rapport
  à un gain idéal de × 2 et × 4).
- **Rendement décroissant.** Doubler de 2 à 4 flux ne donne que × 1,17 (moyennes) ou × 1,25 (minima).
- **Cohérence avec V3.** À 2 flux, le temps par canal (65 µs) est proche du temps bout en bout de V3 pour un seul canal
  (68,8 µs).
- **Les 110 µs par canal à 1 flux** (contre 68,8 µs pour V3) sont expliqués en partie par la trace Nsight Systems
  (section 11.8) : un canal n'occupe le GPU que 17 µs, le reste est de l'attente entre opérations successives. Le gain
  « contre 1 flux » part donc d'une base ralentie par ces attentes ; il ne se lit pas comme un gain contre V3.

### 11.8 Trace Nsight Systems : ce qu'elle montre et ce qu'elle ne montre pas

Trace de `mp2_v4.exe` avec 2 répétitions (`04_Performance/Nsight_Systems/v4_streams.nsys-rep`, export texte
`v4_streams.txt`, chronologie `v4_nsys_overview.png`). Analyse de l'export par `analyse_nsys.py`, résultats dans
`v4_nsys_analysis.csv` : un lot = 80 opérations GPU (16 canaux × copie H, 3 noyaux, copie du résultat). Les temps sous
profileur sont plus longs que sans profileur (lot de 1 flux : 1,98 ms dans la trace, 1,76 ms sans) : on ne compare que les
tendances.

| Flux (dernier lot mesuré) | Étendue du lot sur le GPU (µs) | GPU occupé (somme des durées, µs) | GPU occupé (%) | Paires d'opérations de flux différents qui se chevauchent | Émission des 80 appels côté CPU (µs) |
|---|---|---|---|---|---|
| 1 | 1 984 | 271 | 14 | 0 | 883 |
| 2 | 1 151 | 278 | 24 | 4 | 836 |
| 4 | 1 035 | 277 | 27 | 11 | 1 028 |

Ce que la trace établit :
- **Il y a du recouvrement, mais peu.** À 2 et 4 flux, certaines opérations de flux différents se chevauchent (copie H avec
  noyau, copie du résultat avec copie H) ; avec 1 flux, jamais. La concurrence maximale est de 2 opérations. Aucun recouvrement
  noyau / noyau n'apparaît.
- **Le GPU travaille très peu.** Le travail utile d'un lot est d'environ 275 µs (17 µs par canal : noyau 3,4 µs, copie H
  5,3 µs, copie du résultat 1,5 à 2 µs), mais l'étendue du lot est de 1 à 2 ms : le GPU est occupé 14 % du temps à 1 flux et
  27 % à 4 flux. Le reste est de l'attente.
- **Explication des 110 µs par canal à 1 flux.** Les opérations d'un même flux s'exécutent l'une après l'autre avec une
  attente de l'ordre de 20 à 25 µs entre elles (124 µs par canal pour 17 µs de travail). Plusieurs flux interposent les canaux
  et masquent ces attentes : c'est la source principale du gain, davantage que le chevauchement de calculs.
- **Plafond à 4 flux.** Émettre les 80 appels CUDA prend à lui seul environ 0,84 à 1,03 ms côté CPU (10 à 13 µs par appel,
  profileur actif), soit presque toute la durée du lot à 4 flux (1,04 ms). Au-delà, plus de flux n'aiderait pas : le temps est
  borné par l'émission des appels, non par le GPU.

Ce que la trace ne permet pas de conclure :
- Les durées d'appel sont gonflées par le profileur ; la part exacte de l'émission côté CPU sans profileur n'est pas mesurée.
- La cause des attentes entre opérations (pilote, ordonnancement Windows) n'est pas isolée : c'est une interprétation.
- Un seul lot analysé par configuration (deux mesures), une seule machine.
- On ne sait pas si les 4 recouvrements observés à 2 flux sont représentatifs (3 à 7 selon le lot).

### 11.9 Recommandation

**Configuration recommandée : 4 flux**, pour un lot de 16 canaux sur cette machine. C'est la configuration au débit le plus
élevé mesuré (18 050 canaux/s, × 1,98 contre 1 flux).

Cette recommandation pourrait changer si :
- une série de mesures répétées montrait que l'écart entre 2 et 4 flux (× 1,17) est dans le bruit : **2 flux** suffirait alors,
  avec une gestion plus simple ;
- l'émission des appels n'était plus le facteur limitant (moins d'appels par canal, regroupement de plusieurs canaux en un seul
  lancement ou graphes CUDA) : le GPU, occupé à 27 % seulement, pourrait alors absorber plus de flux ;
- le lot devenait beaucoup plus grand ou plus petit, ou le GPU ou la taille des matrices changeait (plus de travail par noyau
  modifie le recouvrement possible).

**Pistes non testées :** réduire le nombre d'appels par canal, traiter plusieurs canaux par lancement de noyau, utiliser des
graphes CUDA.

---

## Étape 12 — Validation au niveau système

*Faite pour V1, V2 et V3 sur la réalisation de référence.*

### 12.1 Méthode

La validation par matrice (étapes 8 à 11) montre que `A⁻¹₍₂₎` de CUDA est correcte. Ici, on vérifie qu'elle donne le même
**résultat de détection**. `mp2_systeme.m` (`03_Validation/System_Level/`) :
1. régénère la réalisation figée (canal, symboles, bruit) avec `SEED` et vérifie que son canal est identique à `H.bin` ;
2. lit `Ainv2.bin` produit par CUDA ;
3. calcule `X̂ = A⁻¹₍₂₎ Hᵀ Y` pour trois détecteurs : ZF exact (`A⁻¹` exacte), NSE₂ MATLAB et NSE₂ avec la matrice CUDA ;
4. compare BER, EVM (RMS et maximale) et constellation.

Conformément à la répartition des rôles, CUDA ne calcule que `A⁻¹₍₂₎` ; `Hᵀ Y`, la multiplication par `A⁻¹₍₂₎` et les
métriques sont faites par MATLAB. Les données : 3 000 vecteurs de 32 symboles 4-QAM, SNR 15 dB, soit 192 000 bits.

### 12.2 Résultats

| Détecteur | Erreurs de bits | BER | EVM RMS (%) | EVM max (%) |
|---|---|---|---|---|
| ZF exact | 0 | 0 | 4,8175 | 16,84 |
| NSE₂ MATLAB | 0 | 0 | 19,0968 | 73,95 |
| NSE₂ CUDA V1 | 0 | 0 | 19,0968 | 73,95 |
| NSE₂ CUDA V2 | 0 | 0 | 19,0968 | 73,95 |
| NSE₂ CUDA V3 | 0 | 0 | 19,0968 | 73,95 |

Fichiers : `03_Validation/System_Level/v1_systeme.csv`, `v2_systeme.csv`, `v3_systeme.csv` et les constellations
`vX_constellation.png`. L'EVM RMS de NSE₂ CUDA ne diffère de celle de NSE₂ MATLAB que de l'ordre de 2·10⁻⁶ points de
pourcentage (19,0967561 contre 19,0967544) : c'est l'écart d'arrondi de la simple précision. V1, V2 et V3 donnent des résultats
identiques, comme attendu, puisque leurs `Ainv2.bin` sont identiques octet pour octet.

### 12.3 Interprétation

- **CUDA reproduit NSE₂ MATLAB** : mêmes erreurs de bits (zéro) et mêmes EVM au sixième chiffre. L'accélération ne change pas
  le résultat de la détection.
- **NSE₂ est moins précise que ZF exact, par construction.** L'EVM passe de 4,8 % à 19,1 %. Cela vient de l'approximation de
  l'ordre 2 (erreur relative de 19,65 % sur la matrice, étape 6) et non de CUDA. La constellation NSE₂ est rétrécie (points
  centrés vers ±0,85 au lieu de ±1) et plus dispersée, ce qui est visible à l'identique pour MATLAB et CUDA.
- **Aucune erreur de bit pour les trois détecteurs**, car la marge de décision en 4-QAM reste suffisante à ce SNR : la décision
  se fait sur le signe, que le rétrécissement ne modifie pas.

### 12.4 Limites

- **Une seule réalisation** (un canal, 3 000 vecteurs). Avec 192 000 bits et aucune erreur, on ne peut affirmer qu'un BER
  inférieur à environ 1,6·10⁻⁵ (intervalle à 95 %), pas un BER nul. Une validation plus solide demanderait plusieurs canaux ou un
  SNR plus bas.
- **V4 n'est pas validée à ce niveau** : les canaux du lot n'ont ni symboles ni bruit associés ; ils sont validés au niveau de
  la matrice (48 PASS, section 11.5). Le résultat système de V4 découle de l'égalité des matrices.
- La comparaison porte sur le **calcul de `A⁻¹₍₂₎` par CUDA** ; `Hᵀ Y` et `X̂` restent en MATLAB. Le script de l'enseignant
  original (qammod, awgn) n'a pas été exécuté (Communications Toolbox absente) ; `mp2_realisation.m` en est une adaptation.

---

## Étape 13 — Comparaison consolidée V1 à V4 (section 9 du rapport final)

Toutes les valeurs viennent de `02_CUDA/Vx/out/vx_timing.csv` et `04_Performance/V4_Throughput/` ; une seule série de mesures
(100 répétitions), RTX 2080 Ti.

| | V1 | V2 | V3 | V4 (V3 + flux) |
|---|---|---|---|---|
| lancements de noyaux par canal | 6 | 6 | 3 | 3 |
| chaîne de noyaux, un canal (µs) | 52,2 | 50,3 | 24,0 | — |
| bout en bout, un canal (µs) | 83,7 | 89,2 | 68,8 | 109,8 (1 flux) ; 65,0 (2) ; 55,4 (4) par canal |
| débit (canaux/s) | 11 941 * | 11 212 * | 14 540 * | 9 107 (1 flux) ; 15 380 (2) ; 18 050 (4) |
| erreur relative de `A⁻¹₍₂₎` contre MATLAB | 2,6·10⁻⁷ | 2,6·10⁻⁷ | 2,6·10⁻⁷ | 1,9 à 2,9·10⁻⁷ (16 canaux) |
| intermédiaires en mémoire globale (octets) | — | 45 184 | 36 864 | 36 864 par canal |
| BER, EVM (système) | 0 ; 19,0968 % | 0 ; 19,0968 % | 0 ; 19,0968 % | non évaluable (étape 12) |
| memcheck | 0 erreur | 0 erreur | 0 erreur | 0 erreur |

\* Estimation : 10⁶ divisé par le temps bout en bout d'un canal, comme si les canaux étaient traités l'un après l'autre. Les
protocoles de V1 à V3 (un canal, copies synchrones, mémoire non épinglée) et de V4 (lot de 16, copies asynchrones, mémoire
épinglée) diffèrent : la comparaison de débit entre V1 à V3 et V4 est indicative, pas rigoureuse.

### 13.1 Lecture

1. **Exactitude identique.** Les quatre versions donnent la même erreur à l'arrondi près, et V1, V2 et V3 produisent des
   `Ainv2.bin` identiques octet pour octet. Le choix entre versions n'est donc pas un choix de précision.
2. **Le gain vient du nombre de lancements, pas du calcul.** V1 → V2 réduit le travail arithmétique d'un facteur 32 sur `T1` et
   `T2`, mais la chaîne ne gagne que × 1,04. V2 → V3 supprime trois lancements : la chaîne gagne × 2,09 (50,3 → 24,0 µs) alors que
   le trafic mémoire baisse de moins de 20 % et que le débit DRAM reste à 0,57 %.
3. **Le bout en bout est dominé par les transferts.** Ils représentent 31 à 45 µs sur 69 à 89 µs et varient d'une exécution à
   l'autre ; le gain bout en bout de V3 contre V2 (× 1,30) est donc moins fiable que celui de la chaîne.
4. **V4 : gain réel mais modeste contre V3 traité en séquence.** Contre son propre 1 flux, 4 flux donne × 1,98. Contre V3
   traité canal par canal (14 540 canaux/s estimés), 4 flux donne environ × 1,24 et 2 flux environ × 1,06 ; 1 flux est plus
   lent (× 0,63). Le « × 1,98 » ne se lit pas comme un gain contre V3 (voir 11.7 et 11.8).
5. **Le GPU reste sous-utilisé.** 16 blocs pour 68 multiprocesseurs, occupation de 6 %, GPU occupé 14 à 27 % du temps d'un lot
   (trace Nsight Systems) : le coût est dominé par les lancements et les attentes, pas par l'arithmétique.

---

## Étape 14 — Décision d'architecture (section 10 du rapport final)

### 14.1 Alternatives et critères

Alternatives : **V1** (noyaux génériques), **V2** (structure diagonale), **V3** (V2 fusionnée) et **V3 + V4** (V3 en lot de
canaux sur 4 flux ; V4 n'a pas d'algorithme propre, elle s'ajoute à V3).

| Critère | Poids | Mesure ou jugement |
|---|---|---|
| vitesse | 30 % | débit et latence mesurés (étape 13) |
| exactitude | 20 % | erreur contre MATLAB, BER, EVM : identiques pour toutes |
| simplicité de relecture | 15 % | nombre de noyaux et de concepts, jugement de l'équipe |
| risque de défaut / vérifiabilité | 15 % | capacité à valider chaque étape séparément, jugement de l'équipe |
| évolutivité | 20 % | comportement si `K` ou le nombre de canaux augmente, jugement de l'équipe |

### 14.2 Notes (1 à 5) et score pondéré

| Alternative | Vitesse | Exactitude | Simplicité | Risque | Évolutivité | Score |
|---|---|---|---|---|---|---|
| V1 | 2 | 5 | 4 | 5 | 2 | 3,35 |
| V2 | 2 | 5 | 3 | 4 | 4 | 3,45 |
| V3 | 4 | 5 | 3 | 3 | 4 | 3,90 |
| V3 + V4 (4 flux) | 5 | 5 | 2 | 2 | 5 | 4,10 |

Justifications des notes : V1 est la plus simple et la plus vérifiable (chaque matrice intermédiaire se compare à MATLAB) mais
son travail croît en `K³` pour `T1` et `T2`. V2 corrige cela (en `K²`) sans gain mesuré en bout en bout. V3 divise par 2 la
chaîne mais `T1` et `T2` ne se valident plus séparément. V4 ajoute la concurrence : meilleur débit mesuré, mais mémoire épinglée,
flux et recouvrement non maîtrisé (étape 11) augmentent le risque.

### 14.3 Sensibilité aux poids

Les notes sont un jugement de l'équipe ; le classement dépend des poids. Avec vitesse 15 %, exactitude 20 %, simplicité 15 %,
**risque 30 %**, évolutivité 20 %, les scores deviennent : V1 3,80 ; V2 3,75 ; V3 3,75 ; V3 + V4 3,65. **V1 passe alors en tête.**
Le classement se renverse donc si la vérifiabilité compte plus que la vitesse.

### 14.4 Recommandation

- **Retenir V3 comme noyau de calcul** : meilleure chaîne mesurée (24 µs), exactitude identique, deux fois moins de lancements.
  Garder V1 comme version de référence pour la vérification (elle compare chaque matrice intermédiaire).
- **Ajouter V4 (4 flux) seulement si l'application traite des lots de canaux** : débit mesuré × 1,98 contre 1 flux, mais seulement
  environ × 1,24 contre V3 en séquence selon une comparaison indicative. Si le débit n'est pas critique, V3 seul suffit et
  reste plus simple.
- **Pour l'évolution** (plus d'utilisateurs, plus de canaux, ordre NSE plus élevé) : le produit dense `A = HᵀH` (262 144
  multiplications) domine déjà le calcul arithmétique et croît avec `K²N` ; c'est la prochaine cible. Réduire le nombre
  d'appels par canal et regrouper plusieurs canaux dans un lancement ou un graphe CUDA traitent le goulot observé en V4.
- **Condition de renversement** : si la vérifiabilité prime sur la vitesse (poids du risque élevé), ou si l'application exige
  un EVM proche de ZF (NSE₂ donne 19 % contre 4,8 %), la décision change : V1 comme version livrée, ou un ordre NSE supérieur
  avec un calcul de `A⁻¹` différent.

---

## Étape 15 — Limites et améliorations (section 11 du rapport final)

| Version | Limites constatées | Amélioration appliquée ou envisagée | Évaluation |
|---|---|---|---|
| V1 | produits denses pour `T1` et `T2` (32 768 multiplications chacun, 65 536 pour les deux, `E` et `D⁻¹` en mémoire) ; 6 lancements ; occupation de 6 % ; lectures non coalescées (9,6 octets sur 32) | **V2** : mises à l'échelle élémentaires, `T1` en 872 instructions au lieu de 5 824 | chaîne × 1,04 seulement : le coût de lancement masque le gain arithmétique |
| V2 | toujours 6 lancements, 5 frontières par la mémoire globale, 8 320 octets d'intermédiaires relus | **V3** : noyau fusionné | chaîne × 2,09, résultat identique |
| V3 | lectures non coalescées de la diagonale (`A(j,j)`, 84 % des secteurs en excès) ; `T1` et `T2` non validables séparément ; transposition et produit dense restants ; un seul canal à la fois | charger la diagonale en mémoire partagée ; lire `H` sans transposition ; **V4** | piste non testée ; V4 en 11.6 |
| V4 | GPU occupé 14 à 27 % ; temps d'un lot proche du temps d'émission des 80 appels côté CPU ; recouvrement limité (au plus 2 opérations simultanées, aucun noyau avec un noyau) ; 110 µs par canal à 1 flux | moins d'appels par canal, graphes CUDA, plusieurs canaux par lancement | non testées |

**Limites transversales.**
- Une seule série de mesures par version, une seule machine, un seul canal pour V1 à V3 et un lot de 16 pour V4.
- Les protocoles de V1 à V3 et de V4 diffèrent (copies synchrones contre asynchrones, mémoire épinglée), ce qui limite la
  comparaison entre eux.
- Les durées de Nsight Compute ne se comparent qu'en tendance aux temps par événements ; V2 n'a été profilée que sur `echelleT1`,
  et la fusion totale (F2) n'a pas été testée.
- NSE₂ est moins précise que ZF (EVM 19,1 % contre 4,8 %) : l'accélération ne corrige pas cette approximation.
- Validation système sur une seule réalisation (192 000 bits, BER sans erreur : borne supérieure d'environ 1,6·10⁻⁵) ; V4 non
  validée à ce niveau ; script MATLAB original de l'enseignant non exécuté.
- Seuil de tolérance (10⁻⁵), taille de lot (16) et poids de la matrice de décision sont des choix de l'équipe, à confirmer.

---

## Ce qui reste à confirmer

| Point | Qui |
|---|---|
| exécution du script MATLAB original (Communications Toolbox) et comparaison des dimensions, BER, EVM | équipe |
| taille `B` du lot V4 (16, justifiée en 11.2) | responsable V4 |
| tolérance de comparaison CUDA / MATLAB (10⁻⁵, justifiée en 11.5) | équipe |
| répétition des mesures V4 sur plusieurs exécutions | équipe |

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

1. V1 est faite (étape 8).
2. V2 : exploiter la structure diagonale.
3. V3 : fusionner des noyaux.
4. V4 est faite (étape 11).
5. La validation système (étape 12), la comparaison, la décision et les limites (étapes 13 à 15) sont faites ; restent les sections 12 à 18 (contributions, responsabilité, impacts, éthique, économie, apprentissage).
