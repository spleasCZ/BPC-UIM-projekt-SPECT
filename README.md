# BPC-UIM projekt – Téma 2: Diagnostika poruch prokrvení myokardu ze SPECT

Binární klasifikace SPECT vyšetření srdce na **normální (0)** a **abnormální (1)** nález
z hodnot prokrvení 22 oblastí levé komory v klidu a po zátěži. Úspěšnost se hodnotí
Matthewsovým korelačním koeficientem (MCC).

**Výsledek:** odhad MCC na nových datech (opakovaná stratifikovaná 5-fold CV, 10 repetic)
**0,55 ± 0,02** – logistická regrese nad 10 klinicky motivovanými příznaky (skóre defektů
a skóre ischemie vůči pacientům s normálním nálezem). Logistická regrese nad surovými
44 příznaky dosahuje jen 0,43.

## Spuštění

```bash
pip install -r requirements.txt      # Python 3.13
python train.py                      # porovnání modelů + trénink a uložení finálního modelu (~10–20 min)
python train.py --procesy 4          # totéž s max. 4 paralelními procesy (menší nároky na paměť)
python train.py --bez-porovnani      # jen finální model podle config/config.json (~10 s)
python testing.py                    # vyhodnocení uloženého modelu (DATA_PATH v souboru)
python -m unittest discover -s tests -t .   # jednotkové testy
```

`testing.py` nezávisí na pracovním adresáři: model i kód načítá relativně ke svému umístění.
Ověřeno v čistém virtuálním prostředí nainstalovaném jen z `requirements.txt`.

## Struktura repozitáře

```
├── testing.py              # vyhodnocení natrénovaného modelu (nacti_model, predzpracuj, predikuj)
├── train.py                # porovnání kandidátů, statistické testy, trénink finálního modelu
├── requirements.txt        # knihovny s přesnými verzemi
├── config/config.json      # nastavení experimentů (CV, předzpracování, kandidátní modely)
├── data/train.csv          # trénovací data
├── dataio/io.py            # načítání CSV, ukládání/načítání modelu (joblib)
├── logs/                   # log trénování, tabulky výsledků, grafy
├── models/model.joblib     # naučené předzpracování + klasifikátor + rozhodovací práh
├── src/
│   ├── predzpracovani.py   # transformátor PredzpracovaniPerfuze (ořez, imputace, skóre defektů a ischemie)
│   ├── model.py            # kandidátní modely, ladění prahu na MCC, export modelu
│   ├── trenovani.py        # opakovaná stratifikovaná k-fold CV
│   ├── hodnoceni.py        # Se, Sp, PPV, NPV, F1, kappa, AUC, McNemar, Friedman + Nemenyi, Wilcoxon
│   └── grafy.py            # grafy do logs/
├── tests/                  # jednotkové testy (unittest)
└── utils/metrics.py        # matice záměn a MCC
```

## Popis řešení

### 1. Analýza dat

- 187 pacientů, 44 příznaků (`oblast01_klid` … `oblast22_zatez`), třídy 39 : 148 (20,9 % : 79,1 %).
- 398 chybějících hodnot (4,8 % buněk), alespoň jedna chybí u 159 z 187 pacientů →
  vyřazení řádků nepřichází v úvahu (a při testování je to zakázané).
- 136 extrémně nízkých hodnot (pod Q1 − 3·IQR) u 29 pacientů – **všichni mají abnormální nález**.
  Nejde tedy o chyby měření, ale o skutečné perfuzní defekty, které nesou nejsilnější informaci.
  Proto je nemažeme ani agresivně neořezáváme (ořez na 1. a 99. percentil v CV MCC nezlepšil).
- Klidová a zátěžová hodnota téže oblasti spolu silně korelují (r = 0,45–0,89).
- Kvůli nevyváženosti tříd je accuracy zavádějící: model „vždy abnormální“ má Acc = 79 %, ale MCC = 0.

### 2. Předzpracování (`src/predzpracovani.py`)

Vše je jeden scikit-learn transformátor, který se učí **jen na trénovacích datech**
(uvnitř každého foldu CV) a při predikci jen aplikuje naučené parametry. Nikdy neodstraní řádek.

1. **Výběr a seřazení sloupců podle názvu** – na pořadí sloupců v CSV nezáleží, `target` se ignoruje,
   případný chybějící sloupec se doplní jako NaN.
2. **Ošetření odlehlých hodnot** – ořez na fyziologický rozsah 0–100 a na rozsah (min–max)
   trénovacích dat. Chrání model před nesmyslnými hodnotami v testovacích datech,
   ale zachovává reálné defekty.
3. **Imputace** chybějících hodnot metodou KNN (5 sousedů) – využívá korelaci mezi oblastmi.
4. **Skóre defektů** podle principu „normální databáze“, který se používá při klinickém
   hodnocení SPECT: pro každou oblast se spočte z-skóre vůči pacientům s *normálním* nálezem
   v trénovacích datech, `z = (x − μ_norm) / σ_norm`, a závažnost defektu `d = max(−z, 0)`.
   Z toho vzniká 7 příznaků:

   | příznak | význam |
   |---|---|
   | `SSS` = Σ d_zátěž | obdoba *summed stress score* – celkový defekt po zátěži |
   | `SRS` = Σ d_klid | obdoba *summed rest score* – trvalý defekt (jizva) |
   | `SDS` = Σ max(d_zátěž − d_klid, 0) | obdoba *summed difference score* – zátěží vyvolaná ischemie |
   | `min_z_zatez`, `min_z_klid` | nejhorší oblast po zátěži / v klidu |
   | `pocet_defektu_zatez`, `pocet_defektu_klid` | počet oblastí se z < −2 |

5. **Skóre ischemie** – stejný princip „normální databáze“ aplikovaný na *rozdíl* klid − zátěž
   v každé oblasti: `z_r = (r − μ_norm,r) / σ_norm,r`, kde `r = x_klid − x_zátěž`. Kladné `z_r`
   znamená, že se oblast po zátěži zhoršila víc, než je u zdravého srdce obvyklé (reverzibilní
   defekt = ischemie). Na rozdíl od SDS se ischemie projeví i tehdy, když oblast po zátěži
   neklesne pod normální průměr (např. pacient s celkově vyšším prokrvením). 3 příznaky:

   | příznak | význam |
   |---|---|
   | `ischemie_soucet` = Σ max(z_r, 0) | celková zátěží vyvolaná ischemie |
   | `ischemie_max` = max z_r | nejvíce ischemická oblast |
   | `pocet_ischemickych_oblasti_z` | počet oblastí se z_r > 2 |

6. **Standardizace** (StandardScaler) naučená na trénovacích datech.

Porovnání variant předzpracování se stejným klasifikátorem (LR, C = 0,03) a stejnou CV
(`python train.py --config config/experiment_predzpracovani.json`, výstupy v `logs/experiment_predzpracovani/`):

| příznaky (počet) | MCC | AUC | MCC train |
|---|---|---|---|
| surové hodnoty + rozdíly klid − zátěž (66) | 0,444 ± 0,027 | 0,849 | 0,592 |
| surové hodnoty (44) | 0,458 ± 0,022 | 0,855 | 0,578 |
| surové hodnoty + skóre defektů (51) | 0,472 ± 0,025 | 0,864 | 0,601 |
| skóre defektů + souhrnné statistiky (13) | 0,478 ± 0,035 | 0,873 | 0,567 |
| skóre defektů + rozdíly (29) | 0,485 ± 0,021 | 0,846 | 0,605 |
| skóre defektů (7) | 0,490 ± 0,024 | 0,870 | 0,573 |
| skóre defektů + ischemie, imputace mediánem místo KNN | 0,511 ± 0,035 | 0,871 | 0,585 |
| skóre defektů + ischemie, navíc ořez na 1. a 99. percentil | 0,549 ± 0,022 | 0,873 | 0,608 |
| **skóre defektů + skóre ischemie (10)** | **0,550 ± 0,024** | **0,873** | 0,607 |

Friedmanův test: χ²_F = 52,3, p = 1,5·10⁻⁸. Méně, ale informativnějších příznaků snižuje
přeučení – při 39 normálních pacientech je 44 a více příznaků příliš mnoho. Skóre ischemie
zlepšilo MCC ve všech 10 repeticích (Wilcoxon p = 0,002). KNN imputace je lepší než mediánová
(p = 0,004), protože využívá korelaci sousedních oblastí. Ořez percentilů výsledek nemění (p = 0,80).

### 3. Modely a volba rozhodovacího prahu (`src/model.py`)

Kandidáti: logistická regrese (LR, silná L2 regularizace C = 0,03), SVM s RBF jádrem (Plattova
kalibrace), Gaussovský naivní Bayes (NB), k-NN, náhodný les (RF), neuronová síť MLP (1 skrytá
vrstva, 16 neuronů, L2 regularizace α = 10) a soft-voting ensemble (LR + MLP). Pro srovnání
i LR nad surovými daty a LR bez skóre ischemie. LR, SVM a RF používají váhy tříd `balanced`.

Výchozí práh 0,5 je při nevyvážených třídách nevhodný, proto je každý model obalen
`TunedThresholdClassifierCV`: práh pravděpodobnosti třídy 1 se volí tak, aby **maximalizoval MCC**
ve vnitřní opakované stratifikované 5-fold CV (5 repetic) na trénovacích datech
(graf `logs/prah_mcc.png`: u finální LR by při prahu 0,5 bylo MCC ≈ 0,46, při zvoleném 0,376 ≈ 0,61;
práh je pod 0,5, protože váhy `balanced` posouvají pravděpodobnosti ve prospěch menšinové třídy 0).

### 4. Validace (`src/trenovani.py`)

- **Opakovaná stratifikovaná 5-fold křížová validace, 10 repetic**, stejná rozdělení pro všechny
  modely (párové srovnání). Stratifikace zachovává poměr tříd v každém foldu.
- Předzpracování (vč. „normální databáze“) i ladění prahu probíhá **uvnitř** trénovací části
  každého foldu (vnořená CV) – testovací fold se učení nijak neúčastní, nedochází k úniku informace.
- Hlavní metrika: MCC z out-of-fold predikcí každé repetice; dále AUC, Acc, vyvážená správnost,
  Se, Sp, PPV, NPV, F1 a Cohenovo kappa (indexy z přednášky „Hodnocení ASU“).
- Resubstituce (hodnocení na trénovacích datech) slouží jen ke kontrole přeučení.

### 5. Výsledky

Průměr přes 10 repetic CV (± směrodatná odchylka přes repetice; `MCC train` = resubstituce):

| model | MCC | AUC | Acc | Se | Sp | PPV | NPV | kappa | MCC train |
|---|---|---|---|---|---|---|---|---|---|
| **LR** | **0,550 ± 0,024** | 0,873 | 0,828 | 0,845 | 0,764 | 0,931 | 0,566 | 0,539 | 0,607 |
| kNN | 0,550 ± 0,029 | 0,855 | 0,834 | 0,860 | 0,736 | 0,925 | 0,582 | 0,543 | 1,000 |
| Ensemble (LR + MLP) | 0,547 ± 0,026 | 0,871 | 0,824 | 0,838 | 0,772 | 0,933 | 0,557 | 0,534 | 0,603 |
| MLP | 0,546 ± 0,021 | 0,868 | 0,825 | 0,841 | 0,767 | 0,932 | 0,560 | 0,534 | 0,604 |
| SVM | 0,535 ± 0,023 | 0,854 | 0,826 | 0,849 | 0,738 | 0,925 | 0,563 | 0,526 | 0,630 |
| RF | 0,504 ± 0,029 | 0,859 | 0,815 | 0,843 | 0,708 | 0,917 | 0,545 | 0,496 | 0,740 |
| NB | 0,491 ± 0,031 | 0,859 | 0,765 | 0,745 | 0,841 | 0,947 | 0,465 | 0,451 | 0,547 |
| LR (bez skóre ischemie) | 0,490 ± 0,024 | 0,870 | 0,794 | 0,804 | 0,754 | 0,926 | 0,504 | 0,472 | 0,573 |
| LR (surová data) | 0,429 ± 0,025 | 0,849 | 0,729 | 0,708 | 0,808 | 0,934 | 0,423 | 0,386 | 0,592 |

Skóre ischemie zvýšilo MCC logistické regrese z 0,490 na 0,550 při stejném klasifikátoru
i stejných rozděleních dat; zlepšení se projevilo u všech typů modelů.

Statistické porovnání (MCC v 10 repeticích):

- **Friedmanův test:** χ²_F = 55,5, p = 4·10⁻⁹ → modely se liší.
- **Nemenyiho test** (CD = 3,80): LR je významně lepší než NB, LR bez skóre ischemie
  a LR nad surovými daty; od kNN, MLP, ensemblu, SVM a RF se významně neliší.
- **Wilcoxonův párový test** LR vs. kNN: p = 0,92. **McNemarův test** na OOF predikcích
  1. repetice vyšel ve prospěch kNN (n01 = 0, n10 = 7, p = 0,02), ale přes všech 10 repetic
  jsou oba modely rovnocenné (shodný průměr MCC 0,550).

Zvolen byl model s nejvyšším průměrným MCC (a nejlepším průměrným pořadím) – **LR** (práh 0,376).
Je zároveň nejjednodušší a nejméně přeučený: rozdíl MCC mezi resubstitucí (0,592) a CV (0,550)
je jen 0,04, zatímco kNN si trénovací data „pamatuje“ (MCC train = 1,0) a má nižší AUC.

Koeficienty finální LR (standardizované příznaky) odpovídají klinickému výkladu: největší váhu
má počet defektů po zátěži (+0,34) a nejhorší oblast po zátěži (`min_z_zatez`, −0,32), dále SDS
(+0,26), SSS (+0,25) a tři skóre ischemie (+0,18 až +0,23); klidové příznaky (jizva) mají váhu menší.
Silná regularizace (C = 0,03) rozkládá váhu mezi korelované příznaky místo toho, aby se spoléhala
na jeden z nich.

Matice záměn finálního modelu z out-of-fold predikcí 1. repetice CV (`logs/matice_zamen_cv.png`;
průměr přes 10 repetic: TP = 125, FN = 23, FP = 9,2, TN = 29,8):

|  | Y = 1 | Y = 0 |
|---|---|---|
| **T = 1** | TP = 122 | FN = 26 |
| **T = 0** | FP = 10 | TN = 29 |

Grafy v `logs/`: `porovnani_modelu.png` (MCC přes repetice), `roc_krivky.png`, `prah_mcc.png`,
`matice_zamen_cv.png`. Kompletní záznam je v `logs/trenovani.log`, čísla v `logs/*.csv` a `logs/vysledky.json`.

### Vyzkoušené varianty bez zlepšení

Orientační experimenty mimo `train.py` (LR, C = 0,03; 2 × 10 repetic 5-fold CV; MCC finálního
nastavení v tomto protokolu = 0,573). Rozdíl do ±0,01 je v rámci šumu.

| varianta | MCC |
|---|---|
| sčítat jen odchylky větší než 0,5σ / 1σ (potlačení šumu) | 0,549 / 0,532 |
| kvadratická závažnost defektů (Σ d²) navíc | 0,571 |
| skóre za „území“ – shluky korelovaných oblastí (4 / 6 / 8 shluků) | 0,533 / 0,541 / 0,555 |
| relativní prokrvení (hodnoty vztažené k nejlépe prokrvené oblasti pacienta) | 0,532 |
| nelineární LR (splajny příznaků) | 0,553 |
| L1 regularizace | 0,49 |
| ensemble LR + kNN / LR + kNN + SVM / LR + kNN + MLP | 0,565 / 0,569 / 0,561 |
| imputace KNN se 3 / 10 sousedy | 0,559 / 0,561 |
| iterativní imputace / skóre bez imputace (jen z naměřených oblastí) | 0,534 / 0,544 |
| víc opakování vnitřní CV pro volbu prahu (5 × 5 / 10 / 20) | 0,557 / 0,565 / 0,561 |
| σ normální databáze přiblížená ke společné hodnotě všech oblastí (λ = 0,7) | 0,578 |

Žádná varianta nepřinesla spolehlivé zlepšení, proto zůstává jednodušší řešení.

### Omezení

- Dat je málo (39 normálních nálezů): směrodatná odchylka MCC mezi jednotlivými foldy je ≈ 0,15.
  Na skrytém testovacím souboru podobné velikosti je proto nutné počítat s rozptylem výsledku řádově ±0,1.
- Odhad 0,55 je mírně optimistický, protože příznaky, hyperparametry i model byly vybrány
  na stejných datech. Proto jsme výběr ověřili ještě na dvou dalších sadách rozdělení CV
  (jiný seed, 10 repetic), které se pro výběr nepoužily: LR se skóre ischemie dosáhla
  MCC 0,56, původní nejlepší model bez skóre ischemie (MLP, α = 3) 0,54 a původní LR (C = 0,3) 0,52.

## Testy

`tests/` obsahuje jednotkové testy: MCC a matice záměn (porovnání se scikit-learn),
indexy klasifikace na příkladu z přednášky (detekce hypertrofie LK), Friedmanův test
na příkladu z přednášky (χ²_F = 15,05), McNemarův test, předzpracování (žádný řádek
neodstraněn, žádné NaN na výstupu, nezávislost na pořadí sloupců a na sloupci `target`,
ořez extrémních hodnot, chybějící sloupec, skóre ischemie) a celý řetězec `testing.py`.
