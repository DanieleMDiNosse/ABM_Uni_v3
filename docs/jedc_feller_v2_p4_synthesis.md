# P4 — Sintesi scientifica della campagna Feller (`v2_32w`, 726 run unici, N=10 seed)

> **Stato e perimetro:** Documento di sintesi scientifica **P4** sui dati verificati della nuova campagna Feller-compatibile (`2κθ/σ_v² = 1.10`, `ρ = 0` assunto, `μ = 0`, schema `QE-M/128`, 2 seed di calibrazione `21001–21002`, 10 seed di valutazione `22001–22010`, finestra `[3000, 13000)` = 50,000 s). **Nessuna modifica è stata applicata al manoscritto (`paper/`) né alla response letter (`docs/jedc_response_to_reviewers.md`)**: questo rapporto serve a valutare le nuove evidenze prima di qualsiasi aggiornamento editoriale autorizzato.

---

## 1. Provenienza, completezza e audit contabile

- **Esecuzione:** Slurm job `46431` su `SNS-M12SWA-TF` (AMD Threadripper PRO 5975WX, Python `3.11.18`, 58 pacchetti bloccati in `requirements.lock`, 32 worker spawn con `OPENBLAS/OMP/MKL/NUMBA/VECLIB/NUMEXPR=1`), durata totale **`18.27 h`**, `ExitCode 0:0`, `restarts = 0`, `MaxRSS = 14.35 GiB`, dimensione bundle `80.02 GiB`.
- **Verifica read-only finale (`--stage all --verify`):** completata in **`92.5 s`** con `readonly_unchanged = True` su tutte le 726 celle e gli 8 report.
- **Archivio locale verificato:** `abm_results/scenarios/jedc_revision_feller_v2_32w_20261124/`
  - **88/88 CSV** verificati via SHA-256 rispetto a `reports/<stage>/complete.json`.
  - **1,006 appartenenze analitiche** mappate esattamente su **726 run canonici unici** (`A05-C: 36`, `A05-E: 240`, `A06a: 420`, `A06b: 70`, `A07: 60`, `A08: 100`, `A09: 40`, `A12: 40`).
  - **Identità contabile** `H_y = fee_flow_y - lvr_flow_residual_y - flash_cost_y` verificata su ogni singola riga di ogni `replicas.csv`: errore massimo assoluto **`9.09 × 10^-13` token1**.
- **Output P4 riproducibili:** `abm_results/scenarios/jedc_revision_feller_v2_32w_20261124/p4_analysis/` (`p4_summary.json`, `a05e_frontier.csv`, `a05e_temporal_bands.csv`, `a07_jit_erosion.csv`, `historical_comparison.csv`), prodotti da `scripts/analysis/analyze_feller_p4.py`.
- **Benchmark congelati (`A05-C`, 2 seed `21001–21002`, prima della valutazione):**
  - **`Model0` (100% passivi):** `selected_static = static_100bps`; matched: `toxicity = 22.3937 bp`, `volatility_dex = 16.1926 bp`, `volatility_cex = 1.4835 bp`.
  - **`Model1` (50/50 attivi/passivi):** `selected_static = static_100bps`; matched: `toxicity = 4.5182 bp` (vs `5.5722 bp` storico non-Feller), `volatility_dex = 1.6352 bp`, `volatility_cex = 1.4835 bp`.
  - *Nota di riproducibilità cross-CPU:* su `pitagora` gli stessi seed avevano dato `static_100bps` identica, `Model1 toxicity = 4.5236 bp` (`+0.12%`) e `Model0 toxicity = 21.9658 bp` (`-1.9%`) per sensibilità di traiettoria discreta a 1 ULP tra CPU/glibc/LLVM diversi. Tutte le 726 simulazioni di questo archivio sono internamente autoconsistenti sulla medesima macchina (`SNS-M12SWA-TF`, determinismo `1w == 32w` verificato byte-per-byte).

---

## 2. Quadro sintetico: cosa regge, cosa si attenua e cosa cambia rispetto alla specifica storica (non-Feller, N=3)

| Famiglia | Conclusione storica (non-Feller, `N=3`) | Nuovo risultato (Feller `1.10`, `N=10`) | Esito |
|---|---|---|---|
| **A05-E (`Model1`)** | `toxicity - matched`: `ΔH = +56.70 ± 8.63`, `ΔShare = +16.46 pp` | `ΔH = +24.08 ± 20.07` (MCSE `6.35`, `9/10` pos), `ΔShare = +14.57 ± 1.18 pp` (`10/10` pos) | **Si attenua ma regge** |
| **A05-E (`Model0`)** | `toxicity - matched`: `ΔH = +129.51 ± 14.83`, `ΔShare = +11.69 pp` | `ΔH = +138.99 ± 36.02` (MCSE `11.39`, `10/10` pos), `ΔShare = +11.52 ± 0.45 pp` (`10/10` pos) | **Regge fortemente** |
| **A05-E (`Model1 vol_cex`)** | `volatility_cex - matched`: `ΔH = +77.34` (livello `H < 0`) | `ΔH = +8.59 ± 10.05` (MCSE `3.18`, `8/10` pos; `H = -6.27`) | **Forte attenuazione** |
| **A06a (`Model0 q=0.25`)** | `toxicity - matched`: `ΔH = +1.33 ± 17.68` (segno incerto) | `ΔH = +29.65 ± 15.72` (MCSE `4.97`, `9/10` pos) | **Rafforzato (ora positivo)** |
| **A06b (domanda elastica)** | `H_tox` crolla `-81%`; `G_mat` positivo (`+77/+65/+74`) | `H_tox` crolla `-68.2%` (`133.8 → 42.6`); `G_mat = +24.1 / +10.6 / +18.6` (`10/10` pos a `strong`) | **Regge** (calo a `moderate`, rimbalzo a `strong`) |
| **A07 (JIT off → on)** | `G_off = +51.23 → G_on = +20.46` (**erosione 60.1%**, sopravvive `3/3`) | `G_off = +24.08 → G_on = +0.40 ± 13.70` (MCSE `4.33`, `6/10` pos; **erosione 98.34%**, `E = +23.68 ± 9.22`, `10/10` pos); **ma `smart_dex_share` resta `27.83%` vs `13.14%`** | **CAMBIO SOSTANZIALE: premio PnL azzerato, partecipazione intatta** |
| **A08 (composizione LP)** | `20/80 → 80/20`: `H_ord 216.6 → 92.8`, `all_lp 266.0 → 112.5`, `G > 0` | `H_ord 209.7 → 106.0` (`-49.4%`), `all_lp 250.9 → 116.5` (`-53.6%`), `G = +73.3 → +19.2` (`8–10/10` pos) | **Regge** |
| **A09 (impatto esterno)** | `G_ON = +55.12`, `G_OFF = +53.14`, `D = -1.99 ± 4.63` (MCSE `2.67`) | `G_ON = +24.08`, `G_OFF = +23.95`, `D = -0.12 ± 3.42` (MCSE `1.08`) | **Regge (sensibilità ancor più piccola)** |
| **A12 (segnale gap → LVR)** | `matched Pearson(B_t) = 0.633`; `toxicity Pearson(B_t) = 0.012` (lungo `0.084`) | `matched Pearson(B_t) = +0.573 ± 0.057`; `toxicity Pearson(B_t) = +0.078 ± 0.073` (`N=10`, `[3000,13000)`) | **Regge** |

**Chiave interpretativa unitaria:** imporre il vincolo di Feller (`2κθ/σ_v² = 1.10`) riduce deliberatamente l'intermittenza della varianza del prezzo esterno rispetto al processo non-Feller storico (`docs/heston_data_informed_feller.md`). Di conseguenza, i burst estremi di volatilità in cui la fee adattiva estrae il maggior surplus monetario rispetto alla fee media congelata si riducono — comprimendo in `Model1` il premio monetario `toxicity - matched` da `+56.7` a `+24.1` token1 e rendendo tale premio monetario interamente assorbibile da JIT (`G_on = +0.40 ± 13.70`). Al tempo stesso, **il vantaggio congiunto di partecipazione smart DEX (`+14.6 pp`, più del doppio della quota del controllo) e il meccanismo di assorbimento dell'excess-gap (`A12`) restano intatti in tutte le sensibilità.**

---

## 3. Risultati dettagliati per famiglia (finestra `[3000, 13000)`, `N=10`, `ddof=1`)

*Convenzioni:* `H_y`, `fee_flow_y` e `lvr_flow_residual_y` sono in `token1` aggregati sulla coorte `ordinary` (attivi + passivi, esclusi `seed` e `jit`) se non diversamente indicato. `smart_dex_share` = conteggio esecuzioni smart `DEX / (DEX + CEX)`. Le `SD` rappresentano dispersione campionaria tra i 10 seed (`ddof=1`); `MCSE = SD / sqrt(10)` è l'errore Monte Carlo della media.

### 3.1 Diagnostica del transitorio sulle 4 bande temporali (`A05-E`)
Le 4 bande trimestrali post-burn-in (`[3000,5500)`, `[5500,8000)`, `[8000,10500)`, `[10500,13000)`) non mostrano deriva sistematica del transitorio (diagnostica interna alla replica, non prova formale di equilibrio):
- `Model1 toxicity`: `H_y` medio per banda = `[35.30, 32.50, 32.99, 33.03]`, `band4 - band1 = -2.28 ± 7.42` (MCSE `2.35`, `3/10` pos); fee media = `[4.57, 4.41, 4.35, 4.38]` bp.
- `Model1 matched_toxicity`: `[25.61, 25.70, 29.29, 29.13]`, `band4 - band1 = +3.52 ± 6.90` (MCSE `2.18`).
- `Model1 static_100bps`: `[744.17, 718.48, 729.05, 742.23]`, `band4 - band1 = -1.95 ± 56.17` (MCSE `17.76`).
- `Model0 toxicity`: `[142.52, 149.61, 146.73, 145.89]`, `band4 - band1 = +3.37 ± 30.04` (MCSE `9.50`).

### 3.2 `A05-E` — Frontiera congiunta `H_y`–partecipazione e incidenza delle fee (`240` run)

| Modello | Policy | `H_y` medio ± SD | `fee_flow_y` | `lvr_res` | `smart_dex_share` ± SD | Fee media (bp) | Pareto |
|---|---|---:|---:|---:|---:|---:|---|
| `Model1` | `static_100bps` | `2933.92 ± 132.32` | `3095.10` | `161.18` | `0.96 ± 0.49%` | `100.00` | non-dom |
| `Model1` | `static_30bps` | `877.71 ± 35.94` | `1022.12` | `144.40` | `2.83 ± 0.53%` | `30.00` | non-dom |
| `Model1` | `static_15bps` | `439.68 ± 20.34` | `570.01` | `130.33` | `5.26 ± 0.74%` | `15.00` | non-dom |
| `Model1` | `static_10bps` | `288.03 ± 15.04` | `414.61` | `126.59` | `7.36 ± 0.76%` | `10.00` | non-dom |
| `Model1` | **`toxicity`** | **`133.81 ± 16.34`** | **`259.84`** | **`126.03`** | **`28.25 ± 0.70%`** | **`4.43`** | **non-dom** |
| `Model1` | `static_5bps` | `127.73 ± 10.87` | `249.09` | `121.36` | `12.70 ± 1.07%` | `5.00` | dom (`toxicity`) |
| `Model1` | `matched_toxicity` | `109.74 ± 11.33` | `232.24` | `122.50` | `13.68 ± 1.08%` | `4.52` | dom (`toxicity`) |
| `Model1` | `volatility_cex` | `-6.27 ± 6.14` | `112.14` | `118.41` | `29.19 ± 0.72%` | `1.40` | non-dom |
| `Model1` | `volatility_dex` | `-6.70 ± 12.98` | `113.07` | `119.77` | `31.78 ± 0.63%` | `1.52` | non-dom |
| `Model1` | `matched_volatility_dex` | `-7.48 ± 14.94` | `111.45` | `118.93` | `24.68 ± 1.04%` | `1.64` | dom |
| `Model1` | `matched_volatility_cex` | `-14.86 ± 14.90` | `103.15` | `118.02` | `25.80 ± 0.99%` | `1.48` | dom |
| `Model1` | `static_1bps` | `-41.77 ± 17.12` | `75.96` | `117.73` | `30.12 ± 0.85%` | `1.00` | dom (`vol_dex`) |
| `Model0` | `static_100bps` | `1620.20 ± 84.57` | `1625.75` | `5.56` | `3.16 ± 0.25%` | `100.00` | non-dom |
| `Model0` | **`toxicity`** | **`584.76 ± 34.31`** | **`591.77`** | **`7.01`** | **`19.90 ± 0.43%`** | **`23.57`** | **non-dom** |
| `Model0` | `static_30bps` | `569.98 ± 30.17` | `576.41` | `6.43` | `7.16 ± 0.35%` | `30.00` | dom (`toxicity`) |
| `Model0` | `volatility_dex` | `457.69 ± 33.10` | `464.87` | `7.17` | `17.91 ± 0.38%` | `16.88` | dom (`toxicity`) |
| `Model0` | `matched_toxicity` | `445.76 ± 19.20` | `452.47` | `6.71` | `8.38 ± 0.41%` | `22.39` | dom |

- **Contrasti appaiati `dinamica - matched` (entro seed, `N=10`):**
  - `Model1 toxicity`: `ΔH = +24.08 ± 20.07` (MCSE `6.35`, `9/10` pos) = `ΔFee (+27.61) - ΔLVR (+3.53)`; `ΔShare = +14.57 ± 1.18 pp` (`10/10` pos).
  - `Model1 volatility_dex`: `ΔH = +0.78 ± 11.88` (MCSE `3.76`, `5/10` pos — nullo); `ΔShare = +7.11 ± 1.47 pp`.
  - `Model1 volatility_cex`: `ΔH = +8.59 ± 10.05` (MCSE `3.18`, `8/10` pos); `ΔShare = +3.39 ± 1.35 pp`.
  - `Model0 toxicity`: `ΔH = +138.99 ± 36.02` (MCSE `11.39`, `10/10` pos); `ΔShare = +11.52 ± 0.45 pp`.
  - `Model0 volatility_dex`: `ΔH = +128.27 ± 27.56` (MCSE `8.72`, `10/10` pos); `ΔShare = +8.17 ± 0.43 pp`.
  - `Model0 volatility_cex`: `ΔH = -2.06 ± 4.40` (MCSE `1.39`, `2/10` pos — nullo/negativo).
- **Incidenza fee per pagatore (`Model1`, quote di `fee_flow_y` del pool):**
  - `static_100bps`: noise `93.38 ± 3.29%` (`2939.7`), arb `5.96 ± 2.96%` (`188.8`), smart `0.66 ± 0.36%` (`20.9`).
  - `toxicity`: noise `45.81 ± 2.72%` (`126.6`), arb `44.99 ± 3.40%` (`126.5`), smart `9.20 ± 0.99%` (`25.3`).
  - `matched_toxicity`: noise `55.08 ± 3.71%` (`131.5`), arb `39.70 ± 3.56%` (`95.6`), smart `5.22 ± 0.49%` (`12.5`).
  - Anche sotto Feller, il surplus di fee di `toxicity` rispetto al controllo congelato proviene da **arbitraggio (`+30.9`) e smart router (`+12.8`)**, mentre i noise trader pagano **meno** (`-4.9`).

### 3.3 `A06a` — Composizione della domanda (`q = 0.25, 0.50, 0.75`, `420` celle)

Contrasti `toxicity - matched_toxicity` (media ± SD paired, MCSE, seed positivi):
- **`Model1`:**
  - `q = 0.25`: `H_tox = 50.30 ± 7.94` vs `38.75`; `ΔH = +11.55 ± 12.57` (MCSE `3.98`, `8/10` pos); `ΔShare = +14.61 pp`.
  - `q = 0.50`: `H_tox = 133.81 ± 16.34` vs `109.74`; `ΔH = +24.08 ± 20.07` (MCSE `6.35`, `9/10` pos); `ΔShare = +14.57 pp`.
  - `q = 0.75`: `H_tox = 233.31 ± 27.38` vs `182.08`; `ΔH = +51.23 ± 27.58` (MCSE `8.72`, `10/10` pos); `ΔShare = +14.62 pp`.
- **`Model0`:**
  - `q = 0.25`: `H_tox = 250.76 ± 17.74` vs `221.11`; `ΔH = +29.65 ± 15.72` (MCSE `4.97`, `9/10` pos); `ΔShare = +11.16 pp` *(ora chiaramente positivo, diversamente dal precedente `N=3` incerto)*.
  - `q = 0.50`: `H_tox = 584.76 ± 34.31` vs `445.76`; `ΔH = +138.99 ± 36.02` (MCSE `11.39`, `10/10` pos); `ΔShare = +11.52 pp`.
  - `q = 0.75`: `H_tox = 984.50 ± 53.72` vs `643.23`; `ΔH = +341.27 ± 51.73` (MCSE `16.36`, `10/10` pos); `ΔShare = +10.60 pp`.
- *Altri controller:* in `Model1`, `volatility_dex - matched` è negativo a `q=0.25` (`-10.85 ± 6.91`, `1/10` pos), nullo a `q=0.50` (`+0.78`), positivo a `q=0.75` (`+18.32`, `8/10` pos); `volatility_cex - matched` resta modestamente positivo (`+10.62 / +8.59 / +7.54`), ma in `Model0` è nullo/negativo in tutti e tre i mix (`-0.19 / -2.06 / -1.55`). Non si estende il risultato price-gap a tutte le fee dinamiche.

### 3.4 `A06b` — Domanda noise elastica alle fee (`Model1`, `70` celle, esclusa `100 bp`)

| Elasticità (`κ`) | `H_tox` ± SD | `H_mat` ± SD | `G_mat = tox - mat` (MCSE, pos) | `G_1bp` (pos) | Arrivi noise `tox` / `mat` | `smart_share` `tox` / `mat` |
|---|---:|---:|---:|---:|---:|---:|
| `zero` (`0`) | `133.81 ± 16.34` | `109.74 ± 11.33` | `+24.08 ± 20.07` (`6.35`, `9/10`) | `+175.58` (`10/10`) | `7,965` / `7,965` | `28.25%` / `13.68%` |
| `moderate` (`ln2/9`) | `87.02 ± 10.77` | `76.44 ± 10.70` | `+10.57 ± 15.05` (`4.76`, `7/10`) | `+128.79` (`10/10`) | `6,428` / `6,089` | `28.41%` / `13.74%` |
| `strong` (`ln10/9`) | `42.59 ± 5.47` | `24.01 ± 8.96` | `+18.58 ± 5.62` (`1.78`, `10/10`) | `+84.36` (`10/10`) | `4,521` / `3,251` | `28.51%` / `13.25%` |

- `H_tox` assoluto si contrae del **`-68.2%`** nello stress forte (quota condizionata `noise_dex_share` sugli arrivi ammessi stabile a `99.8%`, ma gli arrivi noise crollano da `7,965 → 4,521`).
- Il DiD sul gap relativo non è monotono: `moderate - zero = -13.50 ± 10.15` (MCSE `3.21`, `1/10` pos), mentre `strong - zero = -5.50 ± 16.10` (MCSE `5.09`), perché nello stress forte la fee costante `4.52 bp` di `matched_toxicity` perde molti più arrivi noise (`3,251`) rispetto a `toxicity` (`4,521`), che mantiene la fee bassa nei blocchi calmi.
- Scomposizione del fee-gap `tox - mat` per pagatore: `arb` (`+30.86 / +21.83 / +21.51`) e `smart` (`+12.78 / +12.10 / +12.32`) guidano il vantaggio; `noise` è negativo (`-4.88 / -18.09 / -10.06`).

### 3.5 `A07` — Liquidità Just-In-Time (`off` vs `on`, `Model1`, `q=0.50`, `60` celle)

| Policy | `H_ord` (`off → on`) | `H_jit` (`on`, `fee` / `flash`) | `smart_dex_share` (`off → on`) |
|---|---:|---:|---:|
| **`toxicity`** | `133.81 ± 16.34 → 86.26 ± 3.96` | `20.17` (`15.86` / `13.27`) | **`28.25% → 27.83%`** |
| **`matched_toxicity`** | `109.74 ± 11.33 → 85.86 ± 11.44` | `16.17` (`15.54` / `12.78`) | **`13.68% → 13.14%`** |
| `static_100bps` | `2933.92 ± 132.32 → 1411.42 ± 57.21` | `1095.61` (`1417.69` / `445.09`) | `0.96% → 0.13%` |

- **Contrasto centrale `G = H_tox - H_mat`:**
  - `G_off = +24.08 ± 20.07` (MCSE `6.35`, `9/10` pos)
  - **`G_on = +0.40 ± 13.70` (MCSE `4.33`, `6/10` pos — statisticamente indistinguibile da zero)**
  - `E = G_off - G_on = +23.68 ± 9.22` (MCSE `2.92`, **`10/10` pos**)
  - **Erosione descrittiva `mean(E)/mean(G_off)` = `98.34%`** *(vs `60.06%` nello storico non-Feller `N=3`)*.
- **Controllo avverso `static_100bps`:** `G_off = -2800.11`, `G_on = -1325.17`, `E = -1474.94 ± 114.53`; rapporto di erosione `null` (`G_off < 0`).
- **Lettura scientifica rigorosa:** sotto Heston Feller-compatibile (varianza meno intermittente), JIT riduce il surplus monetario degli LP ordinari su `matched_toxicity` fino a renderlo compatibile con zero (`+0.40 ± 13.70`). Tuttavia, **la partecipazione smart DEX resta più che doppia (`27.83%` vs `13.14%`)** con praticamente lo stesso PnL ordinario (`86.26` vs `85.86`). La precedente formulazione nel paper (*«erosione del 60% senza annullare il vantaggio monetario»*) **non è più sostenibile** nella specifica Feller e andrà riformulata in modo trasparente se il manoscritto verrà aggiornato a questa specifica.

### 3.6 `A08` — Composizione degli LP (`20/80 → 80/20` attivi/passivi, `Model1`, `100` celle)

| Attivi/Passivi | `H_ord (tox)` ± SD | `H_all_lp (tox)` | `fee_ord` | `lvr_ord` | `act/cap` / `pas/cap` | `smart_share` | `G = tox - mat` (MCSE, pos) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `20/80` (`0.8`) | `209.65 ± 19.08` | `250.88` | `267.9` | `58.3` | `8.41` / `0.52` | `25.97%` | `+73.34 ± 17.24` (`5.45`, `10/10`) |
| `40/60` (`0.6`) | `149.64 ± 13.88` | `168.67` | `254.9` | `105.2` | `3.37` / `0.25` | `27.83%` | `+31.09 ± 15.91` (`5.03`, `10/10`) |
| `50/50` (`0.5`) | `133.81 ± 16.34` | `149.27` | `259.8` | `126.0` | `2.51` / `0.17` | `28.25%` | `+24.08 ± 20.07` (`6.35`, `9/10`) |
| `60/40` (`0.4`) | `122.73 ± 12.20` | `137.30` | `269.6` | `146.9` | `1.95` / `0.15` | `28.68%` | `+20.10 ± 18.34` (`5.80`, `8/10`) |
| `80/20` (`0.2`) | `106.01 ± 9.88` | `116.53` | `292.9` | `186.9` | `1.30` / `0.11` | `29.32%` | `+19.16 ± 19.16` (`6.06`, `8/10`) |

- A capitale iniziale fissato, aumentare la quota attiva riduce sia `H_ord` (`-49.4%`) sia `H_all_lp` (`-53.6%`) perché il residuo LVR aggregato più che triplica (`58.3 → 186.9`) superando l'aumento delle fee (`+25.0`), mentre `smart_dex_share` cresce (`25.97% → 29.32%`). Il premio `G` sul controllo congelato rimane positivo in media a tutte le composizioni (`≥ 3.2× MCSE`), ma cala nettamente (`+73.3 → +19.2`) con 2/10 seed negativi al `60/40` e `80/20`.

### 3.7 `A09` — Ablazione impatto sul mercato esterno (`impact = 1.0` vs `0.0`, `40` celle)
- `toxicity`: `133.81 ± 16.34` (ON) vs `133.50 ± 13.91` (OFF), diff appaiata `-0.32 ± 3.41` (MCSE `1.08`).
- `matched_toxicity`: `109.74 ± 11.33` (ON) vs `109.54 ± 11.26` (OFF), diff appaiata `-0.19 ± 1.36` (MCSE `0.43`).
- `G_ON = +24.08 ± 20.07` (`9/10`) vs `G_OFF = +23.95 ± 18.20` (`9/10`), **DiD `D = G_OFF - G_ON = -0.12 ± 3.42` (MCSE `1.08`, `7/10` pos)**: sensibilità trascurabile nello scope testato (senza sostenere equivalenza universale).

### 3.8 `A12` — Segnale di gap in apertura `t-1` vs residuo LVR di blocco (`[3000, 13000)`, `N=10`, `40` celle)

| Policy | `Pearson(g_t, Y_t)` | `Spearman(g_t, Y_t)` | `Pearson(B_t, Y_t)` | `Spearman(B_t, Y_t)` |
|---|---:|---:|---:|---:|
| `matched_toxicity` | `+0.5280 ± 0.0728` | `+0.4041 ± 0.0242` | **`+0.5730 ± 0.0566`** | **`+0.4701 ± 0.0255`** |
| `volatility_dex` | `+0.3506 ± 0.0489` | `+0.5151 ± 0.0096` | `+0.3957 ± 0.0587` | `+0.5547 ± 0.0072` |
| `volatility_cex` | `+0.5595 ± 0.0583` | `+0.5357 ± 0.0097` | `+0.5657 ± 0.0589` | `+0.5757 ± 0.0109` |
| **`toxicity`** | `+0.3070 ± 0.0364` | `+0.3882 ± 0.0184` | **`+0.0777 ± 0.0726`** | **`+0.0705 ± 0.0154`** |

Profilo condizionato per bin di gap grezzo (`[40, +inf)` bps, 10 seed):
- Sotto `matched_toxicity` (`4.52 bp`): `mean_lvr_flow_y = 1.581`, `mean_dH = -1.322` token1/blocco.
- Sotto `toxicity` (fee allargata a `70.46 bp` nel bin estremo): `mean_lvr_flow_y = 0.248`, `mean_dH = +0.033` token1/blocco.

---

## 4. Limiti residui da mantenere espliciti

1. **Parametrizzazione Heston Feller-compatibile (`2κθ/σ_v² = 1.10`):** scelta modellistica deliberata per rispettare Feller, non fit completo dei momenti empirici di secondo ordine (`RMSE` autocovarianze ~`91%` in training, ~`87%` out-of-sample; `ρ = 0` e `μ = 0` assunti, non stimati — vedi `docs/heston_data_informed_feller.md`).
2. **Calibrazione su `N=2` seed (`21001–21002`):** la precisione del matching delle costanti congelate riflette due realizzazioni, per decisione approvata dall'autore.
3. **Implicazione per il manoscritto e la lettera ai reviewer:** i risultati storici (`non-Feller`, `N=3`) restano preservati come record separato. Se decidi di aggiornare `paper/ABM_paper.tex` e `docs/jedc_response_to_reviewers.md` alla nuova specifica Feller `N=10`, occorrerà riformulare esplicitamente:
   - l'attenuazione del premio `Model1 toxicity - matched` (`+24.1` vs `+56.7`) e di `volatility_cex`;
   - soprattutto **A07 (JIT)**, dove il premio PnL ordinario sul matched scende a `+0.40 ± 13.70` (`98.3%` erosione descrittiva), mentre la quota di partecipazione smart DEX resta più che doppia (`27.8%` vs `13.1%`);
   - il rafforzamento di `Model0 q=0.25` (ora `+29.65 ± 15.72`, `9/10` pos) e il profilo non monotono di `A06b`.
   - Le vecchie figure storiche del manoscritto sottomesso (es. heatmap a più fee e sweep block-time non rifatti qui) dovranno restare chiaramente etichettate come specifica storica salvo ulteriore matrice autorizzata.
