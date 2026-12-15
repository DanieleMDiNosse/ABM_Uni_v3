# A05 — Chiusura: PnL e DEX share, orizzonte 13000/3000

## Conclusione scientifica
A05 documenta un compromesso tra redditività degli LP e partecipazione al DEX, non un vincitore economico universale. La statica selezionata a 100 bps massimizza il criterio PnL congelato, ma sacrifica gran parte della quota smart DEX: non va presentata come la policy economicamente migliore. Toxicity migliora congiuntamente PnL e DEX share rispetto alla propria statica mean-matched in entrambi i modelli; non domina tutte le statiche.

Su indicazione esplicita dell'utente, **PnL e DEX share sono entrambi essenziali nella lettura economica: un aumento del PnL accompagnato da un forte crollo della share non rende buona la policy.** Questo aggiorna l'interpretazione, non la selezione già congelata. Non sono introdotti una soglia numerica di share, un punteggio scalare o un nuovo winner rifittato sui risultati di valutazione.

Stato formale e riconciliazione delle review: `abm_results/scenarios/jedc_revision_A05_benchmarks/execution_A05_closure_v1/closure.json`. La chiusura è circoscritta al disegno osservato, non certifica precisione generale, stazionarietà o ottimalità globale. A06 non è avviata.

## Disegno, stimandi e unità
- Disegno: `configs/experiments/jedc_A05_long_horizon_v1.yml`; scenario `configs/scenarios/jedc_revision_A05_long_horizon_v1.yml`.
- 108 run verificate: 36 calibrazione, 72 valutazione; 16 checkpoint seriali recuperati e 92 nuove simulazioni. Fase parallela conclusa con exit 0 in 40h17m01s, segmento seriale precedente escluso.
- T=13000 blocchi, B=5 secondi, analisi [3000,13000), 50000 secondi. QE-M128, indexed_v1, theta schedule nulla, JIT spento. Nessun azzeramento dello stato o del capitale al burn-in.
- Calibrazione: seed 610/611. Valutazione: seed 710/711/712, N=3. Winner e mean-matched congelate prima della valutazione. Il criterio originale resta max media H degli LP ordinari, con spareggio alla fee inferiore.
- H è il PnL hedged in token1: variazione della ricchezza meno variazione del benchmark nella finestra. Ordinary = active + passive; seed e JIT sono separati. La LVR residuale è un'identità contabile, non una misura indipendente delle perdite da arbitraggio.
- Dispersione: SD campionaria tra seed, ddof=1, non SEM o intervallo di confidenza. Per i contrasti la SD è quella delle differenze entro seed; MCSE separata.

### Cosa misura esattamente DEX share
Per ogni replica e finestra: S = somma delle esecuzioni smart DEX / (somma esecuzioni smart DEX + somma esecuzioni smart CEX). Denominatore zero implica null, non zero o epsilon. Le tabelle mediano i tre rapporti per seed, non calcolano il rapporto pooled tra seed e non mediano i rapporti delle bande.

È la cattura delle **esecuzioni smart contendibili**, non la quota di volume, di tutti gli arrivi, di tutti gli swap o dell'intero mercato. Noise, arbitraggio e ordini smart non eseguiti sono esclusi. Un'esecuzione smart DEX con input positivo conta una volta anche se attraversa più tick. La share è contesto di mercato replicato sulle righe delle coorti LP: non va sommata tra coorti. Riferimenti: `scripts/analysis/benchmark_fees.py:296-305,326-335`; `scripts/run.py:4858-4886`. Il campo rolling `smart_router_dex_share_mean` del runner è un altro estimatore e non viene usato qui.

## Valutazione fuori campione: quadro completo
Ordinary H in token1 e share in percentuale, entrambi media ± SD su tre seed. La fee mean-matched è stimata solo in calibrazione: non impone pari fee media effettiva in valutazione e non è ponderata per volume.


### Model1
| Policy | H, token1 | DEX share, % |
|---|---:|---:|
| static_1bps | -119.78 ± 5.10 | 30.55 ± 0.74 |
| static_5bps | +78.59 ± 3.47 | 15.20 ± 1.22 |
| static_10bps | +261.59 ± 12.32 | 9.41 ± 1.34 |
| static_15bps | +423.12 ± 16.78 | 6.44 ± 0.52 |
| static_30bps | +893.51 ± 47.31 | 3.69 ± 0.68 |
| static_100bps | +3013.88 ± 175.84 | 0.91 ± 0.30 |
| volatility_dex | -43.18 ± 15.92 | 29.50 ± 1.07 |
| volatility_cex | -18.58 ± 4.04 | 31.12 ± 1.07 |
| toxicity | +159.89 ± 8.49 | 30.62 ± 0.47 |
| matched_toxicity | +103.18 ± 2.04 | 14.15 ± 0.81 |
| matched_volatility_cex | -84.45 ± 5.63 | 26.17 ± 1.05 |
| matched_volatility_dex | -50.42 ± 1.90 | 23.03 ± 1.33 |

### Model0
| Policy | H, token1 | DEX share, % |
|---|---:|---:|
| static_1bps | +16.70 ± 1.54 | 23.08 ± 0.87 |
| static_5bps | +105.91 ± 5.43 | 16.07 ± 0.37 |
| static_10bps | +213.87 ± 12.43 | 12.48 ± 0.14 |
| static_15bps | +312.20 ± 6.07 | 10.49 ± 0.37 |
| static_30bps | +561.37 ± 22.45 | 7.36 ± 0.40 |
| static_100bps | +1603.32 ± 28.06 | 3.07 ± 0.07 |
| volatility_dex | +443.15 ± 12.61 | 18.41 ± 0.47 |
| volatility_cex | +32.44 ± 2.14 | 22.34 ± 0.36 |
| toxicity | +592.43 ± 14.34 | 20.11 ± 0.65 |
| matched_toxicity | +462.91 ± 15.90 | 8.42 ± 0.13 |
| matched_volatility_cex | +31.74 ± 1.42 | 21.61 ± 0.61 |
| matched_volatility_dex | +342.48 ± 12.01 | 10.13 ± 0.10 |

## Toxicity rispetto alla propria mean-matched
Differenze paired, non differenze delle SD marginali. La share è riportata in punti percentuali (pp).
| Modello | Δ H media ± SD, token1 | Δ share media ± SD, pp |
|---|---:|---:|
| Model1 | +56.70 ± 8.63 | +16.46 ± 0.50 |
| Model0 | +129.51 ± 14.83 | +11.69 ± 0.56 |

## Lettura economica congiunta
1. **100 bps è un benchmark PnL, non una raccomandazione economica.** In Model1 il massimo PnL si accompagna a 0.91% di share contro 30.55% della statica a 1 bps; in Model0 a 3.07% contro 23.08%. Il massimo è inoltre sul bordo della griglia: non identifica un optimum globale. Il fatto che il punto sia non dominato nelle medie non lo rende economicamente desiderabile.
2. **Toxicity è il compromesso più interessante tra le dinamiche testate in questo campione.** In Model1 ha H positivo e share vicina alla statica a 1 bps: il contrasto paired di share è +0.0656 ± 0.2870 pp, non una dimostrazione di equivalenza. In Model0 la share resta più bassa della statica a 1 bps di 2.9695 ± 0.3729 pp; il costo di partecipazione non scompare. Non definiamo arbitrariamente quanto calo sia accettabile.
3. **Il beneficio non si riduce al confronto con 100 bps.** Toxicity migliora entrambe le medie rispetto alla propria mean-matched nei due modelli. In Model1 migliora anche rispetto alla statica a 5 bps (ΔH +81.30 ± 6.02; Δshare +15.41 ± 0.79 pp); in Model0 rispetto alla statica a 30 bps (ΔH +31.05 ± 9.83; Δshare +12.75 ± 0.26 pp). Sono esempi descrittivi della griglia interamente riportata, non una nuova selezione o nuovi test confermativi. Tutti gli 84 contrasti H/share contro griglia e propria mean-matched sono conservati in `execution_A05_closure_v1/joint_policy_paired.csv`.
4. **Il risultato dipende dal controller e dall'informazione.** `volatility_dex` è DEX-observed; `volatility_cex` e `toxicity` sono oracle-assisted. La frontiera complessiva è descrittiva e non prova un vantaggio puro dell'adattività a parità di informazione. Alcuni vantaggi di H sulle mean-matched sono piccoli rispetto alla dispersione (Model1 DEX-volatility, Model0 CEX-volatility).

Il volume lordo DEX resta una diagnostica distinta dalla share. È valorizzato al CEX pre-swap, riguarda il pool intero e non è volume attribuito agli LP ordinari. A05 non identifica causalmente il ruolo della domanda captive e non misura welfare: è la questione da sottoporre separatamente ad A06.

## Quattro bande e coorti: diagnostiche completate
Bande predefinite [3000,5500), [5500,8000), [8000,10500), [10500,13000), tutte di 2500 blocchi/12500 secondi. Non sono quattro nuove repliche. H e fee-flow sono differenze degli endpoint a−1 e b−1; i tassi sono divisi per la durata fisica. La share è ricalcolata dai conteggi di ogni banda. La ricostruzione full-window coincide con le tabelle certificate e le quantità additive telescopano lungo le quattro bande.

- Model1/toxicity: la H ordinaria per secondo oscilla tra le bande; ultima meno prima −0.0005140 ± 0.0012680 token1/s. Le share medie di banda restano intorno al 30–31%. Nessuna prova di stazionarietà o equivalenza dichiarata.
- Model0/toxicity: H ordinaria per secondo passa da 0.012743 nella prima banda a 0.010016 nell'ultima; differenza paired −0.0027274 ± 0.0014283 token1/s. Il livello non viene quindi presentato come rendimento di equilibrio estrapolabile. La share media di banda passa da circa 19.97% a 20.65%.
- La ripartizione di H per toxicity mostra, in Model1, ordinary 159.89 = active 144.70 + passive 15.19; seed 26.88, all-LP 186.76. In Model0 ordinary/passive 592.43, seed 463.52 e all-LP 1055.95. Le medie, non le SD, sono additive. La quota di agenti non equivale alla quota di liquidità e queste identità non sono attribuzioni causali per classe di trader.
- Model0 non contiene active e JIT è spento: zeri contabili nelle coorti vuote non sono evidenza di performance. I rendimenti su capitale iniziale nullo restano null.

Sono disponibili 2160 righe finestra (1728 bande + 432 full), 6480 summary e 5184 contrasti temporali (adiacenti e ultimo−primo). I 144 contrasti con rendimento su capitale nullo mantengono mean/SD/MCSE null; non sono selezionati i soli casi completi. Le share DEX sono definite in tutte le righe osservate. Tutte le coorti active/passive/seed/JIT/ordinary/all_lp sono conservate.

## Evidenze e artefatti
Prefisso comune: `abm_results/scenarios/jedc_revision_A05_benchmarks/`.
- `long_13000_3000_parallel8_v1/`: bundle scientifico immutato, 108 run, 1296 righe replica, 1512 summary, 300 paired, due certificati finali.
- `execution_parallel8_20261031_v1/completed_parent_readback.json`: matrice/config complete, 432 hash raw, 15 fonti, envelope, receipt/coupling e ricalcolo freeze/summary/paired verificati. L'audit contabile completo già riuscito non è stato ripetuto per ogni grafico.
- **`closure_analysis_long_v2/` è l'output canonico di chiusura:** quattro CSV, 10 PNG + 10 HTML, quattro sorgenti consumer archiviati e manifest con 28 hash. Figure `joint_*`, `joint_zoom_*`, `curve_*`, `cohorts_*`, `share_bands_*`. Gli zoom cambiano solo il viewport, non la popolazione dei punti; i companion full-range restano presenti.
- `closure_analysis_long_v1/` è conservato come uscita precedente alla correzione grafica. Tutti e quattro i CSV v1/v2 sono identici bytewise. V2 corregge identificazione dei livelli statici, colori delle policy coerenti tra coorti, dicitura hedged PnL e visibilità delle SD con zoom.
- `execution_A05_closure_v1/`: readback indipendente di medie/SD/contrasti, confronto congiunto su tutta la griglia, riconciliazione review e chiusura. Il rapporto preliminare è preservato in `report_at_batch_completion.md` con l'hash registrato al completamento del batch.

Il consumer nuovo `scripts/analysis/close_fee_benchmarks.py` non cambia simulatori, parametri, seed o fit congelati. Su fixture brevi i suoi endpoint sono confrontati con l'API contabile completa; su ogni replica lunga la finestra intera coincide con l'originale. Sono passati 11 test mirati e la suite di 512 test (75.54s, exit 0) sul codice corrente. QA visiva v2 su joint full/zoom e coorti passata; hash e presenza di tutti i 20 file figura controllati. La generazione v2 è terminata con exit 0 in 57.13s, massimo RSS 471664 KiB, zero nuove traiettorie lunghe e zero nuovi replay contabili completi. Le fixture unit usano simulazioni minuscole, non nuovi esperimenti economici.

Review semantica DEX share `deleg_46864952` riconciliata. Review consumer `deleg_10eaa4e2` riferita a v1: PASS scoped su dati/finestre/hashgraph e 5184 contrasti, non QA visiva. Il passaggio a v2 conserva tutti i CSV ed è coperto dalle nuove regressioni grafiche e dalla QA parent; il consumer finale è archiviato con il proprio hash. Stato di riconciliazione conclusivo nella ricevuta di chiusura.

## Limiti, conclusione e seguito
Si chiude A05 nel perimetro richiesto: confronto lungo verificato, distinzione livello/adattività e valutazione congiunta PnL–share. Il massimo PnL di 100 bps non ne stabilisce la superiorità economica dato il sacrificio di partecipazione. Toxicity presenta un miglioramento congiunto sul proprio mean-matched, ma non domina tutte le statiche e non è provata una superiorità generale.

N=3 e un solo disegno di mercato non permettono claim universali, precisione garantita o stazionarietà. La deriva osservata resta un limite dichiarato, non una ragione per cercare un'altra finestra favorevole. I seed di valutazione sono ormai osservati: nuovo tuning richiederebbe una nuova separazione calibrazione/test. Nessuna soglia, orizzonte o griglia viene modificata per far cambiare il segno. A06 richiede un disegno/budget approvato prima dei run; il benchmark max-PnL resta un controllo, non una raccomandazione economica. Nessun manoscritto o asset storico modificato, nessun commit/push.

## Riproduzione del post-processing
Dalla root del repository, usando una destinazione nuova; il comando non riesegue le traiettorie e non rifitta le policy:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 /home/danielemdn/miniconda3/envs/main/bin/python -m scripts.analysis.close_fee_benchmarks --bundle abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1 --readback abm_results/scenarios/jedc_revision_A05_benchmarks/execution_parallel8_20261031_v1/completed_parent_readback.json --output abm_results/scenarios/jedc_revision_A05_benchmarks/closure_analysis_long_reproduce_v1

Il comando fallisce se l'output esiste o l'evidenza certificata è mutata. Per la riproduzione integrale, molto più costosa, vedere `docs/jedc_a05_parallel_execution.md` e il disegno YAML sopra. Gli hash dimostrano integrità, non autenticazione contro riscritture coordinate.
