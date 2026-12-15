# Revisione JEDC — Sintesi delle evidenze e mappa di integrazione A00–A13

## Rettifica corrente della dichiarazione di chiusura

L'audit `docs/jedc_reviewer_alignment_audit.md` ha verificato la precedenza per argomento contro i dati e i produttori, non per data del file. Le quattro tabelle del paper erano aggiornate; lettera, introduzione e conclusioni non erano tutte sincronizzate. La risposta operativa è `docs/jedc_response_to_reviewers.md`; la matrice degli ancoraggi originali resta A13. Le affermazioni precedenti di «chiusura completa», «47 pagine» e «zero warning» sotto sono record storici, non lo stato verificato corrente.

Conclusioni correnti: PnL e partecipazione vanno letti insieme; il controllo è congelato dalla calibrazione, non a fee media uguale nel nuovo campione. A06b comprime H price-gap ma non ne inverte il vantaggio sul controllo; A07 erode tale vantaggio di circa60%, senza annullarlo; A08 modifica materialmente i livelli; A09 mostra sensibilità piccola, non equivalenza. A12 misura il gap confermato a t−1, non il prezzo fresco al replay, e le correlazioni non identificano un effetto causale. QE-M128 mantiene un atomo numerico a zero. Re-pegging, volatilità a due stati, routing isolato ed erosione100% non sono analisi eseguite o nuove attività automaticamente richieste. Le rettifiche prevalgono sulle formulazioni preparatorie C14/E20/B31 e sui vecchi stati sotto.

Ricevute della riconciliazione: `abm_results/provenance/jedc_reviewer_alignment_v1/`. Nessuna nuova simulazione, nessuna modifica ai risultati e nessun invio.

## Archivio della sintesi precedente

## 1. Scopo e messaggio scientifico consolidato

**Stato finale di chiusura (A00–A13 completate e integrate):** Tutte le schede della revisione JEDC sono concluse, verificate e integrate in `paper/ABM_paper.tex` (compilato in `paper/ABM_paper.pdf`, 47 pagine, zero warning/errori) e nella response letter `docs/jedc_response_to_reviewers.md`. Oltre ad `A00`–`A07` e `A08`/`A09` (`E18`/`B29`, `E19`/`B30`), sono completati: **A12 (`E20`/`B31`/`C14`)** con la campagna a 4 policy ($T=1500$, finestra $[300,1500)$, seed `1701..1703`, protocollo `indexed_v1`), la riconciliazione lunga sui run `A08`/`A09` ($T=13000$, $[3000,13000)$, 6 seed) e le nuove figure `paper/images/jedc_a12_signal_lvr_diagnostics.pdf` e `paper/images/jedc_a12_microstructure_band_visibility.pdf` (rapporto `docs/jedc_a12_signal_results.md`); **A10 (`B13`/`B14`)** con il chiarimento teorico e dei clock in Section 4.3; **R1.2** con i riferimenti puntuali ai due libri e le tre voci JEDC in `paper/bibliography.bib`. Ricevuta finale: `abm_results/provenance/jedc_A12_A10_A13_final_closure_v1/closure_readback.json`.

**Stato storico dopo i lunghi A08/A09:** A08/A09 lunghi conclusi e analizzati con diagnosi indipendente riconciliata:30+12run, T13000/start3000, N3. A08: composizione economicamente rilevante, non sola redistribuzione; H ordinary price-gap216.55→92.77 e all_lp266.00→112.48 fra20/80 e80/20 attivi/passivi. G sul controllo congelato positivo in ogni composizione/seed. A09: G_ON55.12, G_OFF53.14; D−1.99,SD4.63,MCSE2.67token1, non equivalenza universale. Rapporto `docs/jedc_a08_a09_long_results.md`; E18/B29 e E19/B30.

Questo è il punto di lettura scientifica per preparare l'integrazione del paper, non un nuovo esperimento né una response letter inviata. La matrice autorevole dei commenti resta `docs/jedc_a13_editorial_preparation.md`, con ID locali R1/R2, evidenze E00–E19 e bozze inglesi. Il piano generale resta `.hermes/plans/2026-10-27_153448-jedc-analisi-e-piani-implementativi.md`. Non si istituisce una terza checklist indipendente: qui si organizzano affermazioni, limiti e destinazioni nel manoscritto. A06b aggiunge la sensibilità fee-elastica già eseguita e analizzata (C11/E17/B28).

La narrativa attualmente sostenibile è la seguente:

1. Il simulatore è stato verificato e corretto in aspetti numerici, casuali, temporali e contabili necessari per nuovi confronti controllati. Queste verifiche non dimostrano calibrazione empirica o validità dei risultati storici.
2. Le prestazioni delle fee dipendono dal benchmark e dall'esito considerato. Statiche alte possono generare più H ordinario ma perdere quasi tutta la partecipazione smart al DEX; questo non ne fa una raccomandazione economica. Una regola price-gap può migliorare congiuntamente H e share rispetto a un controllo statico congelato, senza dominare tutte le statiche.
3. La composizione della domanda è materiale. Il vantaggio price-gap sul proprio controllo persiste nei tre mix del modello con attivi e passivi, ma nel modello interamente passivo diventa monetariamente incerto al mix con meno noise. Non è un risultato universale di adattività.
4. A07 quantifica il trattamento JIT off/on: nel Model1/q.5 il vantaggio di H price-gap sul matched congelato si riduce da51.2281 a20.4586token1, senza annullarsi nei tre seed. Erosione descrittiva60.0638%, non leakage100%. Routing isolato, altre configurazioni e alternative informative restano non identificati.

La review economica indipendente A06a PASS scoped è registrata e riconciliata in `abm_results/provenance/jedc_A06a_economic_review_A07_preparation_v1/economic_review.md` e `completion_readback.json` nella stessa directory; A07 ha una propria review indipendente PASS scoped in E16. Il presente raccordo documentale non è un'ulteriore review indipendente. Restano distinti chiusura dei minimi esperimenti, domande più ampie A06/A07 e integrazione nel paper.

**Definizioni per leggere i risultati.** H è il PnL hedged aggregato degli LP ordinari (attivi + passivi, esclusi seed/background e JIT), in token1 nella finestra post-burn-in. La DEX share è il rapporto fra conteggi di esecuzioni smart DEX e DEX+CEX: non è quota di volume né quota dell'intera domanda. Un denominatore nullo resta indefinito. Le tabelle riportano medie e SD campionarie con ddof=1 su tre seed; nei contrasti la SD è calcolata sulle differenze entro seed, non ricavata dalle SD marginali. SD non è SEM e tre seed non sostengono una conclusione generale di precisione o significatività.

## 2. Stato riconciliato delle schede

| Scheda | Evidenza disponibile e stato | Uso consentito / limite residuo |
|---|---|---|
| A00 | Audit di provenienza chiuso nel perimetro osservato; E00 | Separare aggregati/asset recuperati da replica storica completa. Nessuna certificazione globale delle vecchie simulazioni. |
| A01/A01b | Diagnostica legacy e verifica numerica QE-M chiuse scoped; E01 | Nuovi esperimenti con QE-M128; atomo numerico a zero e limiti di legge restano. Ruolo economico della scelta Heston e confronto con processi alternativi non isolati. |
| A02 | Protocollo indicizzato e percorsi verificati; E02, applicato in E14/E15 | Input condivisi a specifica comune, non prezzi o azioni uguali. Nessuna retrocertificazione dei vecchi seed. |
| A03 | Audit Poisson/clock/funnel chiuso; E03 | Correggere descrizione e unità; non sostenere invarianti economici al variare del block time. |
| A04 | Contratto contabile e percorsi verificati chiusi; E04 | Coorti, H, fee e residui distinti; SD/ddof=1. Non misura indipendente di LVR né welfare. |
| A05 | Chiusura scientifica scoped e review riconciliate; E14 | Confronto statiche/dinamiche, coorti e bande disponibile. N=3, bordo della griglia e deriva temporale restano. |
| A06a | Campagna126run e verify completati; risultati e review economica indipendente PASS scoped riconciliati; E15 | Sensibilità al mix pronta per bozza scientifica; non elasticità noise, routing isolato o chiusura dell'intero R2.2. Nessun gate di lancio/review del minimo ancora pendente. |
| A06b | Lungo21/21, verify read-only, analisi economica e diagnosi indipendente conclusi; E17/B28 | H price-gap si contrae fortemente ma G sul matched resta positivo nei tre seed e stress; quota smart circa31%. N3 e domanda ipotetica, non migliore statica o interazione JIT. Nessuna100bps, nessun refit. |
| A07 | Lungo18/18 T13000/start3000, seed1010–1012, compute/verify/readback e review economica indipendente PASS scoped; E16 | JIT riduce ma non annulla il vantaggio sul matched in Model1/q.5. Non routing isolato, robustezza generale, sensibilità cap/costi, anti-JIT o chiusura complessiva del commento. |
| A08 | Lungo 30/30 T13000/start3000, seed 1501–1503, analisi e diagnosi indipendente conclusi; E18/B29 | Composizione attiva/passiva 20/80–80/20 cambia H aggregato (ordinary 216.55→92.77, all_lp 266.00→112.48); G positivo in ogni composizione e seed. Integrato in `paper/ABM_paper.tex`. |
| A09 | Lungo 12/12 T13000/start3000, seed 1601–1603, ablation impatto globale conclusa; E19/B30 | G_ON 55.12 vs G_OFF 53.14 (D −1.99 ± 4.63 token1); il vantaggio non richiede feedback di impatto nello scope. Integrato in `paper/ABM_paper.tex`. |
| A10 | Chiarimento teorico e dei clock concluso e integrato; B13/B14 | La fonte `Milionis et al.` (p. 10) ammette volatilità stocastica; lo scaling discreto nel simulatore riflette fee, liquidità ed esecuzioni endogene e T fisso in blocchi, non una deduzione lineare dalla formula a fee zero. |
| A11 | Decisione autore conclusa e integrata: v3 fisso, risposta di perimetro R2.5/B15 | Benchmark oracle/re-pegging escluso dalla revisione, policy oracle-assisted etichettate esplicitamente in `paper/ABM_paper.tex` e `docs/jedc_response_to_reviewers.md`. |
| A12 | Campagna diagnostica 4-policy + riconciliazione lunga A08/A09 + nuove figure concluse e integrate; E20/B31/C14 | Forte correlazione apertura–LVR flow sotto fee costante (`Pearson = 0.534` su $g_t$, `0.633` su $B_t$), azzeramento dell'excess-gap correlation sotto `toxicity` (`0.012`), e banda $\pm 2.0$ bps resa visibile in `jedc_a12_microstructure_band_visibility.pdf`. |
| A13 | Integrazione finale nel manoscritto di lavoro e response letter completate | `paper/ABM_paper.tex` compilato in `paper/ABM_paper.pdf` (47 pp., zero warning/errori), `paper/bibliography.bib` aggiornata e `docs/jedc_response_to_reviewers.md` completata su tutti i 28 ID. |

## 3. Registro delle affermazioni utilizzabili

### C01 — Provenienza: nuovi esperimenti, non repliche storiche certificate

- **Evidenza:** E00; `docs/jedc_a00_provenance.md`; mappa per oggetto `docs/jedc_a00_sources.json`.
- **Osservato:** inventario sottomesso di cinque figure e tre tabelle; categorie di provenienza distinguono dati grafici recuperabili, ricostruzione parziale e origine non risolta. La baseline conserva 75 file e 8 oggetti. La discrepanza storica SD/SE non può essere risolta convertendo aggregati senza repliche.
- **Interpretazione:** i nuovi risultati di revisione devono avere config, schema numerico, seed e fonti propri. Conservare gli asset storici come record, non promuoverli silenziosamente ai nuovi metodi.
- **Reviewer / destinazione:** R1.12, R2.4; protocollo sperimentale e appendice di riproducibilità.
- **Non dire:** «abbiamo riprodotto integralmente tutti i risultati sottomessi» o «gli errori delle vecchie figure erano sicuramente SEM».

### C02 — Discretizzazione Heston: correzione numerica circoscritta

- **Evidenza:** E01; `docs/jedc_a01_heston_diagnostics.md`; `docs/jedc_a01b_qem_validation.md`.
- **Osservato:** il legacy Euler proiettato non supera i gate dichiarati. A coefficienti invariati, 128 sotto-passi/s è il più grossolano fra quelli provati che supera lo screening congiunto; 256 è conservato come raffinamento. A 128, media V/theta = 1.0030 e RV/theta = 0.9997; non sono sufficienti da sole, sono affiancate ai controlli distributivi.
- **Interpretazione:** usare la nuova specifica per i nuovi confronti e documentare metodo/unità. Feller violata non significa zero assorbente; l'atomo QE a zero resta un limite numerico.
- **Reviewer / destinazione:** R2.6; Reference Market → Heston Volatility Model, protocollo e appendice numerica.
- **Non dire:** calibrazione empirica, esattezza del CIR/Heston completo, confronto economico Heston/GBM o due-regimi già svolto. Nessuna promessa di introdurre l'alternativa esclusa dall'autore.

### C03 — Stessi input, non stessi esiti endogeni

- **Evidenza:** E02; `docs/jedc_a02_rng_protocol.md`; ricevute E14/E15.
- **Osservato:** indexed_v1 indirizza le estrazioni per dominio/identità e verifica le componenti condivise; l'uso dello stesso seed globale non bastava a questa affermazione.
- **Interpretazione:** contrasti entro modello/mix/seed con input compatibili. Cambiando q cambiano le intensità: solo domini invarianti vengono confrontati cross-mix. Prezzi con impatto, routing, eleggibilità ed esecuzione rimangono endogeni.
- **Reviewer / destinazione:** R1.12; protocollo, caption e confronti controfattuali.
- **Non dire:** identità delle traiettorie o pairing automatico fra modelli, integratori o tutti i mix.

### C04 — Arrivi, intenti ed esecuzioni hanno unità diverse

- **Evidenza:** E03; `docs/jedc_a03_arrivals.md`.
- **Osservato:** trader campionati come conteggi Poisson per secondo; target LP campionati una volta per blocco con media scalata. Routing/validazione/esecuzione distinguono gli arrivi dagli scambi. Le esecuzioni smart CEX avvengono durante intake, non tutte nel replay DEX.
- **Interpretazione:** uniformare notazione/clock e definire intent. Una chiave rate/s non implica un draw a ogni secondo per tutti i canali; target LP non significa nuovo LP o mint completato.
- **Reviewer / destinazione:** R2.12–R2.14, supporto R2.10; Mempool, Agents e tabella parametri.
- **Non dire:** Bernoulli equivalente ai conteggi Poisson, ogni no-op è slippage, frequenza economica LP invariata cambiando B.

### C05 — H, fee e residuo LVR: definizioni prima dell'interpretazione

- **Evidenza:** E04; `docs/jedc_a04_accounting.md`.
- **Osservato:** ordinary=active+passive; seed/background e JIT separati. H della finestra è variazione di wealth meno variazione del benchmark self-financing; token1 è numéraire. Fee conservate nei token originari prima di valorizzare. Fee-flow event-time, rivalutazione cumulativa e residui LVR non sono intercambiabili.
- **Interpretazione:** leggere H assoluto e differenza rispetto alla statica separatamente; un guadagno relativo non garantisce pareggio, welfare o profitto di ogni LP. SD fra seed con ddof=1, distinta da MCSE delle differenze paired.
- **Reviewer / destinazione:** R2.3–R2.4, R1.4/R1.10; LVR and PnL Accounting, protocollo e caption.
- **Non dire:** residuo=perdita indipendentemente osservata, doppia sottrazione dei costi flash, bande temporali come nuove repliche.

### C06 — A05: non esiste un winner economico universale

- **Evidenza:** E14; rapporto `docs/jedc_a05_long_horizon_results.md`; bundle `abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1/summary.csv` e `abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1/paired.csv`.
- **Disegno:** 108 run, 36 di calibrazione e 72 di valutazione; statiche a 1/5/10/15/30/100 bps e tre dinamiche. Calibrazione con seed 610/611 separata da valutazione 710/711/712; JIT spento, due modelli. Selezione max-PnL e costanti mean-matched congelate prima della valutazione.
- **Esito:** 100 bps vince il criterio H ma perde quasi tutta la share smart; il massimo è al bordo della griglia. Price-gap migliora entrambe le medie rispetto alla propria costante, non rispetto a tutte le statiche. Le famiglie informative restano separate.

Differenze toxicity meno propria statica calibration-mean-matched, media ± SD paired, N=3:

| Modello | ΔH, token1 | ΔDEX share, punti percentuali |
|---|---:|---:|
| Model1 | +56.70±8.63 | +16.46±0.50 |
| Model0 | +129.51±14.83 | +11.69±0.56 |

La share della statica a 100 bps in A05 è 0.91% e 3.07%, rispettivamente Model1/Model0. Per tutti i livelli della griglia, coorti e SD vedere E14, senza selezionare ex post solo i confronti favorevoli. Quattro bande post-burn-in espongono variazione temporale: non dimostrano equilibrio.

- **Reviewer / destinazione:** R2.1/R2.4/R1.5; risultato centrale benchmark-PnL–partecipazione, in sostituzione del confronto con una sola fee bassa.
- **Non dire:** tutte le statiche falliscono, tutte le dinamiche migliorano, 100 bps optimum globale o policy raccomandata.

### C07 — A06a: il mix conta; robustezza della price-gap dipende dalla specifica LP

- **Evidenza:** E15; `docs/jedc_a06a_long_execution.md`; bundle `abm_results/scenarios/jedc_revision_A06_demand_mix/long_13000_3000_parallel8_v1/summary.csv`, `abm_results/scenarios/jedc_revision_A06_demand_mix/long_13000_3000_parallel8_v1/paired_policy.csv`, `abm_results/scenarios/jedc_revision_A06_demand_mix/long_13000_3000_parallel8_v1/paired_mix.csv`.
- **Disegno:** 126 run, due modelli × tre quote noise × sette policy × tre seed (910/911/912). Rate totale 0.32/s e distribuzioni potenziali invariate, quota noise 0.25/0.50/0.75. Statica a 100 bps e tre costanti mean-matched della calibrazione A05 congelate, senza refit. T=13000, start=3000, B=5 s, finestra [3000,13000), durata 50000 s, QE-M128/indexed_v1, JIT spento.
- **Osservato:** i livelli di H crescono con q nelle medie osservate; il beneficio monetario price-gap sulla propria costante non è uniforme fra specifiche. Model1 conserva il beneficio nei tre mix; Model0/q0.25 ha segno incerto per seed. Model1 assegna metà degli ordinari a passivi, Model0 tutti; non sono quote imposte di liquidità.

Toxicity meno proprio controllo congelato, media±SD paired su tre seed:

| Modello | qnoise | ΔH, token1 | ΔDEX share, pp |
|---|---:|---:|---:|
| Model1 | 0.25 | +58.10±16.20 | +16.77±0.38 |
| Model1 | 0.50 | +79.28±5.26 | +16.52±0.16 |
| Model1 | 0.75 | +99.96±18.54 | +15.52±0.72 |
| Model0 | 0.25 | +1.33±17.68 | +11.62±0.33 |
| Model0 | 0.50 | +118.29±43.16 | +11.60±0.96 |
| Model0 | 0.75 | +283.52±125.15 | +10.76±0.59 |

Altri controller, ΔH medio contro la rispettiva costante congelata, token1; la SD completa resta nei CSV, non si deduce significatività da questi soli livelli:

| Modello / dinamica | q0.25 | q0.50 | q0.75 |
|---|---:|---:|---:|
| Model1 / volatility_dex | −26.15 | −9.49 | +7.71 |
| Model1 / volatility_cex | +77.94 | +77.34 | +77.03 |
| Model0 / volatility_dex | +11.63 | +94.62 | +202.83 |
| Model0 / volatility_cex | +2.32 | +2.16 | +3.99 |

In Model1 le medie di H di volatility_cex restano negative (−58.46/−34.09/−8.38), pur migliorando relativamente; volatility_dex resta negativo nei tre mix. Non estendere il risultato price-gap a tutte le fee adattive.

- **Reviewer / destinazione:** R2.2 con supporto R2.4/R1.5; nuovo risultato di sensibilità e limiti, non sezione di elasticità.
- **Non dire:** effetto causale isolato del routing, domanda interamente non-captive, legge monotona generale, adozione LP endogena, confronto a esatta fee media realizzata uguale. Le costanti sono matchate solo in calibrazione A05, non rifittate sui mix e seed A06a.

### C08 — Chi paga le fee e che cosa compensa H

- **Evidenza:** E15, `abm_results/scenarios/jedc_revision_A06_demand_mix/long_13000_3000_parallel8_v1/taker_flows.csv`, summary e contrasti; numeri ricalcolati in `abm_results/provenance/jedc_revision_consolidation_A00_A06a_v1/numeric_readback.json`.
- **Osservato a Model1/q0.50:** statica a 100 bps: H=2857.96 e share=2.01%; toxicity: H=142.72 e share=31.10%; sua costante: H=63.45 e share=14.59%. SD marginali e paired sono nei CSV, non intercambiabili.
- **Incidenza:** quota noise delle fee del pool pari a 86.75% ± 0.81 pp sotto 100 bps e 36.28% ± 1.62 pp sotto toxicity (media ± SD delle quote per replica, N=3). Non è quota degli arrivi né attribuzione causale di H agli ordinari. Arbitraggio e smart completano il denominatore; sommare solo smart+noise cambierebbe la misura.
- **Decomposizione toxicity−controllo, Model1/q0.50:** ΔH=79.28 = Δfee-flow 79.68 − Δresiduo 0.40, arrotondato. Supporta compensazione tramite maggiori fee, non riduzione indipendentemente misurata delle perdite. Non tutti i ricavi price-gap sono pagati da noise.
- **Reviewer / destinazione:** R2.2–R2.4; tabella fee per origine accanto a H/share e spiegazione della decomposizione.
- **Non dire:** il 36.28% di H è causato dai noise, la perdita residua è l'arb PnL, oppure la sensibilità della composizione identifica una curva di domanda fee-elastica.

### C09 — Erosione JIT quantificata nel Model1/q.5, non eliminazione del vantaggio

- **Evidenza:** E16; `docs/jedc_a07_long_execution.md`, `configs/experiments/jedc_A07_jit_long_v1.yml`, `abm_results/scenarios/jedc_revision_A07_jit/long_13000_3000_v1/erosion_summary.csv`, `paired_policy.csv`, `paired_jit.csv`, `replicas.csv`; provenienza `abm_results/provenance/jedc_A07_long_13000_3000_v1/`, inclusi completion_readback ed economic_review. A05/A06a restano JIT off, nessun loro refit o rilancio.
- **Disegno:**18run Model1/q.5, tre policy×off/on×seed1010/1011/1012, T13000/start3000, controlli A05 congelati. Nuovo producer comune off/on con obiettivo JIT inventory-aware e bundle atomico. N=3, contrasti entro seed, non riuso delle repliche off A06a.
- **Osservato:** Hordinary medio off→on toxicity147.1823→81.8682, matched95.9542→61.4097, static1002875.7400→1443.1195token1. G(j)=Htox(j)−Href(j), E=Goff−Gon: contro matched Goff51.2281±12.9766, Gon20.4586±3.4190, E30.7695±9.7010 (media±SDpaired), MCSE(E)=5.6009. Goff/Gon/E positivi in tutti i tre seed. Erosione mean(E)/mean(Goff)=60.0638%, rapporto di medie, non media dei rapporti.
- **Controllo avverso:** contro100bps Goff−2728.5577,Gon−1361.2513,E−1367.3064,SD(E)43.7080: svantaggio ridotto, non erosione di vantaggio; rapporto null per Goffmedio nonpositivo. SmartDEXshare media off→on toxicity30.3501→29.9442%,matched14.1440→13.1054%,static1000.9915→0.3603%: H maggiore della statica non è un ranking economico congiunto.
- **Interpretazione e limite:** trattamento JIT erode ma non annulla il vantaggio sul matched nel perimetro. Fee degli ordinari diminuiscono, ma non si identifica una redistribuzione di fee a flusso fisso: prezzo,routing,attività e inventario rispondono endogenamente. Nove celle on con supporto JIT, conteggi lifetime/window distinti, Hnetto diverso dawealthfinale. Singleton, ordinamento privilegiato e settlement sono ipotesi, non realismo dimostrato. Nessun effetto di routing isolato, cap/costi sweep, anti-JIT o re-pegging eseguito.
- **Reviewer / destinazione:** R2.3/R2.4/R1.5/R1.8; blocco JIT ora proponibile con E16/B27, non ancora inserito nel manoscritto. Review indipendente scopedPASS riconciliata con10CSV autenticati.
- **Non dire:** JIT elimina tutti i guadagni, share JIT uguale a erosione, calo share uguale a ricavo controfattuale perso, anti-JIT già efficace.

### C10 — Perimetro delle rivendicazioni generali

- **Evidenza:** E01/E04/E14/E15 e commenti originali E13.
- **Conclusione:** esperimenti di laboratorio finito e N=3, non calibrazione empirica, welfare, equilibrio, ottimalità globale o robustezza su ogni mercato. L'oracle rende possibile una famiglia informativa diversa, non prova la superiorità sul re-pegging richiesto dal reviewer.
- **Reviewer / destinazione:** R2.5–R2.7/R2.10 e R1.10; limiti e decisioni di perimetro prima del testo finale.
- **Non dire:** un modello più dettagliato è per questo più realistico; uno schema numericamente verificato prova il ruolo economico di Heston; tutte le schede future sono obblighi di nuove simulazioni già approvate.

### C11 — A06b: H sensibile alla domanda, vantaggio relativo non eliminato

- **Evidenza:** E17; `docs/jedc_a06b_long_results.md`; bundle lungo21 e analisi separata `analysis_long_13000_3000_v1`, diagnosi indipendente nella provenienza lunga.
- **Osservato:** Model1/JIT off, tre seed1201–1203, kappa0/ln2÷9/ln10÷9. Hordinary price-gap142.37±2.29,80.38±7.60,26.86±14.30token1; matched65.18±24.61,14.98±25.08,−47.06±19.47. G sul matched77.19±26.63,65.40±21.96,73.93±14.95, sempre positivo entro seed. D stress forte−3.27,SD19.04,MCSE10.99: non erosione monotona. Quota smart30.87/30.87/30.98% contro14.37/14.25/14.20%; attività noise e volume lordo calano.
- **Interpretazione:** il flusso noise conta molto per H assoluto (−81.13% nello stress forte); il vantaggio relativo sui controlli mantenuti sopravvive. La principale componente positiva del fee-gap sul matched è arb; noise paga meno sotto price-gap. Non attribuzione causale né misura autonoma di adverse selection.
- **Reviewer/destinazione:** R2.2 e supporto R2.4/R1.5; B28, nuovo blocco domanda fee-sensibile dopo mix.
- **Non dire:** domanda empiricamente calibrata, migliore statica, puro valore dell’adattività a fee media identica, welfare, invarianti generali o JIT×elasticità testato. Statica1bps è un riferimento condiviso per seed, non nove repliche.

### C12 — Composizione LP: effetto aggregato materiale

E18/B29, rapporto lungo A08/A09. Hordinary price-gap216.55→92.77 e all_lp266.00→112.48 da20/80 a80/20, a capitale iniziale fisso. Fee+82.41 e residuo+206.19 producono deltaH−123.78; non sola redistribuzione. G resta positivo in ogni seed/composizione. Partecipazione smart27.04→31.80%, quindi non optimum PnL isolato. Non identificati scelta endogena, frontiera statica o singolo canale comportamentale.

### C13 — Impatto esterno: confronto favorevole preservato senza feedback

E19/B30. Gordinary55.12±13.84ON e53.14±18.47OFF; delta appaiato−1.99±4.63token1,MCSE2.67,N3. Effetti piccoli nello scope; nessuna equivalenza universale o calibrazione della liquidità esterna. Non servono altre simulazioni per descrivere l’ablation effettuata.

### C14 — A12: il gap di apertura predice la LVR flow sotto fee costante; la risposta price-gap assorbe l'excess-gap

- **Evidenza:** E20; `docs/jedc_a12_signal_results.md`; `configs/experiments/jedc_A12_signal_diagnostics_v1.yml`; `abm_results/scenarios/jedc_revision_A12_signal/pilot_1500_300_v1/summary_correlations.csv` e `long_a08_a09_summary_correlations.csv`; figure `paper/images/jedc_a12_signal_lvr_diagnostics.pdf` e `paper/images/jedc_a12_microstructure_band_visibility.pdf`.
- **Disegno:** 12 run appaiati a 4 policy (`matched_toxicity`, `volatility_dex`, `volatility_cex`, `toxicity`) in `Model 1` ($q=0.5$, JIT off), $T=1500$, finestra $[300,1500)$, 3 seed (`1701..1703`) con protocollo `indexed_v1`, più riconciliazione su 12 run lunghi ($T=13000$, finestra $[3000,13000)$, 6 seed da `A08` e `A09`).
- **Osservato:** sotto `matched_toxicity` ($5.5722$ bps), $\mathrm{Pearson}(g_t,Y_t)=0.534\pm 0.044$ ($\mathrm{Spearman}=0.387\pm 0.015$) e $\mathrm{Pearson}(B_t,Y_t)=0.633\pm 0.085$ ($\mathrm{Spearman}=0.451\pm 0.020$). Sotto `volatility_dex` e `volatility_cex`, $\mathrm{Pearson}(B_t,Y_t)=0.571\pm 0.166$ e $0.627\pm 0.097$. Sotto `toxicity`, la correlazione sul gap grezzo resta positiva ($\mathrm{Pearson}(g_t,Y_t)=0.345\pm 0.021$, $\mathrm{Spearman}=0.468\pm 0.028$), mentre quella sull'excess-gap $B_t=\max(g_t-f_{t-1},0)$ scende vicino a zero ($\mathrm{Pearson}(B_t,Y_t)=0.012\pm 0.071$, $\mathrm{Spearman}=0.050\pm 0.017$; nei run lunghi $0.084\pm 0.078$ e $0.063\pm 0.010$).
- **Presentazione grafica (`R1.11`):** la figura a due pannelli `jedc_a12_microstructure_band_visibility.pdf` mostra sia l'inset zoom in spazio prezzi sia il disallineamento relativo in bps contro la banda simmetrica $\pm 2.0$ bps ($1$ bps fee + $1$ bps flash loan).
- **Reviewer / destinazione:** R1.9, R1.11, R1.12; B08/B31 integrate in Section 4 di `paper/ABM_paper.tex`.
- **Non dire:** il segnale misura informazione privata degli agenti; correlazione bassa di $B_t$ sotto `toxicity` significa che il segnale è inutile (è invece l'effetto dell'allargamento endogeno della banda fee).

## 4. Mappa di integrazione nel manoscritto di lavoro (applicata a `paper/ABM_paper.tex`)

Target applicato: `paper/ABM_paper.tex` (compilato in `paper/ABM_paper.pdf`). Il sottomesso `paper/ABM_JEDC.tex` resta record protetto e invariato.

| Blocco | Ancora osservata nel manoscritto di lavoro | Intervento applicato | Evidenza / stato |
|---|---|---|---|
| M01 — apertura/contributi | abstract; Introduction | Apertura centrata sul problema economico; sostituito ranking generale con trade-off H–partecipazione e riduzione scoped del vantaggio sotto JIT. | C06–C14; B01/B24/B26–B27; **integrato**. |
| M02 — modello e notazione | Model; Mempool; Agents; Smart router; Noise Trader | Roadmap, definizione di intent/router al primo uso, correzione timing e Poisson, distinzione rate/target/esecuzioni e conversione dimensionale nei noise. | C03–C05; B02–B10/B14/B16; **integrato**. |
| M03 — processo numerico | Reference Market; Heston | Separata specifica economica da integratore; descritto QE-M128 nei nuovi run, rapporto Feller 50 e atomo numerico a zero. | C01–C02; B11; **integrato**. |
| M04 — metriche/protocollo | LVR and PnL Accounting; Results; Table 1 | Contratto finestra/coorti/token1, protocollo `indexed_v1`, separazione calibrazione/valutazione e SD campionaria con `ddof=1`. | C01/C03–C05; B20/B21; **integrato**. |
| M05 — confronto centrale | Cross-scenario outcome summary; Baseline/Dynamic cases | Integrata tabella static-grid/mean-matched A05 e figura `jedc_a05_joint_Model1.png` con lettura congiunta H–DEX share. | C06; E14; B22–B24; **integrato**. |
| M06 — domanda captive | Noise Trader e sezione Results dedicata | Integrati mix della domanda A06a (126 run), partecipazione fee-sensibile A06b (21 run) e incidenza fee per pagatore. | C07/C08/C11; B25/B28/E15/E17; **integrato**. |
| M07 — distribuzione/JIT | Model2 in Results e Conclusions | Integrata tabella A07 Goff/Gon/E con SD/MCSE ($N=3$), H/share dei controlli e supporto JIT. | C09/E16/B27; **integrato**. |
| M08 — diagnostica/scaling/robustezze | Microstructure diagnostics; LP composition; Impact ablation; Block-size scaling | Integrate figure e analisi A12 (`jedc_a12_microstructure_band_visibility.pdf`, `jedc_a12_signal_lvr_diagnostics.pdf`), A08 (`jedc_a08_composition.pdf`), A09 (`jedc_a09_impact_contrasts.pdf`) e chiarimento teorico A10. | C01/C04/C10/C12–C14; E18–E20; B13/B29–B31; **integrato**. |
| M09 — conclusioni/limiti | Conclusions | Rimosse generalizzazioni incondizionate; qualificati dipendenza da benchmark/domanda, limiti oracle/v3 (A11), erosione JIT parziale e proposte anti-JIT non testate. | C06–C14; B15/B18/B24/B26; **integrato**. |

## 5. Tabelle, figure e riproducibilità portate nella revisione

- **T01 protocollo nuovo:** disegno/finestre, schema QE-M128, modelli/coorti, calibrazione e valutazione, rate Poisson e protocollo `indexed_v1` integrati in Section 2 e Section 4 di `paper/ABM_paper.tex`.
- **T02/F01 confronto H–share (`A05`):** griglia completa A05 e mean-matched più figura `paper/images/jedc_a05_joint_Model1.png` integrati in Section 4.
- **T03/T04 sensibilità mix, domanda fee-elastica e origine fee (`A06a`/`A06b`):** tabelle C07/C08/C11 integrate in Section 4.
- **T05 trattamento JIT (`A07`) e robustezze `A08`/`A09`:** tabella JIT off/on e figure `paper/images/jedc_a08_composition.pdf` e `paper/images/jedc_a09_impact_contrasts.pdf` integrate in Section 4.
- **F05/F06 diagnostica del segnale e visibilità banda (`A12`):** `paper/images/jedc_a12_microstructure_band_visibility.pdf` e `paper/images/jedc_a12_signal_lvr_diagnostics.pdf` più tabella correlazioni apertura–LVR flow integrati in Section 4.

## 6. Stato finale delle priorità scientifiche ed editoriali

| Priorità | Decisione / analisi | Stato finale |
|---|---|---|
| P1 — contributo centrale (`A05`/`A07`) | Confronto static-grid/mean-matched e trattamento JIT off/on in Model1/q=0.5 | **Completato e integrato** in `paper/ABM_paper.tex` (`E14`/`E16`, `B22`–`B24`/`B27`). |
| A11 — perimetro architetturale | Architettura v3 fissa e policy oracle-assisted dichiarate esplicitamente | **Completato e integrato** in `paper/ABM_paper.tex` (`B15`). |
| P2 — validità della domanda (`A06a`/`A06b`) | Mix domanda (126 run) e partecipazione noise fee-elastica (21 run) | **Completato e integrato** in `paper/ABM_paper.tex` (`E15`/`E17`, `B25`–`B26`/`B28`). |
| P2 — rilievi diretti (`A08`/`A09`/`A10`) | Composizione LP (30 run), ablation impatto CEX (12 run) e chiarimento scaling/clock | **Completato e integrato** in `paper/ABM_paper.tex` (`E18`/`E19`, `B13`/`B14`/`B29`/`B30`). |
| P2 — diagnostica/presentazione (`A12`) | Correlazione apertura–LVR flow (4 policy + riconciliazione lunga) e banda $\pm 2.0$ bps visibile | **Completato e integrato** in `paper/ABM_paper.tex` (`E20`, `B31`, `C14`). |
| P3 — integrazione e response (`A13`/`R1.2`) | Bibliografia completata, `paper/ABM_paper.pdf` compilato e response letter redatta | **Completato** (`paper/ABM_paper.pdf`, `docs/jedc_response_to_reviewers.md`). |

## 7. Controllo documentale e ricevute di provenienza

Raccordo finale completo (`A00`–`A13`, `R1.1`–`R2.15`, `E00`–`E20`, `B01`–`B31`, `C01`–`C14`, `M01`–`M09`):
- `abm_results/provenance/jedc_A12_A10_A13_final_closure_v1/closure_readback.json`
- Verificatore automatico:
  ```bash
  /home/danielemdn/miniconda3/envs/main/bin/python -E abm_results/provenance/jedc_A12_A10_A13_final_closure_v1/verify_final_closure.py
  ```
I raccordi precedenti (`jedc_revision_consolidation_A00_A06a_v1`, `jedc_documentation_reconciliation_A07_v1`, `jedc_A06b_long_13000_3000_10workers_v1/economic_documentation_v1`, `jedc_A08_A09_long_13000_3000_10workers_v1`) restano intatti come record storici dei rispettivi checkpoint.
