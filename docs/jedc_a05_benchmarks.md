# A05 — Avvio del confronto con le fee statiche

## Stato
Aggiornamento conclusivo: A05 è chiusa nel perimetro lungo 13000/3000 con lettura congiunta PnL–DEX share; vedi `docs/jedc_a05_long_horizon_results.md` e `execution_A05_closure_v1/closure.json`. Questo documento conserva il pilot corto e le sue osservazioni storiche, non una scheda ancora da eseguire. La selezione max-PnL resta immutata, ma non equivale a superiorità economica se sacrifica fortemente la share.

**Pilot A05 chiuso nel perimetro verificato; scheda A05 ancora aperta alla valutazione economica definitiva.** Bundle `pilot_final_v2/` completato e riletto dal parent:108run,1296righe replica,1512summary e300paired, exit0 in4m30.74s,RSS178792KiB. Nessuna superiorità generale rivendicata. Discovery, review statistica e follow-up `deleg_c5328bb2` riconciliati con PASS circoscritti; tre P2 di provenienza riprodotti/corretti. Chiusura integrata in `execution_final_v2/pilot_closure.json`, non dedotta dal solo esito dei reviewer. Il bundle iniziale resta conservato, non selezionato come finale.

## Decisioni approvate dall'utente
- Studiare entrambe le famiglie, mantenendole separate: volatility_dex usa informazione DEX; volatility_cex/toxicity sono oracle-assisted. Nessun nuovo AMM oracle. Questo non risolve l'obiezione sul benchmark di re-pegging di A11b e non equipara le famiglie informative.
- Pilot con griglia statica1/5/10/15/30/100bps e selezione max media H ordinari nella finestra di analisi. Volume/routing sono diagnostiche dichiarate, non vincoli aggiunti ex post.
- Nessuna promozione del pilot a valutazione economica definitiva.

## Disegno operativo
Base economica Section4, non stress contabile A04; nuovo scenario `configs/scenarios/jedc_revision_A05_benchmark_pilot.yml`. Model1 due coorti e Model0 controllo, JIT disabilitato. QE-M128 e indexed_v1 opt-in, motore invariato.

40blocchi da5s; analisi[8,40). Calibrazione110/111 e valutazione210/211/212. Per modello:6statiche e3dinamiche in calibrazione; valutazione dell'intera griglia, delle3dinamiche e delle3statiche mean-matched.108run previsti complessivi. Orizzonte corto e poche repliche servono a integrità/costo e diagnostica, non inferenza definitiva.

La media della schedule è temporale sui blocchi di durata uguale della finestra, poi equiponderata sui seed calibrazione. Non usa volumi o traiettorie di valutazione. `benchmarks_frozen.json` viene scritto prima di qualsiasi run di valutazione. In caso di parità dell'obiettivo sulla griglia si sceglie la fee minore. Le statiche impostano f0=f_min=f_max; si verifica costanza in entrambe le direzioni e nei testimoni degli swap effettivi.

## Implementazione e riuso
`scripts/analysis/benchmark_fees.py` orchestra lo stesso `simulate`, il loader, il ledger A04 e i suoi controlli di popolazione/config/native. Non duplica pool/agent. Il runner generico di design ha statistiche rate/skip e cleanup incompatibili con questo contratto; rimane invariato.

Checkpoint per run con parametri effettivi, native, ledger e receipt RNG; manifest iniziale e sorgenti congelati prima dei run. `--resume` riusa solo checkpoint integri con configurazione e produttori coincidenti; tentativi incompleti restano conservati. Verifier ricalcola selezione/media da calibration e tabelle da evidenze; non risimula. Receipt shared-domain per seed/modello confrontati fra policy; non certificano replay indipendente o autenticazione.

Tabelle: `replicas.csv` (lifetime e analysis_window, tutte le coorti A04), `summary.csv` (media e SD ddof1), `paired.csv` (differenze per dinamica vsstatica selezionata e mean-matched, SD distinta da MCSE). `gross_input_value_y` e routing sono contesto dell'intero run nella finestra indicata, ripetuti nelle righe coorte, non volumi maker attribuiti alla coorte. Routing è DEX/(DEX+CEX) sui conteggi eseguiti smart nella finestra, n/a se zero, non media dei rapporti rolling. La media fra repliche del routing è esplicitamente media di tali rapporti, non un rapporto pooled. Se un rapporto paired è indefinito non si fa selezione complete-case: media/SD/MCSE non disponibili e copertura salvata. Il bundle finale include routing nei confronti paired (300righe attese, contro240del primo pilot). LVR resta residua con la convenzione A04.

## Verifiche prima del pilot
Test-first: import modulo assente RED, poi helper e smoke reale GREEN. Due corruzioni aggiuntive RED/GREEN coprono omissione di un hash richiesto e default booleano che Python equipara a zero numerico.23test A05 passati; suite completa439passed in27.46s, log sotto execution iniziale. Ruff nuovi file e diff-check superati.

## Evidenze e riproduzione
Root: `abm_results/scenarios/jedc_revision_A05_benchmarks/pilot_initial_20261029/`; risorse/log in `execution_initial_20261029/`. Non sovrascrivere le root esistenti.

Root finale selezionata `pilot_final_v2/`, log/risorse/test e chiusura in `execution_final_v2/`. Grafici diagnostici separati tramite `scripts.analysis.plot_fee_benchmarks`: solo dati evaluation, curva statica completa, controller DEX/oracle etichettati, statiche mean-matched distinte, barre SD campionaria. X è media temporale delle fee nella valutazione, non target congelato in calibrazione. Non promuovere questi grafici al manoscritto.

    python -m scripts.analysis.benchmark_fees --config configs/experiments/jedc_A05_benchmark_pilot.yml --output abm_results/scenarios/jedc_revision_A05_benchmarks/NEW_pilot
    python -m scripts.analysis.benchmark_fees --config configs/experiments/jedc_A05_benchmark_pilot.yml --output abm_results/scenarios/jedc_revision_A05_benchmarks/NEW_pilot --resume
    python -m scripts.analysis.benchmark_fees --config configs/experiments/jedc_A05_benchmark_pilot.yml --output abm_results/scenarios/jedc_revision_A05_benchmarks/NEW_pilot --verify

Verifica del bundle conservato senza risimulare e generazione di nuove figure (output nuovo):

    python -m scripts.analysis.benchmark_fees --config configs/experiments/jedc_A05_benchmark_pilot.yml --output abm_results/scenarios/jedc_revision_A05_benchmarks/pilot_final_v2 --verify
    python -m scripts.analysis.plot_fee_benchmarks --bundle abm_results/scenarios/jedc_revision_A05_benchmarks/pilot_final_v2 --output abm_results/scenarios/jedc_revision_A05_benchmarks/NEW_figures

Al termine: riconciliare discovery/review, rileggere artefatti e fonti correnti, controllare curva statica/supporto/scala e costo, poi proporre disegno della valutazione definitiva. Il migliore della griglia non è optimum globale; vincere contro una mean-matched statica non dimostra superiorità su tutte le statiche. Manoscritti e risultati precedenti restano intatti.

## Riconciliazione discovery e checkpoint iniziale
- Confermata la dipendenza decisionale: volatility_dex usa rendimenti DEX, pur passando da codice che calcola anche diagnostiche CEX; non significa che l'intero ABM sia on-chain-only. Volatility_cex usa rendimenti esterni, toxicity il gap contemporaneo corretto per fee ereditata. La scelta dell'utente resta entrambe le famiglie separate, non l'adozione automatica di un nuovo benchmark oracle.
- Fee aggiornata all'apertura e serie registrata a chiusura senza shift; nel disegno simmetrico si verificano anche le direzioni e tutti gli swap. Linear_asymmetric esclusa perché il midpoint non è una fee input effettiva.
- Il motore statico usa direttamente f0 e non clampa ai limiti dinamici: f_min=f_max della nostra configurazione è ridondante e dichiarativo, non il meccanismo che assicura costanza; questa è verificata sul vero output. Nessuna modifica del motore.
- Confermato il riuso minimo: orchestrazione separata di simulate/loader/ledger, seriale bounded e senza cleanup. Nessuna ricostruzione delle finestre dai vecchi incrementi o dalle medie rolling routing. Receipt accoppiate solo entro modello/seed; mai estese automaticamente fra Model0 e Model1.
- Dopo il pilot, test RED ha trovato che i campi di contesto routing/volume/mediafee della finestra erano ripetuti anche nelle righe lifetime. Corretto il builder per usare gli endpoint di ogni riga;24test focalizzati GREEN. H/fee/LVR del ledger, fit e metriche analysis_window non cambiano. Il bundle iniziale non viene riscritto; occorre un bundle nuovo con sorgenti aggiornati prima della certificazione.
- Il freeze calibrazione ha selezionato100bps, estremo superiore della griglia, per entrambi i modelli. Questo richiede di riportare il bordo e il compromesso con routing/volume, non di chiamarlo optimum. Lettura iniziale: guadagni relativi contro mean-matched e confronto contro la statica selezionata non coincidono; nessun esito favorevole alle dinamiche è imposto o inferito dai test. Valori economici da confermare nel bundle finale dopo review.

## Review del driver e fix
Review `deleg_3036ccc5`: statistica/orchestratore PASS circoscritto,23test, smoke indipendente16run e80confronti strumentati su pairing/filtri. Reviewer provenienza ha riprodotto tre P2: receipt priva di market (None==None) o con orizzonte errato ancora accettata; sorgente pool eliminabile anche dal manifest; piani/design mancanti o incompatibili non controllati. Il parent ha ricostruito i probe dai sorgenti temporanei del reviewer, senza affidarsi al suo riepilogo finale incompleto.

14test avversari RED hanno coperto6corruzioni receipt,3sorgenti e5campi/piani. Dopo il fix, scope canonico, specifica esogena completa da config risolta, orizzonte, conteggi deterministici e formato hash sono vincolati; i domini con zero draw possono essere assenti. I file produttori richiesti sono un insieme versionato indipendente dal contenuto residuo dello snapshot. Si verificano design/calibration/evaluation plan e flag di selezione prima di evaluation. Ulteriore RED/GREEN sul resume impedisce di sovrascrivere un piano incompatibile o ricrearlo quando evaluation era già partita.

Il fix è di coerenza/provenienza, non un replay indipendente né prova crittografica di cronologia. Restano distinti hash e autenticazione; i domini condizionali non ricevono qui una certificazione delle intersezioni. Nessun cambiamento dei produttori della simulazione A04 o dei manoscritti (hash verificati).

40test driver e2test figure passati; suite completa458passed in26.10s, log `execution_final_v2/pytest.log`. Ruff dei nuovi moduli/test e diff-check passati. Verifica CLI offline e readback del parent confermano108checkpoint,15sorgenti correnti, tabelle ricostruite e freeze identico bytewise al primo pilot. Tutti i campi non di contesto delle1296righe e le righe analysis_window complete sono esattamente uguali al primo pilot: i fix non cambiano risultati economici o fit. Due PNG e due HTML in `figures_final_v2/` realmente prodotti, hash verificati e PNG ispezionati: leggibili senza clipping; punti vicino allo zero densi e barre SD delle quote non confinate a[0,1]. Non sono asset per il manoscritto. Stato integrato `execution_final_v2/parent_reconciliation.json`.

## Risultati descrittivi osservati nel pilot

Solo valutazione seed210/211/212, finestra[8,40), H aggregato ordinary in token1, media±SD campionaria ddof1. Tre repliche e160secondi di finestra non sostengono una risposta economica definitiva.

| Policy | Model1 H | Model0 H |
|---|---:|---:|
| statica1bps | -0.229158±0.139324 | -0.010233±0.005667 |
| statica100bps, scelta in calibrazione | +1.710840±0.971524 | +0.142393±0.041865 |
| volatility_dex, DEX-observed | -0.151520±0.118961 | -0.005431±0.002850 |
| volatility_cex, oracle-assisted | -0.081673±0.062040 | -0.003418±0.003926 |
| toxicity, oracle-assisted | +0.069196±0.079431 | +0.007387±0.000997 |

Le statiche mean-matched di Model1 sono1.516124bps (DEX vol),1.190169bps (CEX vol),3.278724bps (toxicity), congelate in calibrazione. Le differenze paired H dinamica−matched in valutazione sono rispettivamente+0.018341±0.065319,+0.122665±0.092390,+0.111898±0.088297; le rispettive MCSE sono0.037712,0.053341,0.050978, distinte dalle SD. Sono differenze osservate, non test di significatività/equivalenza. Le tre differenze medie rispetto alla statica100bps sono invece negative. Quindi il confronto mean-matched e quello con la statica selezionata rispondono a domande diverse.

La selezione100bps è al bordo superiore della griglia per entrambi i modelli. In Model1 il volume lordo DEX medio passa da2682.900 (statica1bps) a611.585 (statica100bps), circa22.80% del precedente; smart-router DEX share media passa da0.3830 a0. Alla statica100bps il ledger registra input DEX positivo solo da noise, nessuno da smart/arb nella finestra delle tre repliche. Questo è un compromesso con domanda captive e non una prova di welfare o di optimum: non aggiungere un vincolo volume dopo aver visto il risultato. Il possibile effetto del criterio di selezione e della domanda captive va discusso nel disegno successivo, prima di nuovi run.

Tabella completa delle statiche, coorti, fee/LVR, routing e paired nei CSV del bundle; dati riassunti in `execution_final_v2/observed_pilot_results.json`. Il pilot non sostiene una superiorità generale dell'adattività: suggerisce di mantenere entrambi i benchmark e di valutare orizzonte/repliche, bordo della griglia e frontiera PnL–attività prima della fase definitiva.

## Chiusura integrata del pilot
Follow-up `deleg_c5328bb2`:40test passati, bundle indipendente22run/264righe/300paired; respinte receipt incomplete, fonti mancanti e piani alterati/cancellati, nessun falso rifiuto nei probe di domini zero, Model0/1 e volatilità heston/static. Confermati endpoint lifetime, null delle coppie routing indefinite e distinzione SD/MCSE. Il parent ha riletto ancora il bundle finale, sorgenti15/15, tabelle/freeze e quattro grafici hash-verificati, confermato manoscritti e produttori A04 invariati. Suite canonica successiva458passed in25.84s; log conservato precedente458passed in26.10s, nessun produttore cambiato dopo i gate.

La chiusura riguarda implementazione e integrità/coerenza del pilot autorizzato: non aggiunge inferenza economica definitiva, autenticazione o replay indipendente dei domini RNG condizionali. Nessun commit/push, modifica manoscritto o avvio automatico di A06.

Prima della fase definitiva occorre approvare orizzonte fisico/burn-in, budget di repliche e precisione desiderata delle differenze paired; motivare l'eventuale estensione della griglia oltre il bordo osservato e confermare se il massimo H senza vincoli resti l'obiettivo, affiancandogli la frontiera PnL–attività. Nuove selezioni/tuning richiedono nuovi seed di calibrazione e valutazione: i seed di questo pilot, già ispezionati, non diventano un test set non visto. La valutazione definitiva non è stata avviata. Lo screening temporale intermedio è poi stato chiuso nel perimetro descrittivo, piano `.hermes/plans/2026-10-30-A05-durata-burnin.md`, report `docs/jedc_a05_horizon_screening.md`:36percorsi fino a600blocchi, sensibilità temporale ancora presente,nessuna prova di stazionarietà. Successivamente l'utente ha autorizzato il batch lungo13000blocchi/burn-in3000 e preparazione documentale parallela A06/A12/A13. Avviato `long_13000_3000_v1/`,36run calibrazione+72valutazione con nuovi seed610/611 e710/711/712,stessa numerosità del pilot:non automaticamente studio definitivo ad alta precisione. Config `configs/experiments/jedc_A05_long_horizon_v1.yml`,piano `.hermes/plans/2026-10-30-A05-lungo-e-preparazione-parallela.md`,log/risorse/prelaunch `execution_long_20261030_v1/`. Nessun esito economico lungo ancora disponibile;codice/manoscritti invariati e produttori congelati.
