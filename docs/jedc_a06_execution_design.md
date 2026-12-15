# A06 — Disegno esecutivo della sensibilità alla domanda captive

## Stato, domanda e confine autorizzato

Stato corrente riconciliato: A06a lunga completata e verificata, non più soltanto un disegno o pilot. Config `configs/experiments/jedc_A06a_mix_long_13000_3000_v1.yml`; bundle `abm_results/scenarios/jedc_revision_A06_demand_mix/long_13000_3000_parallel8_v1/`; ricevuta `abm_results/scenarios/jedc_revision_A06_demand_mix/execution_long_13000_3000_v1/control_v1/campaign.json`. Sono 126 run, T13000/start3000/B5, seed910/911/912, 8 worker, due modelli, tre mix e sette policy; compute e verify read-only entrambi exit0. Controlli A05 congelati, JIT spento. Rapporto operativo `docs/jedc_a06a_long_execution.md`; interpretazione e mappa di integrazione `docs/jedc_revision_evidence_synthesis.md`, C07–C09; raccordo reviewer E15/B25–B26 in `docs/jedc_a13_editorial_preparation.md`.

Interpretazione parent e review economica indipendente A06a PASS scoped sono concluse e riconciliate: `abm_results/provenance/jedc_A06a_economic_review_A07_preparation_v1/economic_review.md` e `completion_readback.json` nella stessa directory. Non chiudono tutta A06/R2.2: A06b non eseguita ed elasticità/routing isolato non identificati. Il trattamento JIT è studiato separatamente nel minimo A07 Model1/q.5, non attribuito al mix A06a. Nessun nuovo run o modifica al manoscritto autorizzati dal raccordo documentale; vecchie stime superate dal consuntivo, non rilanciare la campagna.

## Cronologia e specifica originaria (non stato corrente)

I paragrafi seguenti conservano le proposte e i checkpoint precedenti. Le frasi «nessun lungo», «nessuna simulazione», «CLI pilot_only» e i gate allora aperti descrivono quelle fasi, non la situazione corrente. I metodi del disegno restano leggibili; output e comandi effettivi sono nei rapporti e ricevute sopra.

Aggiornamento operativo storico: completata scoped ottimizzazione controlli, nuovo pilot126run8worker equivalente al precedente,review PASS e574test. Benchmark su audit e traiettorie fino1000 in `docs/jedc_a06a_control_performance.md`: rimosse scansioni quadratiche canoniche,non risolto automaticamente costo/budget complessivo; osservazione resta costosa. CLI semprepilot_only/T<=200,nessun lungo13000 e nessuna chiusura economica A06. I checkpoint successivi sono cronologia.

Stato operativo successivo: l'utente ha autorizzato la preparazione della matrice126 (due modelli×tre mix×sette policy×tre seed) con statica100bps,tre mean-matched congelate A05 e tutte le dinamiche. Eseguito pilot T40/start8 seed810–812 con8worker e costprobe T200/seed813; entrambi exit0, non sono il lungo13000/3000. Review del pilot riconciliata PASS scoped,16test A06 e suite528passati dopo copertura dei rami no-op/slippage nonzero. Report `docs/jedc_a06a_pilot.md`, piano `.hermes/plans/2026-11-02-A06a-mix-esecuzione.md`; costo lungo ancora aperto per scansioni cumulative, nessuna chiusura A06 o lancio lungo automatici. I paragrafi di preparazione sotto sono cronologia e proposte iniziali.

Aggiornamento dopo la chiusura A05: PnL e DEX share sono entrambi esiti economici primari. Il controllo 100bps selezionato per max-PnL non va chiamato policy economicamente migliore, perché sacrifica la share. Per A06 conservare quel controllo senza scegliere ex post un altro winner; eventuali benchmark o vincoli joint richiedono approvazione e calibrazione prospettica prima dei run. A06 resta soltanto un disegno: nessuna simulazione avviata.

Preparazione del disegno completata; nessuna implementazione comportamentale, simulazione A06 o selezione di nuove policy avviata. Autorizzazione: preparare A06 mentre gira A05 a13000blocchi con3000di burn-in. Le scelte indicate come proposte non sono una nuova autorizzazione ai run. Codice e configurazioni del batch A05 rimangono congelati.

Claim da rendere falsificabile: il vantaggio monetario di ciascuna dinamica rispetto alla statica congelata alla baseline può dipendere dalla quota di arrivi noise che non sceglie la venue in base alla fee. Non si presume che il vantaggio esista o che diminuisca monotonicamente.

Rilievi coperti: R2.2 (domanda captive), supporto a R2.3 (beneficio e distribuzione). Riferimento: piano generale A06, righe275–300. A06a varia composizione a comportamento invariato; A06b introduce elasticità e resta esclusa da questo disegno iniziale. Nessun nuovo AMM oracle, nessuna modifica del processo Heston o dei regimi.

## Evidenza meccanica già disponibile
- `scripts/run.py:2302–2336`: chiavi arrivi/s prevalgono sui fallback/blocco. `scripts/run.py:5041–5052`: conteggi Poisson separati smart/noise per secondo, diffusione successiva; arrivi non equivalgono a scambi.
- `scripts/run.py:4229–4322`: gli smart confrontano la quote DEX con il riferimento CEX e possono eseguire immediatamente al CEX, applicando impatto già durante l'intake. I prezzi endogeni non devono restare uguali fra scenari.
- `scripts/run.py:4334–4376`: noise senza best-ex; la quote positiva e il limite di output basato sulla baseline/slippage possono comunque impedire esecuzioni. Il modello non impone una disponibilità a pagare la fee rispetto a un prezzo pre-fee.
- `docs/jedc_a03_arrivals.md:39–48`: identità del funnel, no-op pre/postqueue, differenza fra slippage e tutti i no-op. `scripts/analysis/audit_arrivals.py:39–154`: osservatore passivo specifico del runner, non una telemetria già contenuta nel ledger A04.
- `core/accounting.py:71–103`: `paid` aggrega per blocco/taker (`smart`,`noise`,`arb`) fee native, fee-flow, input lordo DEX e numero swap. `transfers` conserva taker→coorte. Questi record non ricostruiscono da soli tutti gli arrivi o rigetti.
- `docs/jedc_a04_accounting.md:11–43`: coorti, numéraire, endpoint, definizione H e residuo LVR. `docs/jedc_a05_benchmarks.md`: benchmark selezionato e mean-matched rispondono a domande diverse; la griglia ha un bordo e volume/routing sono tradeoff.

## A06a: intervento minimo proposto
Conservare l'intensità totale potenziale lambda_tot=0.32 tentativi/s della baseline A05. Per quota noise q, porre lambda_noise=q*lambda_tot e lambda_smart=(1−q)*lambda_tot. Conservare distribuzione dei notional potenziali, scelta delle direzioni, popolazione/capitale LP, liquidità seed, regole fee e tutti gli altri parametri.

| q noise | smart/s | noise/s | smart/blocco attesi (B5s) | noise/blocco attesi |
|---|---:|---:|---:|---:|
|0.25|0.24|0.08|1.20|0.40|
|0.50 baseline|0.16|0.16|0.80|0.80|
|0.75|0.08|0.24|0.40|1.20|

Somma esatta dichiarata0.32/s,1.60arrivi potenziali/blocco e16000attesi nella finestra di50000s. Questi sono valori attesi, non conteggi osservati o volumi realizzati. Tabella verificata con aritmetica Decimal. Estremi q0/1 esclusi dalla prima matrice: eventuali stress separati, con domini RNG assenti ammessi quando il draw count è realmente zero.

Tempo proposto identico ad A05: T13000,B5s,start3000,finestra[3000,13000). Burn-in rimuove osservazioni, non stato, capitale o fee pregresse. Model1 principale (quota passiva0.5), Model0 controllo di composizione (quota passiva1), JIT spento; anche i passivi continuano a operare. Non si usa la quota di agenti come misura della quota di liquidità.

## Policy e lock da approvare prima dell'esecuzione
Proposta principale: congelare per ciascun modello la statica selezionata alla baseline q0.5 da A05 e confrontarla con tutte e tre le dinamiche già ammesse. Non selezionare la dinamica che appare migliore nei risultati A05. Distinguere volatility_dex (DEX-observed) da volatility_cex/toxicity (oracle-assisted); non interpretare il confronto fra famiglie come effetto puro dell'adattività a informazione uguale.

La statica baseline congelata va mantenuta invariata a q0.25/0.75: risponde alla robustezza rispetto al mix. Riselezionare una statica per ogni q è un estimand diverso (policy adattate all'ambiente), richiederebbe calibrazione disgiunta per ogni q e deve essere una successiva analisi dichiarata, non una sostituzione opportunistica del riferimento.

Se si conservano anche statiche mean-matched di A05, chiamarle «baseline-calibration-mean-matched»: una costante calibrata a q0.5 non è in generale pari alla fee media dinamica a un altro q. Non rifittarla con le repliche di valutazione A06. La griglia statica completa può essere diagnostica separata, non una selezione occulta del benchmark per cella.

Prima del lancio servono: A05 `benchmarks_frozen.json` validato e hash vincolato, versione dei controller/config, scelta esplicita statica baseline vs riselezionata, budget/N e seed di valutazione A06. Il budget di repliche non è deciso automaticamente da questo documento. Raccomandati seed A06 nuovi rispetto a quelli ispezionati di A05; se si sceglie il riuso prospettico, dichiarare sovrapposizione e non chiamare A06 validazione indipendente. Nessuna statica concreta o winner futuro è inventato qui.

## Input accoppiati e unità statistica
- Dentro ogni modello/q/seed, usare indexed_v1 e verificare i domini condivisi fra policy come in A02/A05. Stessi shock esogeni non significano stessi prezzi endogeni o stessi PnL.
- Fra q diversi l'intensità Poisson cambia intenzionalmente: non richiedere receipt esogene complete uguali, né affermare che siano gli stessi ordini con un'etichetta diversa. Un seed comune può accoppiare innovazioni di mercato/inizializzazione compatibili; gli arrivi/mark trader non sono una popolazione identica. Confrontare solo domini la cui specifica è rimasta invariata e conservare le differenze attese.
- Non imporre identità delle receipt fra Model0 e Model1. Non confrontare prezzi CEX identici quando la domanda e l'impatto sono endogeni.
- Unità indipendente: seed della replica, non blocchi, swap o bande temporali. Nessun pooling dei modelli o delle famiglie informative.

## Estimand e reporting proposti
Primario per ogni dinamica d,modello m,q: G_d(q)=E_seed[H_ordinary,d(q)−H_ordinary,static_baseline(q)], token1 nella finestra post-burn-in. Riportare differenze per seed, media, SD campionaria ddof1 e MCSE delle differenze distintamente. Un G positivo può coesistere con H negativo: separare protezione relativa e pareggio assoluto.

Co-primario: differenza della share smart DEX tra dinamica e riferimento entro seed, stessa finestra, media/SD e MCSE separata; esporre livelli assoluti e differenze in pp. Leggere (G, Δshare) congiuntamente, non come utility scalare: più H con forte perdita di share non è sufficiente per una policy economicamente buona. La menzione del routing tra i secondari nel disegno originario sotto è superata da questa priorità; definizione e null restano quelle già specificate.

Secondari: H per active/passive/seed/all_lp; H/secondo e H/capitale iniziale quando definito; fee-flow e LVR residuale con convenzione A04; mint/burn; fee temporale inclusi blocchi senza swap; volume lordo DEX e fee per classe taker; routing smart come conteggi DEX/(DEX+CEX). Denominatore nullo→null, non epsilon o zero; una coppia indefinita mantiene null gli aggregati del contrasto e la copertura. La LVR residuale non è una misura indipendente delle perdite da arbitraggio.

Il ledger A04 consente attribuzione dei flussi fee taker→coorti; non consente da solo di attribuire causalmente tutto H di una coorte a una classe trader. Non chiamare il contrasto di composizione «effetto isolato del routing»: cambia il mix di domanda, non soltanto la possibilità di scegliere venue (fattoriale A07 separato).

## Funnel e artefatti da predisporre nell'implementazione futura
Per ogni classe e blocco/finestra: arrivi potenziali, no-op prequeue, intenti DEX, esecuzioni CEX immediate, DEX eseguiti, no-op postqueue e rigetti slippage separati. Invarianti A03:

    arrivi = queued_DEX + CEX_immediati + no_op_prequeue
    queued_DEX = DEX_eseguiti + no_op_postqueue

Non chiamare tutti i no-op «slippage». Preservare lo stesso osservatore passivo o aggiungere strumentazione testata per equivalenza di output e stati RNG; non dedurre gli arrivi dai soli swap. L'osservatore A03 è monoprocesso e legato al sorgente: non prometterne la compatibilità con nuovi wrapper senza test.

Root future nuove `abm_results/scenarios/jedc_revision_A06_demand_mix/<version>/`, con manifest di matrice e configurazioni per q, freeze baseline vincolato, sorgenti completi incluso ogni osservatore, seed, receipt/config/ledger/native/funnel per replica. Tabelle previste `replicas.csv`, `taker_flows.csv`, `arrival_funnel.csv`, `paired_policy.csv`, `paired_mix.csv` e figure G–q/PnL–attività. Questi nomi sono un contratto proposto, non artefatti già prodotti o CLI già implementate. Nessun comando A06 eseguibile viene inventato.

## Sequenza test-first prima del futuro lancio
1. RED sulla trasformazione q→due rate: dominio q, nessun booleano/nonfinito, somma costante, chiavi per secondo effettive e nessuna variazione di size/capitale/LP; GREEN con funzione minima. Endpoint q0/1 solo se ammessi esplicitamente.
2. RED su lock baseline mancante/alterato o riselezione a q diverso; GREEN su vincolo a hash/config e modello. Fixture con ranking statiche invertito fra ambienti per intercettare selezione nascosta.
3. Test veri sul simulatore a pochi blocchi: popolazioni/budget costanti, funnel riconciliato, draw counts coerenti con q e domini zero; equivalenza recorder omesso/off/on e stati RNG se si cambia strumentazione.
4. Test paired con seed duplicati/mancanti, null denominatori, N1→SDindefinita, perdita di coorte ed estremi finiti; niente complete-case selection.
5. CLI ridotta reale con output nuovo, verify read-only e resume senza risimulazione; corruzioni semantiche rehashed respinte, esatto set della matrice, sorgenti/parametri completi e nessun overwrite.
6. Solo dopo: run breve per costo/memoria, review del disegno/implementazione, approvazione di budget/seeds e lancio dei run A06. Il batch A05 attivo non viene alterato per questi test.

## Criteri di lettura, stop e limiti
Riportare tutte le q e dinamiche predefinite, anche con segni contrari o SD ampia. Non scegliere q perché annulla o conferma un risultato. Nessuna soglia di elasticità o equivalenza inventata ex post. A06a non identifica una curva di domanda stimata su dati e non prova che i noise non possano evitare la fee nel mondo reale.

A06b resta eventuale: richiede contratto di partecipazione pre-fee, probabilità valide, limite di elasticità nulla, monotonicità e causalità, poi revisione di stima/coupling/contabilità. Non cambiare lo slippage per farlo diventare surrettiziamente una disponibilità a pagare.

Controlli eseguiti ora: lettura di piano/codice/documenti A03–A05, calcolo esatto della tabella rate, distinzione degli output esistenti da quelli proposti. Nessun risultato economico A06 o nuova validazione di formule numeriche dichiarato.
