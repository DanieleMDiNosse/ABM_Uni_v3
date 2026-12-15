# A06a — Esecuzione lunga autorizzata

## Stato corrente

Campagna COMPLETATA:126/126traiettorie, compute e verify read-only exit0;756raw,sei tabelle,1819file invariati nel verify. Il controller conserva lo stato tecnico storico `completed_verified_not_reviewed`; non è stato riscritto dopo la review. Interpretazione e review economica indipendente PASS scoped sono ora concluse e riconciliate: `abm_results/provenance/jedc_A06a_economic_review_A07_preparation_v1/economic_review.md` e `completion_readback.json` nella stessa directory. A13/E15/B25–B26 e sintesi C07/C08 raccordati; non chiusura complessiva A06/R2.2, elasticità A06b o routing isolato. Nessun nuovo run/test per questo aggiornamento documentale. Stato corrente incrociato in `abm_results/provenance/jedc_documentation_reconciliation_A07_v1/`; ricevute scientifiche originali immutate.

Conclusione alle20:09:05CET del2026-11-03. Durate effettive: calcolo19.4471ore, verifica6.9545ore, totale26.4133ore. La stima iniziale8–10ore si è rivelata troppo ottimistica; anche la successiva proiezione della verifica non era un tempo misurato. Le durate finali del controller sono il riferimento osservato. Preparazione e startup descritti sotto sono storia, non attività pendenti.

## Disegno e claim

Configurazione `configs/experiments/jedc_A06a_mix_long_13000_3000_v1.yml`: 126 traiettorie, due modelli × tre quote noise (.25/.5/.75) × sette policy × tre seed (910/911/912). T13000, burn-in3000, blocchi5s, otto worker e un thread numerico perworker. Valutazione congiunta di ordinary H (token1) e quota di esecuzioni smart DEX/(DEX+CEX); nessun epsilon sul denominatore nullo, nessun indice scalare o floor di share introdotto. SDddof1 e confronti paired entroseed; crossmix soltanto domini potenziali con specifica invariata.

Riferimenti A05 congelati senza refit: statica100bps max-PnL selezionata in calibrazione e tre mean-matched per le tre dinamiche volatility_dex/volatility_cex/toxicity. Intensità totale .32/s, distribuzioni dei notional, QE-M128/indexed_v1 e JITspento invariati. Non è un test di elasticità noise o un intervento isolato sul routing; nessun segno presupposto.

## Autorizzazione e costo operativo

L'utente approva il lancio completo dopo estrapolazione lineare dai benchmark selettivi: circa5.1ore ideali a8worker; finestra organizzativa8–10ore. Lo scaling dal pilot completo breve suggeriva8.4ore ma include overhead e carichi diversi. Ipotesi di pianificazione, non garanzia di linearità o validità economica. Nessun timeout automatico a10ore, nessun ulteriore pilot intermedio lungo.

## Preparazione verificata

Modifica minima a `scripts/analysis/demand_mix.py`: le sole funzioni cambiate sono `validate_design` e `_result`, oltre alla docstring. Scopepilot ancora limitato a200blocchi; scope lungo accetta soltanto l'orizzonte/burn-in, i nuovi seed e la matrice approvati. Risultato lungo etichettato distinto da pilot e da chiusura economica. Nessun meccanismo economico/observer/contabile cambiato. Sorgenti precedenti effettivi conservati in `execution_long_13000_3000_v1/before/`.

Nuovo supervisore operativo `scripts/analysis/supervise_demand_mix.py`: avvia il coordinatore/worker in un gruppo separato, registra risorse ogni15s e raccoglie walltime/maxRSS `/usr/bin/time`. Sotto1536MiB di MemAvailable o10GiB di spazio libero ferma il gruppo e conserva risultati/tentativi. Lo stop riguarda risorse della macchina, non un esito economico. Picchi campionati sono limiti inferiori; il maxRSS del singolo processo non è memoria aggregata.

TDD: RED nuovo scope/label e modulo supervisor mancante osservati; test successivi GREEN. Prima suite con Python di progetto3.11.14:618passed92.07s,exit0. Un primo comando barepytest usava basePython3.13 e produceva sei fallimenti per fallback contabile intenzionale e Kaleido assente; nessuna modifica fatta per aggirare quei test. Review indipendente `deleg_b09ed625` ha poi riprodotto un P2 nel supervisor: discendenti vivi dopo uscita del coordinatore. Parent ha osservato RED di due regressioni reali (exit0/exit7), corretto la quiescenza del gruppo dopo ogni uscita e verificato sette test supervisor GREEN. Il gruppo residuo viene arrestato e lo stage non è completato con successo. Suite finale dopo la correzione:620passed90.85s,exit0. Nessuna seconda review indipendente rivendicata sulla patch: finding specifico riconciliato dalparent. Ruff critico/unusedimport e diffcheck PASS. SmokeCLI reale3blocchi/14celle/2worker completato, poi ripreso col supervisor corretto e verificato read-only,251file hash+mtime invariati: non è una nuova replica economica. Preflight AST/parametri/hash storico `execution_long_13000_3000_v1/preflight.json`, gate finale corrente `prelaunch_final.json`, log `full_suite_final.log`.

## Stato, risultati e verifica automatica

Root scientifica completata: `abm_results/scenarios/jedc_revision_A06_demand_mix/long_13000_3000_parallel8_v1/`.

Root operativa: `abm_results/scenarios/jedc_revision_A06_demand_mix/execution_long_13000_3000_v1/`.

Il controller è `control_v1/campaign.json`; compute/status.json, compute/child.log e compute/samples.jsonl conservano l'esecuzione effettiva. Non trattare il conteggio di complete marker grezzi come accettazione finale; il CLI controlla contabilità, native, receipt, fee schedule, funnel, coupling e tabelle. Dopo compute exit0 il supervisor ha eseguito separatamente verify read-only, controllato hash/config invariati e serializzato conteggi/hash delle sei tabelle. Esito `completed_verified_not_reviewed`: non è chiusura automatica A06/referee/A13.

Conteggi finali osservati e riletti:1512righe replicas,1512summary,1296paired_policy,1512paired_mix,1638000arrival_funnel,756taker_flows. Corrispondono alle attese prelaunch. Fonte:CSV omonimi nella root scientifica e `completion_readback.json`. Tre seed per cella, nessun aumento implicito della precisione statistica per il numero di righe. I pilot precedenti e i manoscritti restano invariati; il cambiamento di firma del driver richiede un nuovo bundle e rende il vecchio manifest correttamente incompatibile con il producer corrente. Gli snapshot precedenti restano conservati per riproduzione storica.

## Riproduzione e ripresa

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 /home/danielemdn/miniconda3/envs/main/bin/python -m scripts.analysis.supervise_demand_mix --config configs/experiments/jedc_A06a_mix_long_13000_3000_v1.yml --output abm_results/scenarios/jedc_revision_A06_demand_mix/long_13000_3000_parallel8_v1 --execution abm_results/scenarios/jedc_revision_A06_demand_mix/execution_long_13000_3000_v1/control_v1

Non lanciare due volte: rootscientifica e directorycontrollo esistenti sono rifiutate. Per una ripresa autorizzata dopo aver verificato assenza di processi precedenti, usare stessooutput/config, `--resume` e una nuova directory `--execution`. Run complete vengono rilette e validate, non risimulate. Tentativi parziali senza marker sono rifiutati e richiedono ispezione/preservazione prima di ripartire. Nessun rilancio cieco, nessuna garanzia di recuperoautomatico dopo reboot.

Piano corrente `.hermes/plans/2026-11-02-A06a-lungo13000-parallelo8.md`. Nessun commit/push o edit ai manoscritti.
