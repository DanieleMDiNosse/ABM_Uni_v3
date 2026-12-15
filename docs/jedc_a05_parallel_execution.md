# A05 — Esecuzione parallela a8worker e recupero del batch seriale

## Stato e claim verificato
Chiusura economica successiva completata: `docs/jedc_a05_long_horizon_results.md`, artefatti `closure_analysis_long_v2/`, ricevuta `execution_A05_closure_v1/closure.json`. PnL e DEX share letti congiuntamente; la statica 100bps è un controllo max-PnL, non un winner economico. Bande/coorti/figure e due review riconciliate, nessun nuovo run lungo o A06. Il resto documenta le fasi precedenti e i limiti del protocollo.

Aggiornamento di completamento: batch terminato il 2026-11-02 alle 04:24:47 CET con exit 0, inclusa verifica finale su 108 run. Tutti i 16 import accettati, 92 nuove simulazioni, 1296 righe replica, 1512 summary e 300 paired. Readback parent su 432 hash raw, sorgenti/envelope, configurazioni, coupling e ricalcolo delle tabelle passato; vedi `docs/jedc_a05_long_horizon_results.md` e `execution_parallel8_20261031_v1/long_batch_closure.json`. La chiusura del batch non è la chiusura generale della scheda economica A05. Le osservazioni di lancio sotto sono storiche.

Passaggio operativo completato: il nuovo batch13000/3000 è stato avviato con8worker reali osservati, ciascuno in statoR e vicino a100%CPU al primo readback. Il vecchio seriale è stato prima messo inSIGSTOP (16marker/16attempt,nessuna traiettoria parziale),poi terminato intenzionalmente dopo il controllo del nuovo pool. Exit143 del vecchio wrapper è l'effetto della migrazione,non un errore del nuovo esperimento. Nessun checkpoint originale cancellato o riscritto.

Claim: concorrere sulle run indipendenti e sulle loro validazioni mantenendo invariati simulatori/config/seed/stimatori. Non dividere i blocchi della singola traiettoria. Matrice108run=36calibrazione+72valutazione,Model1/Model0,griglia1/5/10/15/30/100bps,tre dinamiche e tre statiche mean-matched in valutazione. Calibrazione610/611,valutazione710/711/712,T13000,B5,start3000. N resta quello del pilot;nessuna inferenza definitiva ad alta precisione aggiunta.

## Evidenza di equivalenza e verifica
- Test-first: modulo assente RED,poi13test nuovi GREEN; ultima suite canonica501passed in69.33s,exit0,ambiente mainPython3.11. Ruff sui due file nuovi,gitdiffcheck e bash-n del launcher PASS.
- Confronto seriale/2worker su28runT4: CSV,freeze,piano identici byte-per-byte. Rilettura indipendente dei file reali delle fixture:56hash native/ledger uguali e28receipt RNG uguali in tutti i campi scientifici. Il solo receipt_path operativo differisce fra root;non si promettono hash bytewise uguali di receipt che incorporano percorsi assoluti diversi.
- Migrazione di28checkpoint nel test,immutabilità dell'origine a byte/mtime,resume senza nuovi tentativi,verifyread-only,writerlock,corruzioni hash/raw/config respinte, piano evaluation mancante e archivio dell'orchestratore alterato rifiutati.
- CLI reale finale con8worker in `parallel8_smoke_final_20261031_v1/`:14run,168righe replica,100paired,exit0. È uno smoke,non una nuova evidenza economica del paper.
- Review indipendente `deleg_dfdf7e34` PASS scoped:13test indipendenti passati31.58s;origine reale16checkpoint/64rawhash/16config/15sourcehash verificati senza alterazioni.

## Due livelli di provenienza
`scripts/analysis/parallel_fee_benchmarks.py` è un nuovo wrapper;nessun cambio al core,a scripts/run.py o al benchmark seriale. Nel solo processo coordinatore sostituisce temporaneamente il collector e lo ripristina in finally. Worker spawn separati usano _execute/_read_run originali. Il manifest scientifico con15fonti conserva il proprio contratto; `parallel_execution.json` aggiunge l'orchestratore archiviato,8worker,l'origine e il catalogo degli import.

Non attribuire al solo codice seriale l'orchestrazione parallela. Usare il nuovo verifier per controllare entrambi i livelli. Il vecchio archivio resta record storico a parte;non vengono riscritti i suoi manifest.

Il catalogo congela candidati raw,non certificazioni contabili. Ogni worker copia quattro file e il marker in staging privato,verifica gli hash,pubblica atomicamente e rilegge la contabilità/config/receipt originali prima di registrare status validated. Nessuna risimulazione silenziosa se un candidato è corrotto. I campi origin dei journal running sono provvisori prima della risoluzione dell'import: il riuso effettivo si riconcilia dal catalogo,dagli hash copiati e dal journal validated finale.

## Barriera e risorse
Il parent raccoglie tutte le calibrazioni validate,controlla coupling,seleziona e congela benchmark/piano prima di qualsiasi evaluation. Anche la verifica finale delle run usa il pool;non si lascia una seconda coda seriale di tutte le riletture. Le righe sono riordinate secondo il piano,non secondo l'arrivo dei risultati.

8worker direttamente come autorizzato;threadBLAS/OMP/MKL/Numba1,limite operativo address-space4GiB/worker. Non è una prova di memoria bounded. Al primo readback8PIDworker indipendenti,ciascuno circa270000–292000KiB RSS;sommaRSS2219236KiB include memoria condivisa,non è un totale privato. Nuovo parentPID3430345,job `proc_d82d5935843c`.

Su errore il collector non continua a lanciare l'intera coda:al massimo8jobin-flight;il contextmanager attende quelli già attivi. Non è un abort immediato. Crash/kill durante rename e hard worker death non sono coperti dalla fault-injection di questi13test;non rivendicare crash-durability certificata o restartautomatico.

## Root, ripresa e limiti
Origine preservata: `abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_v1/`.
Nuovo batch: `abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1/`.
Log/prelaunch/checkpoint/risorse: `abm_results/scenarios/jedc_revision_A05_benchmarks/execution_parallel8_20261031_v1/`.

Prima di qualsiasi resume escludere un processo già attivo e verificare source/config/envelope. Nessun duplicato o overwrite. Il batch è ora concluso: non fare resume solo per rileggere i risultati. Al primo readback di lancio 8 checkpoint erano copiati e in controllo; al completamento tutti i 16 import sono validati. I comandi sotto restano ricette di ripresa/verifica, non azioni necessarie oggi. La rilettura contabile completa è costosa: usare le tabelle già certificate e il loro hashgraph per una semplice consultazione.

    python -m scripts.analysis.parallel_fee_benchmarks --config configs/experiments/jedc_A05_long_horizon_v1.yml --output abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1 --workers 8 --resume

A batch finito,verifica read-only:

    python -m scripts.analysis.parallel_fee_benchmarks --config configs/experiments/jedc_A05_long_horizon_v1.yml --output abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1 --workers 8 --verify

Successo finale richiede exit0,parallel_verification.json ricalcolabile,108run richiesti e tabelle/lock/coupling verificati. Non inferirlo da numero di PID o marker raw. Persist_on_release richiesto al gestore;nessuna garanzia contro reboot/OOM,notifica remota o riavvio automatico. Nessuna stima di speedup garantita prima di misurare il pool lungo. Manoscritti e produttori scientifici restano congelati;nessun commit/push.
