# A06a — Pilot di integrità e costo (non chiusura economica)

## Stato
Aggiornamento successivo: campagna lunga COMPLETATA e verificata,126run T13000/start3000,seed910–912,8worker; computeexit0 e verifyread-onlyexit0. Risultati nelle seiCSV di `long_13000_3000_parallel8_v1/` sotto rootA06, hash/conteggi riconciliati dalparent in `execution_long_13000_3000_v1/completion_readback.json`. Rapporto `docs/jedc_a06a_long_execution.md`. Interpretazione/review economica da svolgere, A06 resta aperta; stati pilot e gate precedenti sotto sono record storici.

Stato corrente: osservazione selettiva implementata e verificata dopo la fase indicizzata. Nuovo `pilot40_selective_v1/`126run/8worker, sei CSV byte-identici; nove coppie benchmark fino1000blocchi con equivalenza esatta, review PASS riconciliata,593test nella suite finale e35test mirati freschi dopo ripresa. Rapporto `docs/jedc_a06a_selective_observer.md`. Gate equivalenza/costo misurato dell'intervento chiuso; gate costo-budget lungo e A06 economica restano aperti. Nessun batch13000 avviato. Le misure e i problemi descritti sotto per i produttori precedenti sono record storici.

Aggiornamento prestazionale successivo: contatori/audit indicizzati implementati opt-in e verificati; pilot nuovo126run8worker con6CSV byte-identici,review PASS,suite574test. Rapporto `docs/jedc_a06a_control_performance.md`. Audit accelerato,ma costo osservazione ancora importante e gate lungo aperto. Le misure/chiusure del pilot originale sotto restano record storico.

Avviata A06a dopo approvazione della matrice126: due modelli, tre quote noise0.25/0.50/0.75, tre seed e sette policy. Pilot T40/start8 completato con8worker, exit0,1m47.59s wall, massimo RSS di processo188020KiB (non somma privata dei worker). Verifica offline read-only reale passata,1816file invariati durante il controllo. Review indipendente `deleg_e48b92bb` riconciliata: PASS circoscritto senza P1/P2 scientifici riprodotti. Pilot accettato per integrità nel perimetro testato; costo lungo ancora da risolvere, A06 non chiusa e batch13000 non avviato.

Il produttore del pilot originale è `scripts/analysis/demand_mix.py`, senza modifiche ai sorgenti core, runner o produttori A05. Il successivo intervento prestazionale aggiunge moduli opt-in, non modifica questi sorgenti congelati. Il CLI permette intenzionalmente solo pilot fino a200blocchi: non esiste ancora un via libera implicito al lungo. Piano operativo `.hermes/plans/2026-11-02-A06a-mix-esecuzione.md`.

## Domanda e disegno
Claim: a parità di intensità totale e distribuzione dei notional potenziali, la composizione smart/noise può modificare il confronto congiunto ordinary H–DEX share. Non si presume monotonicità o un beneficio dinamico positivo.

- Totale0.32tentativi/s; noise0.08/0.16/0.24 e smart0.24/0.16/0.08.
- Ogni modello mantiene la statica100bps max-PnL e le tre baseline-calibration-mean-matched di A05, più tutte e tre le dinamiche. Nessun refit per mix, nessuna selezione della sola toxicity dopo A05.
- Pilot seed810/811/812, diversi da calibrazione/valutazione A05. Futuro lungo proposto910/911/912; ora non eseguito. Cost probe usa813, non una nuova valutazione N3.
- Scenario/base effettiva da source_snapshot A05 verificato, QE-M128/indexed_v1/B5, JITspento. Si cambiano solo horizon/burn-in pilot, seed, output, recorders espliciti e le due intensità.
- PnL hedged H in token1, coorti active/passive/seed/JIT e aggregati ordinary/all_lp distinti. DEX share è il rapporto dei conteggi di esecuzioni smart DEX/(DEX+CEX) perreplica, poi media fra seed, non quota di volume o di tutti gli arrivi. Denominatore nullo→null.
- Differenze policy paired soltanto entro modello/mix/seed. Cross-mix cambia la popolazione potenziale: comuni solo i domini di mercato/inizializzazione/LP con specifica invariata. Non si afferma che siano gli stessi trader con etichetta cambiata né un effetto isolato del routing.

## Integrità e telemetria
Bundle `abm_results/scenarios/jedc_revision_A06_demand_mix/pilot40_v1/`:
126run,1512righe replica (lifetime/analysis×6coorti),1512summary,1296paired_policy,1512paired_mix,5040righe funnel di blocco,756flussi per taker/estimatore. Popolazioni e contabilità native, receipt, parametri completi, schedule statica e coupling controllati. I riferimenti A05 sono copiati con manifest,source_snapshot,freeze e ricevute,ricostruiti da calibrazione e hash-vincolati.

L'osservatore A03 è composto process-local con un hook passivo sui counter slippage; sulle fixture native, ledger e ripristino hook sono verificati. Per ogni classe/blocco si controllano:

    arrivi = queuedDEX + eseguitiCEX + no-op prequeue
    queuedDEX = eseguitiDEX + no-op postqueue

Slippage è sottoinsieme separato dei no-op postqueue, non un loro sinonimo. Nel pilot trattenuto rigetti slippage e no-op pre/postqueue sono0: non dimostra assenza generale. Dopo la review sono state aggiunte due fixture reali a2blocchi, con seed814 e parametri stress esplicitamente fuori matrice: una genera45smart/49noise no-op prequeue da notional nullo con0slippage; l'altra45smart/49noise rigetti slippage postqueue. Entrambe preservano native e ledger rispetto all'esecuzione senza osservatore e riconciliano il funnel; un counter slippage corrotto è rifiutato. Queste sono prove di ramo, non nuove celle economiche o modifiche al pilot. I flussi fee/volume per taker non attribuiscono causalmente tutto H ai trader. Il manifest attesta integrità,non autenticazione contro riscritture coordinate.

Parent ha ricostruito medie/SD di tutti i contrasti policy e controllato funnel completo/cardinalità. Review indipendente:14test passati9.86s,verify reale exit0 e1296contrasti ricostruiti. Dopo le due fixture di copertura:16test A06 passati10.61s,suite528passati90.73s,Ruff e diffcheck PASS. Nessun produttore era cambiato alla chiusura del pilot; quel bundle e i suoi hash raw sono preservati. Il successivo produttore ottimizzato richiede una nuova root e un nuovo manifest, non aggiorna retroattivamente la provenienza originale. Non dedurre correttezza economica dal numero dei test.

## Esiti brevi, non risultato lungo
A Model1/q0.50, ordinary H medio toxicity0.1331token1 contro0.1335della propria mean-matched; DEX share35.41%contro17.61%. A Model0/q0.50, H0.0348contro0.0530 e share35.93%contro0%. I valori brevi non riproducono necessariamente i segni di A05 lungo e non vanno usati per scegliere griglia/mix/horizon favorevoli. Non si conclude superiorità economica dalla sola share né dal solo H,né si chiude il rilievo sulla domanda captive.

## Costo e gate prima del lungo
Costprobe `cost200_v1/`:21run,Model1×3mix×7policy,seed813,T200/start40,8worker,exit0 in1m45.99s,massimo RSS processo183748KiB. Non è confronto economico definitivo e non aggiunge seed alla N3delpilot.

L'osservatore A03 scorre i draw pregressi per ogni blocco e il verifier contabile contiene scansioni cumulative: costi nonlineari restano possibili al lungo. Il consumer A06 esegue un audit completo per rilettura,non uno per finestra,ma questo non lo rende lineare. Non promettere un ETA13000 per semplice moltiplicazione40→13000 o200→13000; prima del lancio servono riconciliazione review e strategia di osservazione/controllo sostenibile con equivalenza testata e provenienza separata se modificata.

Resta il gate prestazionale prima del lungo: il reviewer conferma le scansioni cumulative in `audit_arrivals.py:99-100`, `demand_mix.py:172` e `core/accounting.py:207-232`. Non sono un bug economico riprodotto, ma ostacolano una proiezione affidabile. Il prossimo intervento deve ridurre il costo di osservazione/verifica preservando il contratto, con equivalenza su evidenze reali e nuovo snapshot/root se cambia un produttore; non basta alzare il limite T200 o omettere controlli. Poi misurare il costo e fissare il gate del lungo. Nessuna nuova elasticità della partecipazione, JIT, oracle o modifica di Heston; A06b rimane esclusa. I seed810–814 sono stati usati in pilot/probe/fixture, non sono testnonvisti per nuovo tuning.

## Riproduzione
Configurazioni `configs/experiments/jedc_A06a_mix_pilot_v1.yml` e `configs/experiments/jedc_A06a_cost_probe_v1.yml`; base scenario dichiarata nel manifest A05 `configs/scenarios/jedc_revision_A05_long_horizon_v1.yml`.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 /home/danielemdn/miniconda3/envs/main/bin/python -m scripts.analysis.demand_mix --config configs/experiments/jedc_A06a_mix_pilot_v1.yml --output abm_results/scenarios/jedc_revision_A06_demand_mix/pilot40_replication_v1

Usare outputnuovo; `--verify` è read-only e `--resume` verifica tentativi completi senza risimulare, ma richiedono gli stessi sorgenti del bundle. Dopo l'ottimizzazione il CLI corrente rifiuta correttamente il vecchio `pilot40_v1` per producer mismatch: non usare il nuovo producer per ricertificare il manifest storico. Il confronto prestazionale usa sorgenti precedenti archiviati in `performance_optimization_v1/before/` ed equivalenza esplicita delle evidenze in root nuova. Una cartella di tentativo parziale senza marker non viene sovrascritta: ispezionare e preservare prima di una nuova root. Il verifier v1 richiede ancora il contesto A05 originale oltre allo snapshot trattenuto; non dichiarare bundle autonomo offline su clone senza quei file. Il lock writer impedisce due coordinatori; non è ancora un gate condiviso che escluda una lettura verify durante un writer attivo,quindi verificare solo dopoexit0. Nessuna garanzia crash-durability o restartautomatico.

Log/readback/costo in `abm_results/scenarios/jedc_revision_A06_demand_mix/execution_pilot_v1/`. Nessun manoscritto o asset storico modificato, nessun commit/push; aggiornamento A13 conclusivo soltanto dopo risultati e review sufficienti.
