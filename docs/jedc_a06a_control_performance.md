# A06a — Controlli indicizzati: equivalenza e costo misurato

## Claim e stato
Aggiornamento successivo verificato: anche il costo residuo dell'osservazione è stato ridotto con una trace selettiva, senza cambiamenti scientifici riprodotti. Pilot126run e sei CSV byte-identici, nove coppie benchmark finoT1000, review PASS riconciliata e suite finale593test. Rapporto corrente `docs/jedc_a06a_selective_observer.md`; gate lungo ancora aperto. Le sezioni sotto conservano misure e limiti della precedente fase indicizzata; i riferimenti a un futuro intervento sull'osservazione sono storici.

Ridurre scansioni ripetute preservando modello, RNG, campione, tolleranze e verifiche. Implementazione e verifica di questo intervento completate scoped; A06 economica aperta, batch13000 non avviato e gate costo/budget lungo non chiuso automaticamente. Nessun risultato nuovo sui mix viene rivendicato da questo task.

## Meccanismi e assunzioni
- Nuovo `scripts/analysis/arrival_observer_indexed.py`: draw trattenuti nello stesso ordine e totali aggiornati perblock/domain; niente scansione della storia a ogni blocco. Originale `audit_arrivals.py` immutato come oracle.
- Nuovo `core/accounting_indexed.py`: segmenti raggruppati perblock/taker/token, paid/transfer perblock/taker, prefix percoorte e finanziamento. Conservazione in token originali, identità token1, popolazioni, eventi gross/fee, segmenti, financing e copertura snapshot restano controllati.
- Ogni accumulo conserva l'ordine delle addizioni perchiave. Su transfer/financing non cronologici, malformed o Python>=3.12, fallback al verifier originale; la velocità lineare qui certificata riguarda dati canonici e Python3.11.14. La scelta protegge la semantica del diverso `sum` float di Python3.12+, non cambia tolleranze. Non è un benchmark di quel runtime.
- `demand_mix.py` seleziona il verifier nuovo anche durante publish con binding scoped ripristinato su successo/errore; postlettura esegue un audit completo, non uno per finestra. Il consumer funnel preaggrega una sola volta perblocco. Nessun controllo omesso e nessuna modifica a pool/agent/Heston/RNG o fee.
- Cinque tempi operativi perjob in root sorella `pilot40_indexed_v1_telemetry/`, fuori dal bundle scientifico; creati solo perjob nuovi, mai su verify/resume. Observe/publish/copia sono un intervallo aggregato, non tempo simulazione puro. Il campo storico `observer_seconds_total` resta per compatibilità, non separa questi sottointervalli.

## Equivalenza reale
Root nuova `abm_results/scenarios/jedc_revision_A06_demand_mix/pilot40_indexed_v1/`, configurazione esattamente `configs/experiments/jedc_A06a_mix_pilot_v1.yml`, seed810/811/812,126run con8worker, T40/start8. CLI exit0, wall125.52s, maxRSS processo187644KiB (non somma dei worker). Pilot originale107.59s: non si rivendica accelerazione complessiva dal confronto fra questi walltime, misurati in momenti/carichi diversi; il nuovo pilot è più lento in questo confronto grezzo.

`pilot_parity.json`:756 coppie raw confrontate e hash di entrambi i lati riconciliati con i marker.504 coppie byte-identiche (ledger/native/draw/funnel). Per126config si normalizza solo `results_root`, verificato contro il path atteso; per126receipt solo `receipt_path`. Ogni altro valore identico, inclusi domini/hash RNG. Tutte le6tabelle CSV byte-identiche:replicas1512,summary1512,paired_policy1296,paired_mix1512,arrival_funnel5040,taker_flows756. PnL/DEXshare, null,SD e paired quindi preservati nell'intera matrice del pilot, non soltanto su una cella.

CLI verify reale exit0, 1944file scientifici/telemetria invariati prima/dopo; nessuna nuova simulazione nel verify. Originale pilot:126marker/756hash raw ancora validi.17sorgenti/asset protetti (15A05 e2manoscritti) identici al checkpoint pre-edit; `core/accounting.py`, observerA03, produttoriA05 e record storici non riscritti. Il nuovo producer rifiuta correttamente il vecchio manifest: usare root nuova, non aggiornare le firme storiche.

## Benchmark audit su dati trattenuti
Fonte A05 autenticata contro il complete marker: `abm_results/scenarios/jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1/runs/evaluation/Model1/matched_volatility_cex/seed711/attempt/ledger.json`. Prefix completi perblocco, con tutti gli eventi e snapshot corrispondenti; nessun nuovo campione economico. Tre ripetizioni, ordine alternato, mediane secondi. Oracle e nuovo verificatore restituiscono gli stessi risultati.

| blocchi | originale s | indicizzato s | speedup audit |
|---|---|---|---|
| 40 | 0.003476 | 0.000771 | 4.51 |
| 200 | 0.094975 | 0.004623 | 20.54 |
| 1000 | 2.780138 | 0.027998 | 99.30 |

Solo indicizzato sul ledger originale completo13000: 0.473646s. Non è una nuova simulazione13000 né una replica completa dell'oracle13000; quel ledger è già validato A05. Nessuna estrapolazione di questi rapporti al walltime complessivo126run.

## Benchmark integrato
Stessi parametri/seed per ogni coppia, toxicity/q0.5/seed810, due modelli, tre orizzonti; diagnostica non aggiunge repliche N3 né sceglie mix favorevoli. Native, ledger, draw, funnel e receipt normalizzata identici per tutte6coppie. Tempi singoli, non CPU-isolati o benchmark statistico ripetuto; alcune fasi si sovrappongono a verifiche e pilot separato, quindi rapporti piccoli non sono stime precise di speedup.

| modello | blocchi | originale s | indicizzato s | rapporto |
|---|---|---|---|---|
| Model1 | 40 | 6.456 | 6.271 | 1.029 |
| Model0 | 40 | 6.318 | 6.272 | 1.007 |
| Model1 | 200 | 32.398 | 31.737 | 1.021 |
| Model0 | 200 | 32.086 | 30.859 | 1.040 |
| Model1 | 1000 | 167.842 | 157.303 | 1.067 |
| Model0 | 1000 | 171.903 | 170.613 | 1.008 |

## Evidenza sul costo residuo
A200blocchi e stessi parametri, confronto diagnostico simulate diretto/observer; entrambi con publish indicizzato, stessi ledger e receipt RNG:
- Model1: simulate diretto con audit indicizzato 13.607s, osservato 31.737s, rapporto 2.33.
- Model0: simulate diretto con audit indicizzato 13.123s, osservato 30.859s, rapporto 2.35.

Prove singole in intervalli distinti: l'osservazione è un costo residuo importante, ma non è una profilazione che attribuisce ogni millisecondo a `sys.setprofile`. Il pilot nuovo somma 966.289s worker per observe/publish/copia contro 0.150s per l'audit postlettura; queste somme non sono walltime. Ridurre gli audit non rende automaticamente veloce l'intero simulatore.

## Test e review
- RED osservato: observer mancante e scanner funnel oltre budgetvisite; publish non instradato al verifier scoped.
- Contatori di visite canonici testati O(righe+blocchi), confronto exact oracle e nofallback, somme con termini piccoli, zero/JIT e financingpositivo,22corruzioni e ordine noncronologico. Native/draw/funnel/RNG globali confrontati legacy/indexed; rami slippage/prequeue positivi e burnLPcappato nonzero.
- Review observer `deleg_4bff1ba7`: PASS scoped,11test indipendenti; gap hook indexed e LPnonzero colmati dalparent,13test2.43s. Limiti preesistenti del validator draw non sono stati allargati né presentati come indipendenza completa da una riscrittura coordinata.
- Review contabile `deleg_031a201f`: PASS scoped,49test indipendenti; reviewer riporta539mutazioni coerenti con oracle su JSON-shaped inputs. Parent ha letto il codice, eseguito suite e benchmark reali; non rivendica di aver ripetuto indipendentemente tutte539mutazioni.
- Suite finale dopo ultimo edit dei sorgenti/test di progetto: `pytest`,574passed92.17s,exit0,Python3.11.14,BLASthreads1. Ruff sui file cambiati e `git diff --check` PASS. Le successive modifiche sono documentali o helper diagnostici esercitati direttamente sugli input dichiarati.

## Gate e riproduzione
Completato scoped l'intervento contatori/audit. Rimangono costo/budget dell'orizzonte lungo e precisione conN3; CLI ancora `pilot_only`,T<=200. Prossimo eventuale intervento: profilare e ridurre il costo dell'osservazione generale con lo stesso contratto di equivalenza, non eliminare draw/audit o cambiare matrice. Non è ancora scelta di implementare un nuovo recorder, né autorizzazione a13000.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 /home/danielemdn/miniconda3/envs/main/bin/python -m scripts.analysis.demand_mix --config configs/experiments/jedc_A06a_mix_pilot_v1.yml --output <root-nuova>
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 /home/danielemdn/miniconda3/envs/main/bin/python -m scripts.analysis.demand_mix --config configs/experiments/jedc_A06a_mix_pilot_v1.yml --output abm_results/scenarios/jedc_revision_A06_demand_mix/pilot40_indexed_v1 --verify

Helper e risultati in `abm_results/scenarios/jedc_revision_A06_demand_mix/performance_optimization_v1/`: `benchmark_controls.py`, `compare_pilot.py`, `benchmark_plain.py`,JSON benchmark/parity/readback e log CLI. I primi tentativi diagnostici fallirono correttamente sul path diverso di receipt/output o sulla CLI senza config: nessun dato scientifico differiva; i confronti finali normalizzano solo i path esplicitamente dichiarati e richiedono la config.

Nessun commit/push. Nessuna chiusura A06 o nuova risposta economica ai referee: A13 resta in attesa della valutazione lunga.
