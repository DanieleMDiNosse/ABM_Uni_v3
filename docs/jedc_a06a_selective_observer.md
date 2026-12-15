# A06a — Osservazione selettiva: equivalenza e costo misurato

## Claim e stato corrente

Ridurre il costo dell'osservazione preservando esattamente eventi, draw, receipt RNG, ledger, native e contrasti PnL–DEX share. Intervento implementato e verificato nel perimetro sotto; review indipendente PASS riconciliata. A06 economica rimane aperta; nessuna traiettoria lunga nuova e nessuna autorizzazione automatica a 13.000 blocchi. CLI invariata: `pilot_only`, T≤200.

Questo rapporto completa il successivo intervento sul costo residuo identificato in `docs/jedc_a06a_control_performance.md`. I risultati precedenti restano record storici, non sono sovrascritti o riprodotti con firme nuove.

## Meccanismo minimo e assunzioni

- Nuovo modulo opt-in `scripts/analysis/arrival_observer_selective.py`, selezionato soltanto dal driver A06 `scripts/analysis/demand_mix.py`.
- Riutilizza contatori, wrapper Poisson e callback dell'observer indicizzato. Sostituisce il suo installer `sys.setprofile` con una trace selettiva: callback locali solo per call/return dei due esatti code object `execute_mempool_orders` e `_exec_one`. Nessun evento linea/opcode/C è consegnato al callback dei conteggi.
- La dispatch globale delle chiamate Python rimane: non è un recorder a costo nullo. Le identità dei code object nested sono risolte fail-closed; non si riscrive codice economico.
- Rifiuta profiler/trace preesistenti e ripristina hook e binding su successo e su errori di validazione, simulazione o callback. L'uso è process-local e richiede isolamento per processo, non è thread-safe per chiamanti concorrenti nello stesso interprete.
- Nessuna modifica a pool, agenti, Heston, RNG, tolleranze, auditor indicizzato o produttori congelati A05. I 24 file protetti pre-edit, inclusi i due manoscritti, mantengono i rispettivi hash.
- Evidenza su CPython 3.11.14 nell'ambiente `main`; non certifica altri interpreti o drift arbitrario del simulatore. Le prove con JIT positivo sono fixture di copertura, non modifiche al disegno A06 con JIT spento.

## Provenienza e ripresa dopo interruzione

Root operativa: `abm_results/scenarios/jedc_revision_A06_demand_mix/selective_observer_v1/` (abbreviata E sotto).

- `before_hashes.json` e `before/`: identità e sorgenti effettivi precedenti, non una ricostruzione dal solo git HEAD.
- Nuovo bundle scientifico: `abm_results/scenarios/jedc_revision_A06_demand_mix/pilot40_selective_v1/`; vecchio riferimento indicizzato: `pilot40_indexed_v1/` nella stessa root scenario.
- `E/review_recovered.md`: review `deleg_7e98f0e9` recuperata dalla cronologia, con provenienza esplicita. Il parent non rivendica di aver rieseguito ogni probe indipendente del reviewer.
- `E/reconcile_resume.py` e `E/resume_readback.json`: riconciliazione effettivamente eseguita dopo la ripresa, con binding SHA-256 di sorgenti, test, report benchmark, raw e log. Nuovi file di verifica separati; nessun risultato precedente riscritto.

Il controllo ad hoc interrotto aveva assunto erroneamente cinque JSON per braccio benchmark: i file persistiti sono sette, inclusi il ledger pubblicato e la receipt RNG originale. La riconciliazione ora verifica i nomi di tutti e sette, i loro hash e il collegamento fra originali e copie. Sei coppie sono byte-identiche per benchmark; per la settima, `rng_receipt_0.json`, si valida il path fisico atteso e si confronta ogni altro campo tramite la copia normalizzata `receipt.json`. L'errore era nell'asserzione diagnostica, non una differenza scientifica riprodotta. Nessun sorgente di simulazione o test è stato cambiato durante questa ripresa.

## Equivalenza del pilot completo

Configurazione `configs/experiments/jedc_A06a_mix_pilot_v1.yml`: 126 run, due modelli, q noise 0.25/0.50/0.75, sette policy congelate A05, seed 810/811/812, T40/start8, otto worker e thread numerici=1. QE-M128, indexed_v1 e altre impostazioni A05 invariate.

Confronto di tutti i marker di completamento e di 756 coppie di raw:

- 504 coppie byte-identiche: ledger, native, draw e funnel, per tutte le run.
- 252 coppie identiche dopo normalizzazione dei soli path fisici: `effective_config.results_root` e `rng_receipt.receipt_path`; i path sono validati contro il percorso atteso e la receipt originale.
- Sei CSV byte-identici, con conteggi riletti come stringhe senza inferenza degli identificatori:

| tabella | righe |
|---|---:|
| replicas | 1512 |
| summary | 1512 |
| paired_policy | 1296 |
| paired_mix | 1512 |
| arrival_funnel | 5040 |
| taker_flows | 756 |

L'identità include PnL, DEX share, valori nulli, SD e contrasti paired del pilot. DEX share resta la quota di esecuzioni smart sul DEX, DEX/(DEX+CEX), non quota di volume o di tutti gli arrivi. L'equivalenza non dimostra la convergenza del pilot breve o superiorità economica di una policy.

Il verify CLI corrente è passato nuovamente, exit 0, senza simulazioni. Hash e mtime di 5.579 file nei tre pilot (originale, indicizzato, selettivo) e nella telemetria selettiva invariati durante la riconciliazione. I sorgenti correnti coincidono con lo snapshot del nuovo bundle; il manifest indicizzato precedente conserva la firma pre-edit.

## Benchmark paired dell'osservazione

Stessa configurazione economica e seed per ogni coppia: toxicity, q=0.5, seed810; override diagnostici T40/T200/T1000 e start0, non nuove repliche di valutazione. Confronto fra driver indicizzato archiviato con profiler e driver selettivo corrente, entrambi con audit indicizzato. Nove coppie complete: una T40/Model1, sei T200 (tre per modello), due T1000 (una per modello). Ordine alternato nelle ripetizioni; T1000 eseguiti in job separati, non un confronto controbilanciato ripetuto.

| modello | blocchi | ripetizioni | profiler s | selettivo s | riduzione | speedup |
|---|---:|---:|---:|---:|---:|---:|
| Model1 | 40 | 1 | 6.293 | 3.656 | 41.90% | 1.721 |
| Model1 | 200 | 3 | 31.615 | 18.269 | 42.22% | 1.731 |
| Model0 | 200 | 3 | 30.904 | 17.902 | 42.07% | 1.726 |
| Model1 | 1000 | 1 | 156.631 | 89.527 | 42.84% | 1.750 |
| Model0 | 1000 | 1 | 165.901 | 88.424 | 46.70% | 1.876 |

Mediane dei tempi effettivi per braccio, non mediana degli speedup. Timer intorno a `observe`: include simulazione, osservazione e pubblicazione contabile/receipt; non è il walltime di tutta la campagna. Native, ledger, draw, funnel e receipt normalizzata coincidono esattamente in tutte le nove coppie; hash ricalcolati sui file trattenuti e mediane ricostruite dai record.

`benchmark_T*.json` conserva tempi per coppia, ordine, parametri e hash; i tre job maggiori hanno log `/usr/bin/time` con exit 0. CPU non isolata e possibili carichi concorrenti: non è una stima di scalabilità a 13.000 blocchi, né un confronto esaustivo fra tutte le policy/mix. In particolare una sola ripetizione a T1000 non fornisce un intervallo di incertezza del tempo.

## Costo del pilot a otto worker

Pilot selettivo completo: exit 0, wall 92.69 s, massimo RSS di processo 187876 KiB (non memoria aggregata dei worker). Pilot indicizzato precedente: 125.52 s; pilot originale: 107.59 s. Riduzioni grezze dei walltime rispettivamente 26.16% e 13.85%, su esecuzioni in momenti/carichi diversi: non attribuire causalmente l'intero scarto all'osservatore.

La telemetria selettiva somma 710.218 s worker per observe/publish/copia e 0.159 s worker di audit postlettura. Somme worker, walltime e timer dei benchmark sono misure diverse e non vanno intercambiate.

## Test e review

- TDD precedente documentato nel piano: RED modulo assente e binding selettivo assente; test di selettività call/return, assenza profiler globale, identità frame, code drift, refusal e rollback hook.
- Suite completa trattenuta dopo gli ultimi edit di codice/test: **593 passed in 86.70 s**, exit 0, `E/full_suite.log`. Non rieseguita durante la ripresa perché sorgenti invariati; il parent della sessione precedente aveva inoltre osservato un successivo pass completo.
- Verifica corrente: **35 passed in 11.04 s**, exit 0, `E/resume_targeted_tests.log`; include i 19 test selettivi e i 16 test A06. Casi non vacui legacy/indexed, no-op e slippage positivi, burn LP positivo, JIT con finanziamento e fee in entrambi i token, RNG e hook ripristinati.
- Review indipendente `deleg_7e98f0e9`: PASS scoped, nessun P1/P2 riprodotto. Reviewer riporta ulteriori probe normal/zero e frame con eccezioni catturate/propagate; il parent li distingue dai propri controlli correnti.
- Ruff limitato alle regole critiche `E9,F63,F7,F82`: PASS; non è una certificazione di tutto lo stile configurato nel repository. `git diff --check`: PASS.

## Riproduzione e gate successivo

Verifica read-only ripetibile del bundle corrente:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 /home/danielemdn/miniconda3/envs/main/bin/python -m scripts.analysis.demand_mix --config configs/experiments/jedc_A06a_mix_pilot_v1.yml --output abm_results/scenarios/jedc_revision_A06_demand_mix/pilot40_selective_v1 --verify

Test focalizzati:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 /home/danielemdn/miniconda3/envs/main/bin/python -m pytest -q tests/test_selective_observer.py tests/test_demand_mix.py

`E/benchmark_selective.py` conserva il produttore dei benchmark con `--blocks {40,200,1000}`, `--repeats {1,2,3}` e `--models`. Rifiuta report e tentativi esistenti: non rilanciarlo sopra le evidenze trattenute. Anche `E/reconcile_resume.py` conserva la ricevuta conclusa e rifiuta di sovrascriverla. Per una nuova campagna di benchmark occorre una nuova root/versione con gli stessi controlli di provenienza.

Chiuso il gate di equivalenza e costo misurato dell'osservatore selettivo. Rimangono il gate di costo/budget della campagna lunga e la precisione scientifica con N=3: definire e approvare un eventuale cost probe parallelo rappresentativo a orizzonte intermedio, senza selezionare celle per segno del risultato, prima di promuovere il driver a T13000. Non basta moltiplicare i tempi T40/T200/T1000. Nessun refit dei controlli o dei mix; nessun nuovo meccanismo di elasticità noise/A06b.

Nessun commit/push, nessuna modifica ai manoscritti, nessuna chiusura del rilievo economico dei referee o di A13.
