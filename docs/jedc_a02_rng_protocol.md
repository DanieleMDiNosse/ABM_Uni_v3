# A02 — Riproducibilità e accoppiamento degli input casuali

## Stato e claim

**A02 completata nel perimetro dichiarato.** Implementazione, verifiche automatiche, esecuzioni reali e rilievi delle review riconciliati. Meccanismo indicizzato approvato con PASS scientifico circoscritto; tutti e tre i difetti di propagazione/persistenza individuati sono stati riprodotti, corretti e verificati sui percorsi effettivi. Nessun confronto economico conclusivo, nessun avvio implicito di A03.

Claim verificato sul pilot: con `rng_protocol: indexed_v1`, stesso seed e stessa specifica degli input esogeni, due policy di fee ricevono le stesse innovazioni di mercato, gli stessi arrivi/caratteristiche originarie dei trader, gli stessi draw iniziali LP, rumore di larghezza e conteggi-target LP. Gli input non sono più riallocati quando un'altra componente consuma un draw aggiuntivo. Gli eventi comuni hanno le stesse priorità casuali, non necessariamente la stessa posizione assoluta nel mempool.

Non si richiede uguaglianza di routing, eleggibilità LP, esecuzioni, quantità convertite da token1 a token0, impatto CEX, prezzi o PnL: sono endogeni. Una stessa varianza Heston può coesistere con prezzi CEX diversi dopo impatti diversi.

## Decisioni scientifiche preservate

- Default `legacy`: seed globali NumPy e Python, stesso ordine dei draw e stessa legge storica. Il protocollo nuovo è esplicito, non un cambio silenzioso dei risultati.
- Heston QE-M/128 e coefficienti A01b invariati nel pilot; nessun nuovo claim di calibrazione ETH/USDC.
- L'utente ha escluso il confronto con il processo a due regimi suggerito dal reviewer. È una scelta di perimetro, non una verifica che quel processo sia meno realistico.
- La SD resta la misura di dispersione PnL scelta dall'utente. A02 non seleziona l'accoppiamento sulla base del PnL né calcola ancora inferenza paired sulle performance.

## Inventario della casualità e chiavi

Il motore usa un solo servizio per run, `core/randomness.py:IndexedRandomness`. Non possiede generatori globali: ogni draw ricostruisce PCG64 da SeedSequence dell'indirizzo SHA-256 di JSON canonico `[protocol,seed,domain,key,distribution]`, convertito in parole uint32 little-endian. Non entrano nelle chiavi policy, nome dello scenario, PID, hash() di Python o contatori globali di consumo. Parametri della distribuzione sono registrati separatamente: indirizzo uguale non certifica input uguale se quei parametri cambiano.

| Componente | Identità del draw nel nuovo protocollo | Natura |
|---|---|---|
| Gaussiane prezzo/varianza | secondo fisico, sotto-passo; coppia varianza/prezzo indipendente | esogena, condivisa a parità di schema/substep |
| Conteggi trader Poisson | ruolo e secondo fisico assoluto | esogena |
| Direzione e log-notional trader | ruolo, secondo fisico, ordinale dell'arrivo originario | esogena anche se l'intento va al CEX o non viene accodato |
| Assegnazione ruolo LP | priorità per ID LP iniziale | esogena; numero attivi rimane quello configurato |
| Review iniziale e soglia k-out | ID LP, inclusi seed LP | esogena |
| Schedule theta, se configurato | indice originario dell'elemento della lista | esogena; non introduce un nuovo modello a regimi |
| Rumore binomiale della larghezza | blocco | esogena; larghezza finale è funzione dello stato |
| Uniforme tentativo JIT | blocco | esogena; ammissibilità e bersaglio JIT sono endogeni |
| Target-count LP Poisson | blocco e canale narrow/passive/burn | esogena, estratta anche senza eleggibili; applicazione condizionale |
| Review rinnovata LP | blocco e ID attore | condizionale: il rinnovo può avvenire in blocchi diversi |
| Scelta LP destinatario di un target | blocco, canale, ordinale target, priorità per ID candidato | condizionale: insieme candidati dipende dallo stato |
| Burn di una posizione passiva | blocco e priorità per owner/lower/upper | condizionale, senza reimpiazzo |
| Utilizzo wallet mint/recenter | identità dell'intento target o slot di posizione | condizionale; fondi e successo del mint rimangono endogeni |
| Cooldown dopo burn | identità dell'intento eseguito | condizionale |
| Ordine due-LP/mempool | blocco e identità originaria dell'evento | priorità condivise sulle intersezioni; non lista completa identica |

Il bootstrap iniziale in `core/utils.py`, la costruzione reale di `ReferenceMarket`, entrambi gli integratori e il visualizzatore del percorso di riferimento ricevono esplicitamente il servizio. `core/agents.py` e le operazioni pool non contengono sorgenti casuali proprie nell'inventario corrente. Il bootstrap statistico dei grafici in `plotting_results` è post-simulazione, resta un diagnostico legacy separato e non è parte della certificazione di input controfattuali. Gli altri campionatori del visualizzatore illustrano distribuzioni marginali, non una replay paired del simulatore. Design QMC/ricerca adattiva e la diagnostica Heston esterna alla dinamica non vengono migrati in A02: non si rivendica la conversione di ogni RNG del repository.

### Priorità e identità condizionali

Nel protocollo nuovo si ordinano uniformi IID associate a ID canonici, con ID come tie-breaker deterministico: rimuovere eventi non cambia l'ordine relativo dei restanti. L'arbitraggio rimane prima degli altri intenti; il sandwich JIT resta collegato al suo swap. L'ID di oggetto Python usato internamente dal bookkeeping JIT non entra in alcuna chiave RNG.

Le posizioni LP sono slot owner/lower/upper al momento della decisione. Il simulatore fonde i mint allo stesso range: questa identità non è una genealogia economica persistente fra policy. Si verificano solo gli input agli indirizzi comuni, non si dichiara che tutte le posizioni corrispondano. Un'identità duplicata in una stessa lista da ordinare fallisce esplicitamente invece di dipendere dall'ordine di ingestione. L'audit preliminare ha suggerito un rischio di duplicazione da mint ripetuti; il parent ha verificato il merge già esistente in `scripts/run.py` e aggiunto una caratterizzazione reale con molti target nello stesso blocco: rimane un solo slot e ogni tentativo ha una chiave distinta. Nessuna nuova genealogia o modifica alla semantica legacy è stata introdotta in risposta a quel rilievo.

## Receipt, tracce e compatibilità dei confronti

`rng_trace: false` è il default: i receipt mantengono solo conteggi e hash per dominio (memoria O(numero domini)). `rng_trace: true` conserva i record completi per il pilot; usa memoria proporzionale ai draw e non è il default per run lunghi.

Il simulatore scrive file numerati non sovrascritti `rng_receipt_N.json` e, se richiesto, `rng_trace_N.jsonl`; tutti i rami del dizionario restituito contengono `rng_protocol`, incluso l'output selettivo con `record_keys` (anche vuoto o con sola provenienza). Il runner CLI inserisce il receipt effettivo in `metadata.json`, registra i parametri RNG e include `core/randomness.py` fra gli hash del motore. Il protocollo o trace malformati sono rifiutati prima di creare artefatti nella CLI e nella chiamata diretta. `legacy` con trace indicizzato è rifiutato: non si attribuisce una certificazione nuova al vecchio flusso.

Ogni dominio ha SHA-256 dei record canonici nel loro ordine osservato di chiamata. Un hash completo è confrontabile solo se set e ordine degli indirizzi sono condivisi. I 16 domini esogeni dichiarati rimangono nella specifica anche se un canale è inattivo; l'assenza di draw non viene scambiata per un canale non configurato. Per i domini `conditional_*` si confronta invece l'intersezione degli indirizzi e i loro parametri/valori, non l'hash globale.

Prima di usare una differenza paired occorre verificare seed, versione RNG/NumPy, specifica esogena effettiva, identità dei domini e hash/tracce. Il confronto tra integratori o numeri di sotto-passi diversi NON è automaticamente accoppiato. Controllare anche parametri economici e scelta della popolazione nel disegno successivo: lo stesso input casuale non rende due esperimenti economicamente equivalenti.

Nel runner parallelo `scripts/analysis/common.py`, `indexed_v1` richiede `artifact_dir` esterno alla root temporanea ripulita: receipt e tracce sono copiati in una directory durevole univoca prima del cleanup e restituiti nel payload anche se non richiesti esplicitamente in `keys`. Il contratto vale sia in `mode='extract'` sia in `mode='paper'`; il wrapper materializzante `run_multi_seed()` accetta e inoltra `artifact_dir`. La scelta evita di cancellare silenziosamente la prova del confronto. Il protocollo legacy mantiene il comportamento preesistente; nessuna garanzia di thread safety per simulazioni legacy concorrenti nello stesso processo.

Anche il chiamante deve conservare la destinazione: proteggere dal solo cleanup del worker non basta. La fase cross-scenario di `run_paper_figures` ora usa, per `indexed_v1`, una cartella durevole univoca sotto `output_dir/rng_inputs/<model>_<fee_mode>`, conservando receipt, trace opzionali, NPZ, configurazione effettiva e sorgenti congelati, con `rng_manifest.json` ordinato per seed. Il legacy mantiene i suoi intermedi temporanei. Non si estende questa certificazione alle fasi microstructure/block-size o agli altri runner di sweep: prima di usarli per inferenza paired va verificata anche la persistenza nei rispettivi consumer.

## Evidenze eseguite

### Baseline pre-edit e compatibilità legacy

Prima delle modifiche sono stati conservati sorgenti e output del checkout A01b per due seed (10/11) e due policy (static/volatility_cex), scenario ridotto con LP attivi/passivi, arrivi, JIT e QE-M/128. Dopo le modifiche, tanto il default quanto `rng_protocol=legacy` esplicito riproducono **tutti i campi scientifici restituiti e gli stati finali NumPy/Python esattamente**, non solo alcuni PnL.

Root `abm_results/scenarios/jedc_revision_A02_rng/baseline_before_indexed_20261028/`: `pre_edit_sources.json`, snapshot, configurazione completa, quattro pickle locali prodotti in questa sessione, hash e `legacy_equivalence.json`. I pickle sono record locali fidati, non input da caricare da fonti esterne. Questa verifica riguarda il checkout fotografato, non attribuisce output storici a HEAD.

### Pilot a due policy

Comando e disegno: `configs/experiments/jedc_A02_rng_audit.yml`, sorgente `configs/scenarios/jedc_revision_A02_rng_pilot.yml`; 12 blocchi da 5 s, due seed, policy static/volatility_cex, entrambi i protocolli: **8 run**, di cui 4 indicizzati.

Root selezionata finale: `abm_results/scenarios/jedc_revision_A02_rng/audit_final_v4/`. Le root precedenti restano record delle rispettive versioni e non vengono sovrascritte. Il nuovo summary coincide esattamente con quello precedente; gli hash dei 16 sorgenti/input finali coincidono con lo snapshot congelato nel nuovo run, incluso il consumer delle figure.

- **37181 record di draw indicizzati** verificati: hash/conteggi per dominio, ricostruzione indipendente degli indirizzi PCG64 e copertura esatta di secondi/sotto-passi e mark di ogni arrivo originario.
- Tutti i domini esogeni coincidono fra policy a seed fissato, con stessa specifica effettiva.
- **2464 indirizzi condizionali comuni** verificati con parametri e valori coincidenti.
- Legacy seed 10: prima innovazione di mercato diversa all'ordinale 10240, corrispondente al **secondo fisico 40** (indicizzazione da zero). Seed 11: nessuna divergenza delle gaussiane di mercato osservata nei 60 s provati. Non si generalizza l'allineamento di un singolo seed a una proprietà garantita del protocollo.
- I valori endogeni divergono sotto indexed_v1: per seed 10, per esempio, gli smart-router hanno 26 CEX/2 DEX execution con static contro 24 CEX/4 DEX con volatility_cex. È comportamento consentito, non perdita degli input esogeni.
- `summary.csv` raccoglie i risultati dei run solo per diagnostica; **non** si inferiscono superiorità, significatività o ranking dal pilot.

Il driver `scripts/analysis/audit_rng_pairing.py` congela sorgenti/config prima dei run, verifica che non cambino durante l'esecuzione e scrive snapshot, configurazioni effettive, tracce legacy, receipt indicizzati, hash, versioni e tabella unica. `--verify` rilegge il bundle; gli hash sono prove di integrità, non autenticazione contro riscrittura coordinata. Il controllo non certifica automaticamente ogni combinazione di parametri futura.

Costo osservato del pilot completo finale: **7.40 s wall**, picco RSS **216128 KiB**, exit 0. Log e `/usr/bin/time -v` in `execution_final_v4/`.

### Seriale/processi e test

Probe reale finale conservato in `parallel_check_final_v4/`, script e log in `execution_final_v4/`: due seed eseguiti serialmente e con ProcessPoolExecutor a due worker. Prezzi CEX/DEX, fee e PnL LP richiesti coincidono esattamente; tutti gli hash dei domini coincidono; receipt e tracce restano leggibili dopo il cleanup. Il probe include output selettivo, worker paper diretto/processi e wrapper materializzante, tutti con trace attiva e disattiva. Artefatti NPZ paper seriali/paralleli riconciliati campo per campo. Riletti e verificati **54 file durevoli**. Costo probe esteso: 11.42 s wall, RSS 165436 KiB, exit 0. Non è una certificazione dei thread o dei tempi di esecuzione. Le root precedenti restano archiviate.

Il vero CLI `run_paper_figures` è stato inoltre eseguito con due seed, Model0/static, fasi microstructure/block-size escluse, trace ON e OFF e tutte le destinazioni fuori da `paper/`: root `paper_cli_final_v4_on/` e `paper_cli_final_v4_off/`. Dopo la chiusura del processo e dei contesti, il parent ha riletto i receipt e verificato **20/18 file di evidenza** rispettivamente, senza perdita al cleanup. Ogni invocazione ha prodotto cinque HTML e cinque PNG di smoke, non risultati promossi al manoscritto. Tempi 11.86/10.96 s, RSS 273604/273368 KiB, exit 0. Riconciliazione in `execution_final_v4/artifact_reconciliation.json`.

Test automatici comprendono: extra draw irrilevante, divieto di chiamare RNG globali dal nuovo simulatore, priorità invarianti su sottoinsiemi invertiti, chiavi non valide, duplicati, normale/Poisson sanity, clock mercato per GBM/Euler/QE-M, trace on/off, ripetibilità, YAML/CLI reale e rifiuto anticipato, persistenza post-cleanup e seriale/processi, audit completo e manomissione di un file.

Suite: **332 test passati** nel checkpoint canonico `pytest`, Conda main; incluse sette regressioni degli adapter, due del ciclo di vita del runner figure e la caratterizzazione degli slot di posizione. Nessuna modifica ai produttori dopo il pilot finale conservato. Ruff sui moduli/test nuovi e sulle righe modificate dei file esistenti: nessun nuovo rilievo; i file esistenti mantengono debito statico preesistente. `git diff --check` passato. Baseline A00: **75 file / 8 oggetti** verificati offline intatti. A01b rimane un archivio del proprio snapshot: non si pretende uguaglianza dei suoi hash col nuovo codice.

### Review dell'implementazione: difetti e correzioni

La review scientifica ha verificato il meccanismo indicizzato su sei policy, ma ha correttamente negato PASS dell'intero contratto per due P2: il ramo selettivo di `simulate()` ometteva il receipt, rompendo il worker paper; il wrapper `run_multi_seed()` non inoltrava una destinazione durevole. Il parent ha riprodotto entrambi con sette casi RED, restituito la provenienza in tutti i rami e aggiunto il pass-through della destinazione, senza cambiare le serie economiche o la legge dei draw. Il follow-up indipendente ha confermato PASS circoscritto di entrambe le correzioni, trovando un terzo P2 nel ciclo di vita del chiamante figure: la TemporaryDirectory cancellava comunque le evidenze. Riprodotto con due test RED attraverso il vero main e process pool; corretto con persistenza della fase cross-scenario. I test sono GREEN e il parent ha verificato anche il vero CLI completo di rendering ON/OFF, con readback dopo la sua terminazione. Tutti i rilievi sono riconciliati; non viene attribuito alla review un PASS indipendente del terzo fix, verificato direttamente dal parent.

Pilot e probe sono stati rieseguiti nelle root finali sopra. L'equivalenza legacy pre/post-edit è registrata in `execution_final_v2/legacy_equivalence.json`; è stato verificato che core, simulatore e helper siano byte-identici fra quel controllo post-fix e il bundle finale v4. Sono cambiati soltanto consumer figure e inventario del relativo sorgente, non i produttori della dinamica.

Un receipt RNG descrive il protocollo e la specifica degli input condivisi, non è un manifesto completo dell'esperimento economico. Configurazione completa, sorgenti/versioni e artefatti devono accompagnarlo: qui sono congelati nel bundle di audit e aggiunti dalla CLI, non inferiti dal solo receipt del worker.

## Riprodurre

Dalla root, ambiente Conda main sul PATH:

    python -m scripts.analysis.audit_rng_pairing --config configs/experiments/jedc_A02_rng_audit.yml --output abm_results/scenarios/jedc_revision_A02_rng/NEW_audit
    python -m scripts.analysis.audit_rng_pairing --config configs/experiments/jedc_A02_rng_audit.yml --output abm_results/scenarios/jedc_revision_A02_rng/audit_final_v4 --verify
    python -m scripts.run --config configs/scenarios/jedc_revision_A02_rng_pilot.yml
    pytest -q

La prima root deve essere nuova; il verificatore controlla il bundle nominato, non seleziona implicitamente `NEW_audit`. Per runner multi-seed indicizzati, fornire `artifact_dir` durevole esterno a `tmp_root`; le root dei due non devono coincidere o essere annidate in senso distruttivo. Il comando CLI semplice crea una nuova run directory come gli altri scenari.

## Limiti rimasti e prossima scheda

A02 rende verificabile un confronto paired di input esogeni sotto la specifica dichiarata. Non corregge tassi di arrivo, semantica Bernoulli/Poisson o conversione dei clock: sono A03. Non definisce ancora estimandi, campioni e incertezza per PnL, né risponde al ruolo economico di Heston: dipendenze successive A04/A05. Nessun nuovo risultato per il manoscritto è rivendicato.
