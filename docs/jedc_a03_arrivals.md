# A03 — Arrivi, intenti e unità temporali

## Stato e domanda scientifica

**A03 completata nel perimetro di audit meccanico e documentale.** Review storico/prosa e review scientifica del driver riconciliate; un difetto del verificatore corretto test-first e pilot rigenerato. Nessun cambiamento della dinamica o dei default del simulatore, nessuna modifica del manoscritto o degli asset storici, nessun avvio di A04. L'integrazione editoriale delle correzioni proposte resta esplicitamente differita alla futura revisione del manoscritto.

Il punto R2.13 non richiede di trasformare un Poisson in Bernoulli: richiede di descrivere quale processo è effettivamente campionato e quale quantità viene contata. Il codice corrente campiona i trader ogni secondo e i target LP una volta per blocco. Routing, eleggibilità ed esecuzione sono passaggi successivi, non la stessa variabile casuale.

## Convenzioni e tabella delle semantiche

B è `block_time`, intero maggiore di 1 nel runner mempool attuale (`scripts/run.py:2195–2200`); ogni micro-step rappresenta un secondo. T è il numero di blocchi, quindi l'orizzonte fisico è T*B secondi. I sotto-passi Heston sono interni alla diffusione e non aggiungono arrivi.

Il loader YAML (`core/utils.py:571–634`) completa le chiavi opzionali dalla firma di `simulate`, non converte tassi. La conversione avviene nel runner (`scripts/run.py:2275–2395`). Una chiave `*_per_second` non nulla ha precedenza sulla corrispondente `*_per_block`, anche quando vale zero. Il fallback legacy resta identificabile. I parametri legacy sono tuttora analizzati prima dell'override; non si promette che valori legacy malformati siano ignorati.

| Parametri | Unità configurata | Distribuzione effettiva | Momento | Cosa conta / vincoli |
|---|---|---|---|---|
| `smart_trades_per_second`, `noise_trades_per_second` | tentativi/s | Poisson(lambda) per micro-step; somma nel blocco Poisson(B*lambda) | ogni secondo, prima della diffusione di quel micro-step | arrivi originari; possono diventare no-op, smart CEX immediato o swap DEX accodato |
| `smart_trades_per_block`, `noise_trades_per_block` | tentativi/blocco | Poisson(Lambda/B) per micro-step; somma Poisson(Lambda) | stesso loop | fallback quando il rispettivo tasso/s è None; stessa cifra numerica non significa stessa intensità fisica |
| `narrow_mints_per_second`, `passive_mints_per_second` | target/s | Poisson(B*lambda), NON B chiamate per secondo | una volta per blocco | attività di LP già esistenti, non nuovi agenti; richiede candidati due/non in cooldown; scelta con reinserimento, quindi più mint allo stesso LP possibili |
| `narrow_mints_per_block`, `passive_mints_per_block` | target/blocco | Poisson(Lambda) | una volta per blocco | stessi vincoli; fallback per componente |
| `passive_burns_per_second` / `passive_burns_per_block` | target/s / target/blocco | Poisson(B*lambda) / Poisson(Lambda) | una volta per blocco | selezione senza reinserimento di slot posizione eleggibili; numero accodato min(target, slot disponibili) |
| `tau_seconds` | secondi nominali del tempo geometrico | G ~ Geometric(p), p=min(1,1/tau_seconds) | inizializzazione e rinnovo quando due; eleggibilità controllata solo al confine di blocco | il contatore scende di B; non un Poisson di nuove revisioni né un'attività continua ogni secondo |
| `tau` | blocchi nominali del tempo geometrico | G ~ Geometric(1/tau) | stesso confine, contatore scende di 1 | fallback; cooldown e coorti limitano ulteriormente l'attività |
| `p_jit` | probabilità di tentativo/blocco | indicatore uniforme < p_jit | pianificazione JIT per blocco | una sola opportunità sul maggiore swap accodato; richiede JIT abilitato e swap, poi liquidità/profitto; non Poisson né successo garantito |
| TP/SL, recenter, arbitraggio | soglie/stato | non sono conteggi Poisson di arrivo | LP due / arbitraggio per replay | TP/SL solo LP non passivi; recenter condizionato allo stato; un intento arb per blocco può essere no-op |

### Conteggio Poisson e indicatore Bernoulli

Se N ~ Poisson(lambda*Delta), allora I(N>=1) ~ Bernoulli(1-exp(-lambda*Delta)). L'indicatore perde l'informazione di arrivi multipli: il parametro Bernoulli non è lambda*Delta salvo approssimazione di eventi rari. La somma di B indicatori è Binomiale(B,1-exp(-lambda)) nel caso di micro-step indipendenti da un secondo; NON coincide con la somma dei conteggi Poisson, che è Poisson(B*lambda) e può superare B. Il parametro di un Poisson è un'intensità/media, non una probabilità vincolata a [0,1].

### Vincoli e clock LP

Il protocollo legacy esegue i draw LP solo quando ci sono candidati/slot e il tasso è positivo. Quando mancano, il draw è **non eseguito**, non un target Poisson osservato uguale a zero. `indexed_v1` estrae i tre target potenziali a ogni blocco, anche con media zero e senza candidati; l'applicazione resta endogena. Il driver conserva tutte e due le semantiche senza spostare draw o decisioni.

Mint target non significa mint riuscito: disponibilità di cassa, conversioni, operazioni precedenti e tolleranze possono impedire un mint. Burn passivi sono capped agli slot owner/range disponibili al scheduling, non a una genealogia di posizioni. TP/SL e recenter sono contabilizzati separatamente dai target Poisson; `recenter_exec` indica completamento secondo il contatore del runner, non prova di assenza di cambiamenti parziali quando il remint fallisce.

Il clock `tau_seconds` è discretizzato ai blocchi e riparte al confine della review, senza conservare l'overshoot. In assenza di cooldown, se si estrae G geometrico in secondi, l'intervallo osservato in blocchi è ceil(G/B), con probabilità di review per blocco 1-(1-p)^B e intervallo medio B/[1-(1-p)^B] secondi. Non è in generale uguale a tau_seconds. Per tau_seconds<1 il p è saturato a 1. Cooldown e altri vincoli richiedono ulteriore qualificazione; perciò il pilot non dichiara invarianti gli eventi LP al variare di B. Riferimenti: inizializzazione `scripts/run.py:2579–2587`, aggiornamento `4962–4983`, cooldown `3435–3440`.

### Funnel osservato

Per ogni blocco e classe trader il driver verifica:

    arrivi = intenti DEX accodati + esecuzioni CEX immediate + no-op prima della coda
    intenti DEX accodati = esecuzioni DEX + no-op dopo la coda

Le esecuzioni smart CEX avvengono durante l'intake e applicano subito impatto: non tutti i trader attendono il replay DEX. Il no-op prequeue include notional sottofluito a zero o quote non positive; il postqueue include slippage e altre condizioni senza scambio. Non si etichettano tutti i no-op come rigetti per slippage; i totali nativi di slippage sono conservati e confrontati col limite dei no-op postqueue.

I contatori LP `*_queued` e `*_exec` separano target, selezione ed esito. `passive_burn_slots` è la disponibilità al scheduling; le colonne candidate/slot aggregate di summary sono somme di disponibilità per blocco, NON persone/posizioni distinte. Un LP può comparire in più blocchi.

## Metodo diagnostico e garanzie

Nuovo driver isolato `scripts/analysis/audit_arrivals.py`, con test `tests/test_arrival_audit.py`. Nessuna modifica a `scripts/run.py`, al core o ai runner scientifici preesistenti.

- Wrapper di `np.random.poisson` e `IndexedRandomness.draw` registrano argomenti e valore originale senza estrazioni aggiuntive o sostituzioni. I cinque siti legacy sono localizzati dal sorgente e l'audit fallisce se la loro forma cambia.
- Un profiler CPython legge il mempool prima del replay e gli incrementi del contatore di esecuzione per classificare mint/burn/recenter. Non modifica stato economico o chiavi RNG. Uso monoprocesso; non è una nuova API di telemetria o una promessa di thread safety. Rifiuta un profiler già attivo e ripristina gli hook in caso di errore.
- Equivalenza strumentato/non strumentato verificata per output scientifici light e stati finali NumPy/Python, sia legacy sia indexed. Il driver è deliberatamente riferito alla forma di questo simulatore, non un osservatore generico di altre versioni.
- Il manifest congela prima dei run sorgenti, scenario base, disegno, configurazioni effettive, seed, versioni e HEAD; receipt indexed restano durevoli. L'output è nuovo e non sovrascrivibile.
- `--verify` rilegge hash, popolazione dei run, configurazioni/rate effettivi, clock, draw e funnel; ricostruisce summary da blocks e confronta i contatori nativi. Test avversari rifiutano anche summary, seed e domini alterati con hash aggiornati. Hash significano integrità, non autenticazione contro riscrittura coordinata.

## Disegno e risultato del pilot

Configurazioni: `configs/scenarios/jedc_revision_A03_arrivals_pilot.yml` e `configs/experiments/jedc_A03_arrivals_audit.yml`. Scenario static fee, mercato GBM per isolare l'audit degli arrivi, JIT disabilitato; non una rivalutazione economica del modello né alternativa approvata per il manoscritto.

48 run: protocolli legacy/indexed, chiavi per secondo/per blocco, B=2/5/10 secondi, seed10–13, orizzonte comune 600 secondi/run. La modalità per blocco usa gli stessi valori numerici della modalità per secondo **nelle rispettive unità**: è un contrasto delle semantiche, non un confronto a uguale intensità fisica.

Root finale: `abm_results/scenarios/jedc_revision_A03_arrivals/audit_final_v2/`. Il primo `audit_20261029/` resta record pre-correzione del verificatore, non viene sovrascritto. Draw, blocchi, summary e risultati dei gate finali coincidono esattamente con quel primo pilot; la sorgente del verificatore finale è congelata nel nuovo bundle.

- 80.553 draw Poisson realmente osservati; 7.680 blocchi riconciliati.
- Tutti i controlli di clock, tasso, disponibilità LP e conservazione del funnel passati.
- 42 gate di momenti valutati, tutti passati. Si confrontano media e varianza dei conteggi **potenziali per blocco**, mai delle esecuzioni. Campioni raccolti per protocollo/unità/B/classe; si escludono i campioni LP legacy selezionati endogenamente. Non si assume indipendenza fra gate: con indexed gli stessi input trader per secondo sono riusati fra B.
- Gate predefiniti: almeno 30 blocchi; tolleranza media 6*sqrt(lambda/n); tolleranza varianza campionaria (ddof=1) 6*sqrt(lambda/n+2*lambda^2/(n-1)). La seconda formula usa il quarto momento centrale del Poisson. Sono sanity check, non calibrazione empirica né limite uniforme d'errore. Non sono le barre SD dei PnL.
- Esempio indexed/smart, chiavi per secondo: media teorica per blocco 1.2/3/6, osservata 1.10833/2.77083/5.54167 rispettivamente a B2/5/10. Con chiavi per blocco media teorica sempre 0.6, osservata 0.54667/0.58333/0.63333. Sono osservazioni Monte Carlo entro i gate dichiarati, non valori teorici esatti.
- Funnel totale, descrittivo dell'intera matrice: smart 10.521 arrivi, 3.878 accodati DEX, 6.605 CEX immediati, 38 no-op prequeue, 3.878 DEX eseguiti; noise 10.569 arrivi, 10.552 accodati, 17 no-op prequeue, 10.550 eseguiti e 2 no-op postqueue. Questi aggregati mescolano intenzionalmente i disegni per verificare contabilità, non stimano un effetto B.
- Mint narrow: 5.334 accodati ma 1.863 completati; mint passivi 5.506/3.873; burn passivi 3.512/3.512. Dimostrano che chiamare i target «esecuzioni Poisson» sarebbe scorretto.

Costo finale osservato: 50.47 s wall, massimo RSS 297424 KiB, exit 0. Log, risorse e riconciliazione in `execution_final_v2/`. Tutti i 13 sorgenti/input congelati coincidono con la versione corrente al readback. I dieci sorgenti del core e del simulatore sono byte-identici a quelli verificati in A02. Nessun output promosso al paper.

### Review scientifica e correzione del verificatore

La review `deleg_f6d39633` conferma l'osservazione del vero simulatore, le conversioni, il funnel trader, la distinzione LP legacy/indexed e le formule dei gate Poisson. Ha trovato un P2 riprodotto: il vincolo `0 <= exec <= queued` era verificato solo per narrow mint, passive mint e passive burn, non per active burn e recenter, benché anche questi fossero esportati. Un bundle con esecuzioni non-Poisson portate a1000, code a0 e summary/hash aggiornati veniva accettato.

Il parent ha osservato due test RED sul difetto, poi applicato un unico controllo a tutte e cinque le coorti LP. I casi avversari sono GREEN; un test positivo esercita separatamente i burn TP/SL attivi con soglie zero, senza confonderli con i target passivi. Le 41 verifiche focalizzate del nuovo audit e dei test arrivi preesistenti passano. La suite completa finale, comando canonico ed esito sono registrati in `execution_final_v2/checkpoint.json`; Ruff sui due nuovi file e `git diff --check` passati. Non viene attribuito alla review un PASS indipendente sul fix successivo, verificato direttamente dal parent.

Nel pilot finale sono controllati 38400 vincoli di esecuzione LP: active burn0/0 e recenter802/801 (accodati/completati). Il pilot non esercita burn attivi positivi, coperti dal test dedicato. Il recenter non completato può avere già eseguito il burn: il contatore non certifica atomicità. I gate sui primi due momenti non dimostrano indipendenza o la distribuzione completa. Baseline A00 riletta intatta (75file/8oggetti); bundle A02 verificato offline intatto.

## Riconciliazione testo/storia

Review storico/prosa `deleg_54b14fb9` riconciliata dal parent mediante rilettura dei manoscritti e `git show` del sorgente storico. **R2.13 è confermato: non è soltanto un cambio di simbolo.** Il manoscritto sottomesso resta immutabile; qui si conserva la correzione proposta, senza attribuire automaticamente al codice corrente i risultati storici.

| Discrepanza | Testo sottomesso / di lavoro | Correzione sostenuta dal codice |
|---|---|---|
| Bernoulli/binomiale | `paper/ABM_JEDC.tex:1187–1200`, `paper/ABM_paper.tex:1143–1156`; le tabelle parlano invece di intensità Poisson | Conteggi Poisson trader per micro-step, senza limite di un arrivo; l'indicatore di almeno un arrivo è un oggetto diverso |
| Grain LP | stesso paragrafo include mint/burn fra gli arrivi per micro-step | Target per blocco su agenti/posizioni esistenti; eleggibilità, selezioni ripetute dei mint e cap dei burn passivi; TP/SL separati |
| Arrivi uguali a operazioni che generano fee | `paper/ABM_JEDC.tex:1987–1988`, `paper/ABM_paper.tex:1933–1934` | Crescita lineare della media dei target a tasso per secondo fissato, non garanzia su scambi DEX, azioni LP o fee realizzate |
| Review in secondi ma frazione per blocco 1/tau | `paper/ABM_JEDC.tex:973–974,1472`, `paper/ABM_paper.tex:929–930` | Dichiarare unità e verifica ai confini dei blocchi; con tau_seconds la probabilità senza cooldown è 1-(1-p)^B |

L'oggetto Git `95b88ea3e838de999d0813b736b3d636b6fceb36` è presente. Nel suo `scripts/run.py`, le righe2124–2135 e2191–2198 effettuano già le conversioni secondo/blocco;4340–4348 campionano Poisson per i trader;4369–4384 e4469–4499 campionano target LP condizionati alla disponibilità, con cap burn e reinserimento per mint;2388–2393 e4306–4320 distinguono i clock review secondo/blocco. La discrepanza Bernoulli/Poisson precede dunque `indexed_v1`. Non si retroattribuisce alla baseline la generazione incondizionata dei target indicizzati. Questa evidenza certifica la semantica del sorgente recuperato, **non** quale configurazione abbia prodotto ogni figura storica.

Hash del sorgente storico completo, estratti con intervalli di riga, comando di estrazione e hash dei due manoscritti letti sono conservati in `execution_20261029/historical_source_reconciliation.json`.

### Testo sostitutivo proposto, non applicato al manoscritto

Ogni blocco contiene B micro-step di durata Delta=1 secondo, per una durata complessiva D=B*Delta. Per ciascuna classe di trader e, il simulatore estrae a ogni micro-step un conteggio Poisson di opportunità con media lambda_e*Delta; il conteggio potenziale per blocco è pertanto Poisson con media lambda_e*D. Le opportunità non coincidono necessariamente con intenti DEX o scambi eseguiti, poiché intervengono controlli di validità, routing immediato al CEX e vincoli di esecuzione. Per gli LP, i target di nuovi mint e burn passivi sono invece campionati una volta per blocco, con media lambda_e*D, e assegnati ad agenti o posizioni esistenti eleggibili. I mint consentono selezioni ripetute dello stesso LP; i burn passivi sono limitati dalle posizioni disponibili. I burn attivi TP/SL e i ricentramenti seguono regole separate. Nel protocollo RNG legacy i draw LP sono effettuati soltanto in presenza di candidati; in indexed_v1 i conteggi potenziali sono generati indipendentemente dalla loro disponibilità. I parametri legacy espressi per blocco mantengono fissa la media per blocco e sono sovrascritti dai corrispondenti parametri per secondo, quando presenti. I clock di review LP possono essere espressi in secondi oppure, nella configurazione legacy, in blocchi; la loro scadenza è controllata ai confini dei blocchi. La crescita lineare con la durata del blocco riguarda quindi i target potenziali a intensità per secondo costante, non necessariamente gli intenti, le esecuzioni o le fee realizzate.

Questa proposta chiude la diagnosi descrittiva di R2.13, non l'integrazione editoriale: il paragrafo, la tabella delle unità, la frase sul clock LP e l'interpretazione del block-time andranno sincronizzati nella futura revisione autorizzata. Non si cambia il processo per adattarlo al paragrafo errato.

## Riprodurre

Dalla root con ambiente Conda main:

    python -m scripts.analysis.audit_arrivals --config configs/experiments/jedc_A03_arrivals_audit.yml --output abm_results/scenarios/jedc_revision_A03_arrivals/NEW_audit
    python -m scripts.analysis.audit_arrivals --config configs/experiments/jedc_A03_arrivals_audit.yml --output abm_results/scenarios/jedc_revision_A03_arrivals/audit_final_v2 --verify
    pytest -q tests/test_arrival_audit.py tests/test_pool_and_simulation.py

Usare una nuova root per ogni esecuzione; per il solo readback usare --verify. Prima di studi economici su B restano necessari il contratto contabile A04 e il disegno economico pertinente; A03 verifica la meccanica, non l'invarianza economica del block time.
