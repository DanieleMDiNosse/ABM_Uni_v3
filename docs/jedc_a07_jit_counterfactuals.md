# A07 — JIT counterfactuals: implementazione e gate

## Stato corrente

### T7 minimo concluso — compute/verify/readback e review economica PASS scoped

Dopo il consuntivo del pilot, l'autore ha autorizzato separatamente le18run
T13000/start3000 con seed1010–1012. Nuova config
`configs/experiments/jedc_A07_jit_long_v1.yml`, due worker conservativi, nessun
refit o cambiamento economico. Gate esatto RED1→GREEN;116test mirati passati
in59.16s. Review abilitazione APPROVED scoped, supervisore riconciliato e
default RSS corretto RED→GREEN; suite finale774passed in182.47s, Ruff/whitespace
puliti. Job `proc_6bd69e3c2747` concluso exit0:18/18run e216righe replica,
compute10684.5747s,verify30.1394s.343file invariati in hash/mtime dopo verify.
Parent ha autenticato10tabelle/108raw/27sorgenti/51dipendenze storiche,
ricostruito endpoint e statistiche paired; nessun discendente vivo.
H ordinary medio off→on:toxicity147.1823→81.8682,matched95.9542→61.4097,
static1002875.7400→1443.1195. Gtox−matched51.2281→20.4586;
E30.7695(SD9.7010,MCSE5.6009), frazione descrittiva60.0638%, segni positivi
in tutti i tre seed. Vantaggio sul matched ridotto, non annullato;
nessuna raccomandazione statica basata su solaH. Review indipendente
`deleg_f4ce7def` PASS scoped, report letto e hash receipt/10CSV autenticati;
E16/B27 e C09 raccordati in A13/sintesi,28ID preservati. Ultima suite richiesta
774passed in183.15s senza cambiamenti del producer. Esperimento minimo chiuso;
non chiusura generale A07/A13 o paper aggiornato.
Raccordo corrente di tutte le viste documentali in
`abm_results/provenance/jedc_documentation_reconciliation_A07_v1/`;
ricevute e snapshot storici preservati, non riscritti per i nuovi hash delle note.
Preflight18job/27sorgenti/51inputstorici,532/534fileprotetti identici e due sole
modifiche previste driver/test; nuova root lunga creata e manifest18celle/27hash
riletti e verificati. Stato operativo e
limiti prudenziali: `docs/jedc_a07_long_execution.md`. Le chiusure seguenti
restano cronologia: i loro divieti di lungo sono superati da questa nuova
autorizzazione, non erano autorizzazioni implicite contenute nel pilot.

### T5 completato — pilot T200/start40, lungo non avviato

L'autore ha approvato il pilot6celle dopo lo smoke. Abilitato lo scope esatto `pilot_200_40_v1`, Model1/qnoise=.5, tre policy×off/on, seed1009 e2worker; nuova configurazione `configs/experiments/jedc_A07_jit_pilot_v1.yml`. Nessun cambiamento al motore, ai controlli congelati o agli estimandi. Test gate RED→GREEN,92mirati e **747test completi passati in165.88s** con Python3.11 dell'ambiente main; Ruff/whitespace puliti. Una precedente invocazione con Pythonbase3.13 ha dato6fallimenti di ambiente/versione, seguita da34regressioni pertinenti e suite main tutte verdi, senza patch per nasconderli.

Review circoscritta all'abilitazione `deleg_80a05d39` scopedAPPROVED, hashverificati dal parent; **pilot6run eseguito**, compute→verify→resume exit0,175file bundle invariati in hash/mtime. JIT positivo in tutte le tre policy on e fee in entrambi i token:10/12/80bundle lifetime,8/8/60post-burn-in. H ordinary off→on:toxicity2.233147→1.802993, matched2.360568→1.918602, static100bps35.417834→14.594099 token1. Gtox−matched già negativo,−0.127421→−0.115609: non è prova di erosione di un vantaggio e la percentuale resta null. N1, nessuna conclusione lunga. Report e limiti: `docs/jedc_a07_jit_pilot.md`.

Provenienza/readback `abm_results/provenance/jedc_A07_pilot_200_40_v1/`, risultati `abm_results/scenarios/jedc_revision_A07_jit/pilot_200_40_v1/`. Compute55.834732505027205s, verify2.0513026310363784s, resume2.581270601018332s; piccoRSS aggregato campionato497.66MiB, bundle13.60MiB. Non sono un'ETA o un budget garantito a13000blocchi. Il vecchio smoke resta intatto con i suoi sorgenti: l'aggiunta dello scope cambia il producer hash, non si aggiorna il suo manifest. La verifica live di un bundle richiede ancora codice compatibile; il readback storico non viene falsamente ricertificato col nuovo producer.

Alla chiusura del pilot la campagna lunga non era ancora autorizzata; il gate autore è stato successivamente superato come registrato in T7 sopra, senza nuova calibrazione o rilancio A06a. Le note T1–T4 seguenti sono la chiusura storica della fase tecnica; i vincoli "pilot non autorizzato" descrivono quel momento, superato dall'autorizzazione T5.

**T1–T4 completate e verificate nel perimetro tecnico.** Ultima suite canonica: **733 test passati in163.10s**, exit0, evidenza passed/full. Mirati78pass, Ruff sui quattro file nuovi e `git diff --check` puliti. Review scientifica scoped PASS; findingMEDIUM CSV corretto RED2→GREEN2 e chiuso nel follow-up. Review qualità: findingMEDIUM symlink corretto RED4→GREEN4 e chiuso/APPROVED scoped nel follow-up. Parent ha letto entrambi i follow-up e confrontato le identità di codice/test; nessun sorgente modificato dopo l'ultima suite e lo smoke.

Smoke CLI reale completato: sei celle, T16/start4/seed1009, due worker; compute→verify→resume tutti exit0. Readback indipendente delle72righe replica, identità contabili, quote fee e contrasti riuscito. **175file del bundle identici in hash e mtime dopo verify/resume**,178file della baseline pre-implementazione invariati. Receipt finale `abm_results/provenance/jedc_A07_implementation_v1/completion_readback.json`; checkpoint autorevole `implementation_checkpoint.json` nella stessa directory. **Nessun pilot economico T200 e nessuna campagna lunga autorizzati/eseguiti.** A07 economica rimane aperta; il prossimo gate è il pilot separato.

Piano autorevole: `.hermes/plans/2026-11-04_104622-A07-jit-minimo-e-perimetro-A11.md`. Baseline e checkpoint implementativi: `abm_results/provenance/jedc_A07_implementation_v1/`. L'implementazione non modifica `core/`, `scripts/run.py`, i guard A05/A06 o il manoscritto.

## Domanda scientifica e perimetro

A07 confronterà il vantaggio della price-gap (`toxicity`, oracle-assisted) rispetto a due costanti A05 congelate, con JIT spento e acceso. Il trattamento include gli effetti endogeni di prezzi, routing e attività; non isola la redistribuzione di un monte-fee fisso, il puro timing a parità di informazione, né il contributo causale del solo routing. Non confronta un AMM oracle-centered di re-pegging non implementato: A11/R2.5 non vengono dichiarate chiuse.

Il driver abilita una matrice tecnica piccola (2..16blocchi/burn-in positivo) e il pilot separato esatto T200/start40/2worker; entrambi Model1, qnoise=.5, tre policy, off/on e seed1009. Tutte le sei celle sono obbligatorie. Config tipo, modello, mix, policy, seed, orizzonte, worker e baseline sono validati prima di creare output. Il seed è l'unità di replica: LP, blocchi, swap e coorti non aumentano N.

Disegno lungo separatamente autorizzato: T13000/start3000, seed1010/1011/1012,18run,dueworker. Il driver abilita soltanto questo scope lungo esatto e conserva smoke/pilot; rifiuta relabeling di altri orizzonti, mix, modelli o seed. Metadata `long_campaign_run=true`, `economic_pilot_run=false`, senza certificare chiusura della review economica. Il pilot non conteneva autorizzazione implicita del lungo.

## Controlli e ambiente

- `toxicity`: parametri A05, nessun fit su A07.
- `matched_toxicity`: fee costante0.0005572202735677404 per Model1, congelata sulla calibrazione A05, non sul mondo JIT.
- `static_100bps`: riferimento max-PnL A05, non raccomandazione economica o ottimo congiunto PnL/share.
- Off: p_jit=0,N_jit=0. On: p_jit=1,N_jit=3. N_jit positivo è un enable knob del singleton, non tre searcher. Il tentativo non garantisce un bundle profittevole.
- Entrambi: cap locale liquidity_perc_jit=.9, flash fee=.0001. Il cap non è quota dell'intero pool o delle fee dello swap.
- Tutti gli altri parametri del builder sono identici entro coppia, salvo i percorsi di cella; Model1=100ordinari con metà passivi, arrivi smart/noise .16/s ciascuno, block_time5s, QE-M128/indexed_v1 e regole di routing originali.

JIT inventory-aware/atomico è un prerequisito già verificato separatamente, non implementato di nuovo da A07. Settlement CEX al midprice pre-impatto; niente nuovo gas/spread/aste/concorrenza. Vedere `docs/jedc_jit_objective_atomicity.md`.

## Bridge storico esplicito, non indebolimento della provenienza

`scripts/analysis/jit_counterfactuals.py:historical_inputs` è un lettore distinto dai validatori A05/A06 che esigono producer corrente. Accetta esclusivamente manifest A05 e closure/readback pin hash, più manifest/verification A06a pin. Verifica15sorgenti A05 congelati, grafi degli artefatti di closure e22dipendenze della copia baseline A06a; richiede freeze A05/A06a byte-identico. Ricostruisce il freeze dalle36righe calibration/ordinary/analysis_window e le stesse funzioni correnti, senza calibrare nulla di nuovo.

I parametri sono recuperati dal YAML e dai default letterali dell'AST archiviato usando `_frozen_base`, **senza importare/eseguire Python congelato**. Il builder A05 archiviato viene ispezionato per i gate JIT a zero; la diversa identità di `scripts/run.py` odierno non invalida economicamente un trattamento allora spento. I nuovi file di provenienza dichiarano historical_producer_equals_current=false e registrano producer A07 completo in namespace separato, inclusi core/jit.py e codice di analisi. Non si riscrivono manifest, freeze o ricevute storiche.

Questo bridge valida l'evidenza di controlli conservata e il raccordo, non riesegue tutti i ledger storici. Gli hash certificano integrità rispetto ai pin autorizzati, non autenticazione contro riscritture coordinate. La discovery indipendente ha inoltre controllato i manifest pertinenti A05/A06a senza trovare seed1009–1012; non è una scansione di ogni progetto esterno.

## Esecuzione, pubblicazione e ripresa

Il driver usa processi isolati per traiettoria (worker1 è seriale per i test). Ogni cella include l'asse JIT nel path e nel marker. Inizializzazione privata e pubblicazione atomica del manifest; per la cella, simulazione privata → audit scientifico → marker → rename alla destinazione finale. Un errore di audit o drift non può produrre un COMPLETE pubblico. Tentativi privati interrotti rimangono ispezionabili; una cella pubblica non marcata o corrotta non è riciclata silenziosamente.

Config e receipt normalizzano **soltanto** results_root/receipt_path al percorso finale di pubblicazione, dichiarandolo nel marker. Gli output diagnostici nativi della simulazione sotto `simulation/` sono conservati; eventuali riferimenti interni alla root privata nel receipt originale del simulatore non sono gli indirizzi canonici del bundle. I sei artefatti canonici sono effective_config.json,native.json,ledger.json,rng_receipt.json,funnel.json,draws.json.

Controlli prima/dopo la computazione e prima della chiusura: codice corrente e snapshot, design esatto, controlli originali e copia conservata, identità/config effettiva di ogni cella, matrice di COMPLETE, hash e semantica dei raw. Verify rilegge e ricostruisce tabelle senza simulare o scrivere; resume compatibile non risimula e non riscrive file scientifici. I test confrontano hash e mtime, includono spawn2worker, source drift dopo simulazione, configurazione on/off alterata con rehash, fallimento di audit, inizializzazione e marker writing con retry.

Anche le tabelle aggregate vengono scritte e riconciliate in un sibling privato, poi pubblicate con hard link atomico sullo stesso filesystem (no overwrite). Questo corregge il finding T3 della review: il writer diretto poteva lasciare un CSV definitivo parziale che bloccava resume. Due regressioni interrompono replicas.csv ed erosion_summary.csv, verificano sei celle complete conservate, assenza del CSV finale parziale e ripresa senza alcuna nuova simulazione o cambiamento di hash/mtime delle celle. Un target definitivo già esistente viene ancora confrontato e una corruzione non viene sovrascritta per far passare il verifier. Non è un protocollo fsync per guasti hardware; il contratto copre interruzioni di processo e pubblicazione nel namespace.

La telemetria di cella conserva tempi simulation/observer/write e audit/aggregation nel marker; non entra nelle statistiche scientifiche. Il consuntivo T200 è nel rapporto pilot; non è una misura dei costi T13000.

Confinamento: il percorso risolto di ogni cella e dei suoi artefatti canonici deve restare sotto la root autorizzata. Tutte le sei celle sono controllate prima di riuso/calcolo, poi nuovamente nel worker e prima della pubblicazione; anche i percorsi di manifest/design/tabelle/verification e copia storica vengono confinati. Le regressioni reindirizzano runs, parent, cella o ledger con symlink esterni, includendo una cella mancante: verify e resume rifiutano prima di modificare i file esterni (hash/mtime invariati). È protezione da percorsi/symlink preesistenti, non una sandbox race-free contro sostituzioni ostili concorrenti dei path.

## Contabilità e osservazione

Riuso dell'osservatore selective A06a, senza nuovi draw o interventi sul motore. Off e on sono stati confrontati contro simulate non osservato su una fixture tecnica che esercita JIT: campi nativi, ledger e RNG Python/NumPy esatti; audit indicizzato uguale all'audit di riferimento. La fixture copre fee nei due token, wallet/wealth e posizioni chiuse.

Nei run A07 si preservano le chiavi supportate dall'output selettivo e il totale JIT. Le serie wallet/wealth/position non sono nella whitelist selettiva del runner: **non sono state aggiunte al motore né richieste come chiavi inesistenti**. Il bundle verifica wealth JIT nelle snapshot a fine blocco non decrescente, mint=burn=totale nativo, costo flash nativo e H nativo/ledger. La diagnostica dichiara il limite del witness di chiusura: conteggi e contratto atomico del runner, non un'ulteriore traccia indipendente di tutte le posizioni intrablocco.

Ledger completo verificato in token nativi prima delle quote/valorizzazioni, popolazione configurata inclusi20seedLP e singleton JIT, fee schedule applicato, receipt/esogeni e funnel. Gli indirizzi esogeni condivisi devono coincidere tra tutte le sei celle dello stesso seed; prezzi, routing e mempool endogeni non devono essere uguali.

Finestre lifetime e analysis_window sono differenze tra snapshot [a−1,z−1], non livelli cumulati tagliati né reset al burn-in. Coorti active/passive/seed/jit e ordinary=active+passive, all_lp=tutte sono separate. H, wealth/benchmark, fee-flow, fee native, residuo e costi flash sono distinti:

    H = fee_flow − lvr_flow_residual − flash_cost.

Il residuo è un'identità, non una misura indipendente di perdita da arbitraggio; flash già incluso in wealth/H, mai sottratto due volte. JIT parte da capitale netto zero: H/capitale iniziale è null. Principal finanziato cumulato e costi vengono da financing, non da un capitale inventato.

Le quote fee totali usano tutti i maker active+passive+seed+jit. maker_by_taker distingue destinatario e smart/noise/arb; share undefined se fee totali nulle, non zero. Smart DEX share = conteggi DEX/(DEX+CEX), non volume o quota di tutto il mercato. Assenza di JIT nella breve cella è riportata come assenza di supporto osservato, non come impossibilità economica; mint e bundle eseguiti non sono tentativi.

## Statistiche pure e artefatti

`scripts/analysis/jit_contrasts.py:tables` richiede matrice completa e unica per tutti i seed, sei coorti e due estimatori prima di aggregare. Solo analysis_window entra nei contrasti; N1 implica SD e MCSE null. Null in una replica mantiene N dichiarato e rende la statistica non disponibile, senza selezione complete-case. Ordine degli input irrilevante.

Per ogni seed e riferimento c:

    G_c(off) = H_toxicity(off) − H_c(off)
    G_c(on)  = H_toxicity(on) − H_c(on)
    E_c     = G_c(off) − G_c(on).

E<0 resta negativo (amplificazione), non è troncato. Incertezza calcolata sulle differenze di differenze entro seed, SDddof1 e MCSE=SD/sqrt(N) distinti. La frazione descrittiva mean(E)/mean(Goff) è definita solo per mean(Goff)>0; altrimenti null e motivo esplicito, nessun epsilon. Non è media dei rapporti individuali; con N3 e denominatore piccolo non autorizza soglie precise o significatività generale.

Tabelle: replicas.csv,summary.csv,paired_policy.csv,paired_jit.csv,erosion_replicas.csv,erosion_summary.csv,arrival_funnel.csv,taker_flows.csv,maker_by_taker.csv,jit_support.csv. I confronti per coorte sono separati; ordinary è la popolazione primaria proposta.

## Comandi disponibili nel solo perimetro tecnico

Preflight read-only:

    python -m scripts.analysis.jit_counterfactuals --config configs/experiments/jedc_A07_jit_technical_smoke_v1.yml --output abm_results/scenarios/jedc_revision_A07_jit/technical_smoke_v1 --validate-only

Compute tecnico eseguito dopo review (la root seguente è ora un risultato esistente, non va sovrascritta):

    python -m scripts.analysis.jit_counterfactuals --config configs/experiments/jedc_A07_jit_technical_smoke_v1.yml --output abm_results/scenarios/jedc_revision_A07_jit/technical_smoke_v1

Read-only verify / resume compatibile, stessa configurazione/root, aggiungendo rispettivamente --verify o --resume. Non rilanciare compute senza resume su una root esistente; non usare lo smoke per conclusioni economiche. Eventuali correzioni del codice richiedono una nuova root, non rehash di risultati vecchi.

## Esito dello smoke tecnico, non evidenza economica lunga

Output: `abm_results/scenarios/jedc_revision_A07_jit/technical_smoke_v1/`; CLI/stdout/stderr e comandi cronometrati conservati in `abm_results/provenance/jedc_A07_implementation_v1/cli_smoke_v1/`. Preflight_v3 è il preflight del producer finale; v1/v2 restano ricevute di versioni precedenti, non vengono riscritte.

In questo seed corto il JIT ha eseguito9bundle lifetime (8nella finestra [4,16)), esclusivamente in `on/static_100bps`. Nessun bundle nelle celle toxicity/matched_toxicity, né nei tre bracci off; le diagnostiche conservano tutti gli zeri. La fixture tecnica full-output dei test esercita separatamente il JIT nei due token. L'assenza nelle due policy a fee basse per16blocchi non prova assenza su200/13000blocchi: supporto insufficiente per stimare ora l'erosione economica di lungo periodo.

Il readback ha ricostruito H da Δwealth−Δbenchmark e fee−residuo−flash per tutte le coorti e due finestre, quote delle quattro coorti disgiunte con somma1 dove definite, conteggi mint/burn/totale nativo e contrasti ordinary entro seed. N1 implica SD/MCSE null: non interpretare i sei bracci come sei repliche indipendenti. I tempi CLI dello smoke non costituiscono un budget affidabile del pilot o del lungo.
