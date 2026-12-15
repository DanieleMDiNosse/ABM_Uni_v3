# JIT — Profitto d'inventario e bundle atomico

## Claim e perimetro

Il jiter sceglie la liquidità massimizzando il profitto netto incrementale del round-trip mint → swap bersaglio → burn/liquidazione, in token1. Un bundle viene mantenuto soltanto se lo swap è realmente eseguito, la posizione è chiusa e l'incremento di cassa netto è finito e strettamente positivo. Un bundle rifiutato non lascia effetti parziali; lo swap dell'utente viene poi tentato una sola volta senza JIT.

La modifica è economica per JIT abilitato. Non reinterpreta risultati JIT storici e non produce nuovi risultati A07. Target maggiore, probabilità di tentativo, cap locale, singolo operatore, ordinamento privilegiato e convenzione CEX pre-impatto restano quelli del modello. Gas, aste, competizione fra searcher, spread CEX e vincoli di credito esterni non vengono introdotti.

Implementazione: `core/jit.py` e rami JIT in `scripts/run.py`. Test: `tests/test_jit_bundle.py`. Piano/backup: `.hermes/plans/2026-11-04_151504-jit-obiettivo-inventario-atomicita.md` e `abm_results/provenance/jedc_jit_objective_atomicity_v1/`.

## 1. Obiettivo economico, non PnL hedged

Per una proposta L, siano (x0,y0) i token del principale depositato e (x1,y1) quelli ritirati dopo lo swap, con fee native (Fx,Fy). Al midprice CEX m, in token1/token0, il profitto previsto è:

    Π(L) = m·(x1−x0) + (y1−y0) + m·Fx + Fy − c_flash(L).

Il costo flash è il tasso configurato moltiplicato per m·x0+y0. Il prestito del principale è rappresentato nei wallet negativi ed è compensato dal ritiro e dal netting; non si conta il principale ritirato come ricavo. Le fee non si aggiungono due volte. Il profitto è quello del bundle corrente, non il saldo cumulato del jiter e non H contro il benchmark self-financing.

La liquidazione token0→token1 usa il midprice prima dell'impatto della stessa liquidazione, come il burn preesistente. Tra mint e swap/burn non c'è nuova diffusione CEX; le altre azioni non si intercalano. L'impatto applicato dopo il netting continua ad aggiornare i benchmark e i prezzi del resto del modello: H può quindi differire dalla cassa realizzata e non è il vincolo di rimborso del bundle.

La sola stima precedente fee−finanziamento non considerava la variazione del principale. Ora una posizione con fee positive ma perdita d'inventario maggiore viene rifiutata. Viceversa, variazioni d'inventario favorevoli sono ammesse. Fee zero non è automaticamente sinonimo di profitto zero: è l'obiettivo completo a decidere la partecipazione, sempre soggetta alla verifica finale.

## 2. Valutazione esatta entro il range JIT

S è la sqrt-price DEX, [sa,sb] il singolo intervallo di tick-spacing, E la liquidità preesistente nel tick, Q l'input lordo e r=1−f.

Si usa una coordinata crescente u:

| Direzione | u iniziale | distanza alla frontiera di uscita | valore input in token1 | valore output in token1 |
|---|---|---|---|---|
| Y_to_X | S | sb−S | 1 | m |
| X_to_Y | 1/S | 1/sa−1/S | m | 1 |

Per una proposta L, du=min(r·Q/(E+L), distanza). La variazione del principale consiste in +L·du token input e −L·du/[u·(u+du)] token output. Le fee attribuibili alla posizione sono f·min(Q,(E+L)·distanza/r)·L/(E+L), nel token input.

Se lo swap prosegue oltre il range, la posizione JIT rimane nella composizione alla frontiera e non riceve fee dai segmenti successivi. Non si prevede il prezzo finale dell'intero swap usando un pool fittizio; per valorizzare il singolo range basta la trasformazione entro il range. I test confrontano questa valutazione con swap reali del pool, in entrambe le direzioni e con/senza attraversamento.

Input finiti, prezzi positivi, range valido, f in [0,1), costo nonnegativo e liquidità preesistente positiva sono verificati. Il runner rifiuta intervalli senza supporto di liquidità significativo o con prezzo fuori range per roundoff; non crea un denominatore economico con epsilon.

## 3. Ottimizzazione deterministica

Il dominio include L=0 e il cap configurato/numerico già presente. Il punto di transizione è:

    L_full = max(0, r·Q/distanza − E).

Nel ramo crossing il profitto è lineare in L, perché composizione finale e fee per unità di L sono fisse. Nel ramo dove l'input resta interamente in range, usare z=L/(E+L), alpha=r·Q/(E·u), A=Q·v_input, B=r·Q·v_output/u² e C=c_flash_per_L·E:

    Π(z) = A·z − B·z/[1+alpha·(1−z)] − C·z/(1−z).

La derivata è:

    A − B·(1+alpha)/[1+alpha·(1−z)]² − C/(1−z)².

È non crescente per coefficienti nonnegativi. Estremi, kink e al massimo una radice della derivata bastano; la radice viene individuata con bisezione deterministica. Non servono nuovi draw RNG, griglie di ricerca arbitrarie o nuove dipendenze. A parità esatta di profitto si preferisce meno liquidità; zero prevale sul pareggio nullo. La ricerca è ottima per questo range/target e queste convenzioni, non tra tutti gli swap, range, finanziamenti o strategie possibili.

## 4. Atomicità effettiva nel runner

Il checkpoint precede il mint e include:

- stato corrente pool/indice e presenza delle chiavi di liquidity_net;
- agenti, posizioni e relativi alias nei bucket; fee native e rebalancer;
- quattro shadow array del benchmark e set dei ribilanciamenti pendenti;
- prezzo CEX, accumulatori trader, contatori e scalari di replay;
- righe fee maker/taker del blocco corrente e flow del ledger;
- lunghezze delle storie append-only di swap, segmenti, finanziamenti, attività/eventi;
- stati RNG globali, pur non essendoci estrazioni previste nei tre rami;
- registri bersaglio/posizione/successo JIT.

Gli oggetti vengono ripristinati in place: non si sostituiscono LP e posizioni con copie prive dei loro collegamenti. Non si copia la storia completa a ogni tentativo. I messaggi del bundle sono mantenuti in staging e pubblicati soltanto al commit, evitando successi residui nei log dopo rollback.

Il bundle viene annullato se manca un mint, lo swap è no-op/rifiutato o la chiusura non soddisfa le condizioni. Dopo ripristino si disabilita la proposta JIT e si esegue lo stesso oggetto ordine senza JIT, nella stessa posizione della sequenza. Non si rishuffla il mempool, non si annulla il blocco e non si impone un'esecuzione a un ordine che fallisce anche senza JIT.

Un'eccezione inattesa durante mint, swap o burn ripristina lo stato e viene rilanciata. Non si converte un errore del modello in una rinuncia silenziosa. Il contratto è atomicità dello stato simulato per i tre rami supportati, non una certificazione di un protocollo blockchain, del mercato CEX reale o di operazioni I/O arbitrarie introdotte in futuro.

## 5. Evidenze e riproduzione

Test mirati correnti: 34 passati dopo RED sui nuovi API/contratti. Coprono confronto indipendente con pool reale e griglia, ottimo interno e crossing, domini invalidi, abort economico/no-op con legacy/indexed e accounting on/off, errore iniettato dopo mutazione in mint/swap/burn, successo con chiusura dell'inventario e cassa non decrescente. Nessun profitto economico a lungo termine è inferito da questi test.

No-JIT: confronto esatto di quattro run static/toxicity, seed71/72, T4/start1, QE-M128, indexed_v1 fra il runner congelato pre-edit e il corrente; campi nativi, ledger, receipt e stati NumPy/Python coincidono. Nei receipt si normalizza soltanto il percorso fisico auto-dichiarato, dopo averne validato la destinazione. Le condizioni iniziali dei RNG globali sono fissate perché indexed_v1 non li reseeda: confrontare processi indipendenti senza questa condizione non era una prova valida del loro stato finale. Helper e nuove root `_v2` preservano i tentativi precedenti.

Smoke CLI già eseguito, separato dai risultati scientifici:

    python -m scripts.run --config configs/scenarios/jedc_jit_atomic_smoke_v1.yml

Output iniziale: `abm_results/scenarios/jedc_jit_atomic_smoke_v1/runs/static_seed10/`. Sedici blocchi, seed10, QE-M128/indexed_v1, 15 bundle JIT eseguiti; wealth finale JIT8.593772533640447 token1, costi flash cumulati2.821490124365078 token1, 15 mint. Le snapshot JIT al confine dei blocchi hanno wealth non decrescente; ledger e metadata dei sorgenti sono stati riletti. Sono quantità lifetime dello smoke, non N15 repliche né una stima A07. In light_mode il summary storico può avere `jiter_pnl_final=nan` per assenza della serie completa: qui il riscontro economico viene dal ledger/accounting_replicas.csv, non si sostituisce quel nan con zero o wealth.

Nuovi metadata CLI e snapshot benchmark includono `core/jit.py`. I vecchi bundle A05/A06a restano record dei loro sorgenti e non vengono rehashed per sembrare prodotti dal nuovo codice. Il loader corrente deve rifiutare una fonte congelata incompatibile; i test di nuove esecuzioni devono creare un piccolo baseline autonomo, non dipendere dall'identità del grande esperimento storico. Il riuso del freeze A05 per un futuro A07 richiede un raccordo esplicito di provenienza: non indebolire il guard automaticamente.

Comandi di regressione pertinenti:

    pytest -q tests/test_jit_bundle.py
    pytest -q tests/test_pnl_accounting_consistency.py tests/test_accounting_indexed.py tests/test_selective_observer.py
    pytest

Chiusura finale dell'integrazione: `pytest` **655 passed in107.95s**, exit0, evidenza `passed/full`, dopo l'ultima modifica ai test. Ruff pulito per nuovo core/test JIT e tre file fixture/test A06; `git diff --check` pulito. Non è una dichiarazione di assenza di debito statico in tutto il runner storico.

Review indipendente: scoped PASS, report `abm_results/provenance/jedc_jit_objective_atomicity_v1/implementation_review.md`. Il parent ha letto il report e confrontato gli hash dei tre file recensiti e del runner pre-edit, tutti corrispondenti. Il reviewer riporta162 probe raw-pool aggiuntivi (zero/cap/radice/kink e bordi esatti). La nota sul vecchio helper è riconciliata dalla correzione parent v2 sopra; la lista effettiva dei campi nativi nel helper è14, non15 come contato nel report. Non si riscrive il report indipendente per aggiornarne queste osservazioni temporali.

I37 test A06 sono ora autonomi dai vecchi artefatti empirici: una fixture produce58run mini reali, verifica il proprio baseline e lo espone in sandbox; una regressione richiede il rifiuto di source drift. Nessuna guardia di produzione è stata allentata e nessun hash storico riscritto. Questo non dimostra la compatibilità diretta del nuovo codice con il grande freeze A05.

Ricevuta finale con identità dei file, readback dello smoke e scope preservato: `abm_results/provenance/jedc_jit_objective_atomicity_v1/checkpoint.json`. Implementazione chiusa nel perimetro di queste due correzioni; A07 non avviata e nessuna conclusione economica lunga nuova. Nessuna modifica al manoscritto o commit.
