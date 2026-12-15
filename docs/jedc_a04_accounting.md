# A04 — Contratto contabile, perimetro e dispersione PnL

## Stato e claim

**A04 chiusa nel perimetro contabile e nei percorsi verificati; A05 non avviata.** Implementazione, pilot reale e smoke del consumer figure verificati; review indipendente ledger PASS circoscritto, due P2 di provenienza del driver riprodotti/corretti e follow-up indipendente PASS riconciliato. Chiusura integrata dal parent in `execution_final_v4/closure.json`, non dedotta dal solo esito di una review. Nessun manoscritto o asset storico modificato, nessun commit/push.

Il deliverable è una tabella per replica/coorte che distingua patrimonio, capitale iniziale, benchmark, PnL hedged, fee nei token originari, valorizzazioni alternative, costi JIT e attività. La conservazione delle fee precede la conversione monetaria. Questo non dimostra superiorità di una policy, equilibrio di ogni LP o welfare.

Protezione relativa significa miglioramento del PnL rispetto a una statica di riferimento; essere meno negativo non significa pareggio assoluto. Il pareggio aggregato degli ordinari non garantisce quello di entrambe le coorti o di ciascun LP. Questo contratto rende misurabili le distinzioni; i confronti economici spettano ad A05.

## Perimetro, unità e finestre

- Token0=X; token1=Y, numéraire. `m` è il midprice CEX in Y/X; `S` è la radice del prezzo DEX. Le wealth sono valutate a `m`, non al prezzo DEX.
- Coorti disgiunte: `active`, `passive` ordinari; `seed` background; `jit`. JIT è classificato prima di seed perché porta anche il flag is_seed. `ordinary=active+passive`; `all_lp` include tutte e quattro. Un totale ordinario non è il totale delle fee del pool.
- Il capitale iniziale degli ordinari è cassa aggiuntiva, distribuita dalla valorizzazione iniziale della hill seed; non è un trasferimento dai seed. I seed partono con posizioni e wallet nullo. JIT parte con capitale netto zero e si finanzia a prestito.
- Ogni blocco ha B secondi. La finestra `[a,b)` include i blocchi a,...,b-1; si confrontano gli snapshot a-1 e b-1, usando l'iniziale pre-loop per a=0. Non si differenzia una cumulata dopo aver scartato la baseline.
- `lifetime_final` usa `[0,T)`; `analysis_window` usa `[start_block,T)`. La tabella salva entrambi e riporta anche il livello hedged finale lifetime. Il capitale di riferimento rimane quello iniziale del run, non viene rinominato capitale investito nella finestra.

## Dizionario delle metriche

| Campo | Definizione / convenzione |
|---|---|
| `wealth_start_y`, `wealth_end_y` | wallet X*m+Y + principale nelle posizioni + fee non riscosse; non sommare di nuovo le fee cumulative |
| `capital_initial_y` | wealth iniziale dopo bootstrap/funding, prima dei blocchi; zero netto per JIT |
| `unhedged_y` | differenza wealth della finestra |
| `benchmark_pnl_y` | differenza del benchmark self-financing, con esposizione token0 comprensiva di fee non riscosse |
| `H_y` | PnL hedged della finestra = delta wealth - delta benchmark = unhedged - benchmark PnL |
| `fees0`, `fees1` | incrementi dei contatori cumulativi di fee guadagnate, anche quando riscosse e convertite |
| `fee_mtm_change_y` | differenza di F_MTM(t)=fees0_cum(t)*m(t)+fees1_cum(t); rivaluta anche contatori di fee storiche già convertite |
| `fees_window_marked_at_end_y` | sole fee native guadagnate nella finestra, marcate al prezzo finale; diverso dalla differenza F_MTM |
| `fee_flow_y` | somma delle fee X*m_evento+Y ai prezzi CEX effettivi di accrual; non rivaluta il passato |
| `fee_block_close_flow_y` | incremento di fee native di ogni blocco valorizzato al suo prezzo CEX finale; NON event-time |
| `flash_cost_y` | costi flash JIT maturati nella finestra, già sottratti alla wealth e quindi a H |
| `lvr_mtm_residual_y` | fee_mtm_change - H - flash_cost; per gli ordinari equivale alla convenzione residuale corrente |
| `lvr_flow_residual_y` | fee_flow - H - flash_cost, distinto dal residuo MTM |
| `lvr_block_close_residual_y` | fee_block_close_flow - H - flash_cost, distinto dal precedente |
| `hedged_return_on_initial_capital` | H/capitale iniziale solo se positivo; altrimenti null. Non è rendimento JIT sul capitale finanziato |
| `fee_share_total_event_flow` | quota del flusso fee rispetto a tutte le coorti, a uguale finestra/prezzo; null se denominatore non positivo |
| `mint_count`, `burn_count` | operazioni effettivamente completate, includendo le singole gambe dei recenter; non target/arrivi |

Le decomposizioni hanno forma H = fee_convenzione - LVR_residua_convenzione - costo_flash. Il costo **non va sottratto di nuovo da H**: è isolato nella definizione del residuo pre-finanziamento. Una LVR residuale non è una misura indipendente della perdita da arbitraggio e non va equiparata all'arb PnL. Un recenter può avere eseguito il burn anche se il remint fallisce: i conteggi delle gambe non promettono atomicità.

Il rendimento aggregato all_lp include il contributo del JIT con capitale netto iniziale nullo: non è una performance unlevered del suo capitale finanziato. Nessuna normalizzazione inventata per risolvere il denominatore zero.

## Fee pagate, maker e taker

`core/accounting.py` è un recorder passivo opt-in, selezionato con `accounting_trace: true`. Gli hook nel runner osservano la callback di allocazione e i ritorni degli swap, senza nuove estrazioni RNG o modifiche a wallet, pool o decisioni.

- Per segmento vengono conservati token fee, importo, liquidità attiva e somma delle liquidità positive del bucket posizione; il verifier confronta anche queste ultime. Conservare solo la somma delle fee non dimostra correttezza della copertura del bucket.
- Per blocco/taker (`smart`, `noise`, `arb`) le fee addebitate devono coincidere nei token originari con gli accrediti a active/passive/seed/JIT. I cumulativi dei destinatari devono coincidere con i contatori degli LP, non con le sole posizioni ancora aperte dopo un burn.
- I testimoni degli swap riportano input lordo effettivamente consumato, token input, CEX mid pre-impatto e fee direzionale applicata. Le quote/preview non vengono contate. I volumi lordi X/Y e il valore CEX sono aggregati per taker, senza prendere il valore assoluto di un flusso già nettato.
- `gross_input_value_y` è lordo input **DEX** a prezzo CEX pre-swap. Non è il vecchio `dex_notional_y_this` (che per X usa prezzo DEX), non è volume CEX né somma input+output. Il numero `pool_swaps` è il conteggio dei ritorni swap con input positivo, non degli intenti.
- Finanziamenti JIT: principale valorizzato al mint, tasso e costo sono conservati e riconciliati agli snapshot dei costi cumulativi. Questi costi sono distinti dal finanziamento degli arbitrageur.

Tolleranze dichiarate: atol=1e-8 nelle rispettive unità e rtol=1e-9; sono tolleranze di riconciliazione numerica, non floor di rapporti. I controlli certificano identità entro queste tolleranze, non esattezza razionale o autenticazione contro riscrittura coordinata di tutto il bundle.

## Difetto reale corretto: arbitraggio a fee zero

La discovery ha trovato che `swap_exact_to_target` saltava la callback quando la fee era zero, mentre la callback marca anche i proprietari da riallineare al benchmark. Un test sul vero runner ha osservato arbitraggio con input positivo e nessun LP marcato, prima del flush e del successivo impatto CEX. Il fix chiama la callback anche a fee zero, come già fa il pool raw. Verifiche dedicate coprono sia direzione up sia down.

Questa è l'eccezione esplicita alla conservazione comportamentale: può correggere la traiettoria del benchmark e quindi H/LVR nei run con arbitraggio a fee zero. Non si attribuisce ai vecchi risultati questa correzione né si promette equivalenza pre-edit in quel dominio. I dodici confronti golden su quattro run a fee positive (default/off/on) verificano invece output scientifici e stati RNG esatti; evidenza finale in `execution_final_v2/legacy_equivalence.json`. I produttori della simulazione non sono cambiati durante i successivi fix del verificatore; gli hash sono ricontrollati in `execution_final_v4/parent_reconciliation.json`.

## Statistiche PnL e compatibilità downstream

La heatmap futura `scripts/analysis/pnl_heatmap.py` ora mostra **media ± SD campionaria fra repliche, ddof=1**, non SEM. Con una sola replica la media resta disponibile ma SD è n/a; con zero repliche la cella è vuota; PnL non finiti sono rifiutati anziché scartati o conteggiati silenziosamente. HTML conserva n/SD e metadati della convenzione. La heatmap resta esplicitamente `lifetime_final`: `--skip` non ne cambia retroattivamente l'estimatore. Il CSV contabile affianca la vera finestra post-skip.

Anche media/SD calcolate devono essere finite: input finiti estremi possono causare overflow e ora vengono rifiutati esplicitamente, nel plot e nell'export, anziché apparire come SD n/a. Non si rivendica accuratezza uniforme sull'intero intervallo floating point. Il PNG contiene le annotazioni numeriche: la convenzione SD richiede metadata/report o una caption esplicita prima della promozione al manoscritto.

Non sono state mutate le SEM degli altri grafici scalari, le barre volatility-conditioned o il loro estimatore storico. In particolare, il percorso volatility-conditioned taglia prima e differenzia dopo: il primo incremento conservato può contenere il passato. Non è il nuovo stimatore di finestra A04 e non viene qui certificato come tale. Analogamente, la differenza della cumulata MTM non è il flusso fee event-time. Le future caption del PnL vanno allineate alla SD; nessuna annotazione storica è reinterpretata automaticamente.

SD è dispersione dei risultati, non errore della media né incertezza delle differenze paired. Per il futuro confronto con fee statiche e medie delle schedule si applicherà A05, non questo pilot.

## Persistenza e API supportate

- `simulate`: flag false predefinito; quando true, scrive `accounting_N.json` senza sovrascrivere e ritorna path/hash anche in full/light/selective.
- CLI nativa: conserva tabella `accounting_replicas.csv`, path del ledger e hash del modulo contabile/agent/pool nei metadata; lo scenario YAML include il flag opt-in.
- `common` streaming/materializzante: richiede destinazione durevole esterna a scratch per accounting, copia ledger e tabella prima del cleanup; gli output selettivi non sovrascrivono i path riscritti.
- Fase cross-scenario del caller figure: conserva la root evidenze anche nel protocollo legacy quando accounting è abilitato; ogni seed ha ledger/tabella e il coordinatore scrive `accounting_replicas.csv`. I manifest congelano sorgenti/config e hash degli artefatti.

Non si estende questa certificazione alle fasi microstructure/block-size o ad altri consumer non esercitati. I loro output storici rimangono distinti; prima di studi contabili paired occorre verificarne la persistenza. Errori PNG possono ancora essere soppressi dal saver storico: per questo lo smoke controlla i file realmente prodotti, non solo l'exit code.

## Pilot e artefatti osservati

Disegno: `configs/experiments/jedc_A04_accounting_audit.yml`; scenario `configs/scenarios/jedc_revision_A04_accounting_pilot.yml`. Otto run (seed10/11, static/volatility_cex, legacy/indexed),16blocchi da5s, finestra analisi `[2,16)`, Heston QE-M/128 opt-in. JIT attivo per esercitare costi/fee, non per stimarne vantaggi economici. La matrice non è un benchmark A05.

Root selezionata: `abm_results/scenarios/jedc_revision_A04_accounting/audit_final_v4/`. I precedenti pilot sono conservati, non sovrascritti.

Il readback finale verifica8run,96righe economiche,48righe taker,2548swap e2959segmenti; tutte e quattro le coorti ricevono fee e JIT sostiene costi flash positivi. I tre CSV finali coincidono byte per byte col pilot v2, dopo fix osservativi del verificatore. Risorse:7.70s wall,RSS176088KiB,exit0; sorgenti/input17/17 coincidenti con il checkout. Riconciliazione in `execution_final_v4/parent_reconciliation.json`. I CSV vengono ricostruiti dal ledger e confrontati anche con le serie native di H, fee ordinarie e costi JIT; `pnl_sd.csv` viene ricalcolato dalle repliche. Verifica di hash, popolazione, parametri, finestre e semantica è separata dall'affermazione economica. Il recorder conserva i testimoni degli eventi e il verificatore è pensato per audit bounded: non si rivendicano memoria costante o prestazioni certificate su grandi sweep.

Smoke del vero caller figure: due seed, Model0/static, skip2, process pool a due worker, fasi microstructure/block-size escluse, output fuori da `paper/`. Root finale `paper_smoke_final_v3/`: prodotti e riletti5HTML e5PNG, una tabella24righe e24file durevoli hash-verificati, inclusi due ledger dopo il cleanup. Heatmap effettiva ispezionata: leggibile e senza clipping; convenzione SD/ddof1 nei metadata. Gli input e produttori di questo smoke non sono cambiati nel successivo fix di parità del loader. Eseguita anche la vera CLI nativa: `abm_results/scenarios/jedc_revision_A04_accounting_pilot/runs/static_seed10/`, ledger/tabella/hash produttori riletti e ancora coincidenti. Questi sono output di smoke, non asset promossi al manoscritto.

## Review e correzioni del verificatore

Review `deleg_569978b3`: ledger/hook PASS circoscritto, con26test contabili,77test PnL/SD e sei probe di isolamento omesso/off/on. Reviewer consumer ha riprodotto due P2: un default omesso nello YAML poteva essere alterato nel config effettivo rehashed; la popolazione di una coorte poteva essere cambiata in tutti gli snapshot e nel CSV, senza toccare la configurazione o i dati monetari.

Sette test RED hanno riprodotto le due classi, inclusi default theta/slope, chiave extra e tutte e quattro le coorti. Ora il verifier risolve i default letterali dall'AST del sorgente congelato, senza eseguirlo né consultare la firma live; confronta l'intero set di parametri scientifici. Solo il percorso output è relocabile. Le popolazioni sono confrontate con N_LP, rounding della quota passiva, JIT singleton abilitato e numero seed letto dalla chiamata bootstrap archiviata, non solo con lo snapshot iniziale. Cinque casi del vero scheduler coprono rounding dispari, coorti nulle e le tre condizioni di disabilitazione JIT. Ulteriore RED/GREEN assicura parità col loader quando il fee_mode interno è null e quello top-level è esplicito.

Due RED/GREEN coprono l'overflow della SD nei consumer. Suite completa conservata:416passed in20.38s, log `execution_final_v4/pytest.log`; ulteriore esecuzione canonica `pytest`416passed in20.27s. Ruff dei moduli/test nuovi e diff-check superati. A00 offline75file/8oggetti intatti, hash manoscritti invariati.

Follow-up `deleg_d6f6e423`: PASS circoscritto sui due fix,47test focalizzati passati; omissioni81/81 respinte, guard di overflow verificati anche con media finita e SD che trabocca. Il parent ha ripetuto indipendentemente il probe delle81omissioni su una copia del bundle finale v4, verificato tutti i17sorgenti correnti, riletto il bundle e gli artefatti del caller, confermato l'identità bytewise dei CSV economici e riconciliato le review del ledger/consumer. Non sono servite ulteriori modifiche ai produttori o nuovi run economici dopo il follow-up.

La chiusura comprende contratto metriche, conservazione fee native, perimetro/coorti, provenienza dei parametri risolti e persistenza dei percorsi esercitati. Non comprende ricostruzione indipendente delle quote per posizione, replay indipendente dell'intero mercato, autenticazione, performance su grandi sweep o certificazione degli altri consumer. L'integrazione delle caption e degli asset nel manoscritto resta un passo editoriale futuro; i confronti economici sono A05.

## Riprodurre

Dalla root, ambiente Conda main:

    python -m scripts.analysis.audit_accounting --config configs/experiments/jedc_A04_accounting_audit.yml --output abm_results/scenarios/jedc_revision_A04_accounting/NEW_audit
    python -m scripts.analysis.audit_accounting --config configs/experiments/jedc_A04_accounting_audit.yml --output abm_results/scenarios/jedc_revision_A04_accounting/audit_final_v4 --verify
    python -m scripts.run --config configs/scenarios/jedc_revision_A04_accounting_pilot.yml
    pytest -q tests/test_accounting_audit.py tests/test_accounting_provenance.py tests/test_pnl_sd.py

Usare una root nuova per eseguire; --verify rilegge senza risimulare. Il contratto contabile non è una prova di conservazione monetaria globale dell'intero ecosistema con prezzi, impatti e benchmark diversi, e non sostituisce la futura analisi economica.
