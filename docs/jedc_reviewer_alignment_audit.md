# JEDC — Riconciliazione delle risposte con manoscritto ed evidenze

## Criterio di precedenza

La versione corretta non è stata scelta dalla data di modifica o dal nome del file. Sono stati confrontati i report originali, le configurazioni effettive, i CSV conservati, i generatori delle tabelle e le due versioni testuali. La verifica delle quattro tabelle del paper è stata eseguita ricostruendole in memoria dai risultati e confrontandole integralmente con i file inclusi: tutte coincidono. Non è stato eseguito il driver di pubblicazione delle tabelle, né alcuna nuova simulazione.

Esito: le tabelle del manoscritto erano più aggiornate della lettera; introduzione, descrizione dei meccanismi e conclusioni del manoscritto contenevano però ancora passaggi obsoleti o troppo forti. Sono stati corretti entrambi i documenti. Una risposta per ciascun ID non equivale alla soddisfazione del referee: rimangono risposte esplicite di perimetro e limiti, non esperimenti implicitamente svolti.

## Confronto per evidenza

Prefisso dei risultati: `abm_results/scenarios/`. H ordinario è PnL hedged active+passive, esclusi seed/background e JIT, in token1 nella finestra [3000,13000); SD campionaria tra tre seed, ddof=1. I contrasti sono costruiti entro seed prima di aggregare.

| Evidenza | Fonte effettiva e verifica | Risultato della riconciliazione |
|---|---|---|
| A05 | `jedc_revision_A05_benchmarks/long_13000_3000_parallel8_v1/{summary,paired}.csv`; `scripts/analysis/mechanism_tables.py:a05_records/a05_tex` | Paper corrente: Model1 H static5=78.5852, price-gap=159.8851, controllo=103.1822; G=56.7029. I valori 62.01/87.64/76.96 della vecchia lettera non descrivevano queste celle. Matching congelato sulla calibrazione, non pari fee effettiva nel test. |
| A06a | `jedc_revision_A06_demand_mix/long_13000_3000_parallel8_v1/{summary,taker_flows,paired_policy}.csv`; `a06_records/a06_tex` | Router-heavy: H price-gap=39.7453, controllo=-18.3504. Nella baseline il controllo riceve fee ordinary per circa 50.06% dai noise, 45.25% dall'arbitraggio e 4.70% dagli smart. Non >90% noise e zero smart per tutte le policy. |
| A06b | `jedc_revision_A06b_elastic/analysis_long_13000_3000_v1/{ordinary_levels,paired_contrasts}.csv`; config `configs/experiments/jedc_A06b_elastic_long_v1.yml` | Lambda=.16 exp[-kappa(f_bps-1)], kappa=0,ln2/9,ln10/9. H price-gap 142.37→80.38→26.86; G contro costante 77.19→65.40→73.93, senza inversione o erosione monotona. La vecchia lettera descriveva un altro disegno. |
| A07 | `jedc_revision_A07_jit/long_13000_3000_v1/{summary,paired_jit,erosion_summary}.csv`; config `configs/experiments/jedc_A07_jit_long_v1.yml` | Solo price-gap, controllo e statica100; ON/OFF, 18 run. Perdite ordinary per JIT: 65.31,34.54,1432.62; quote fee JIT:7.3%,8.8%,43.2%. G 51.23→20.46: erosione descrittiva60.06%, non100%. |
| A08 | `jedc_revision_A08_lp_composition/analysis_long_13000_3000_v1/{levels,paired_contrasts}.csv`; config `configs/experiments/jedc_A08_lp_composition_long_v1.yml` | Cinque composizioni, non tre. Aumentando la quota attiva20→80%, H price-gap216.55→92.77. G medio45.21–80.08; guadagni di coorte attiva e passiva positivi. |
| A09 | `jedc_revision_A09_impact/analysis_long_13000_3000_v1/{levels,paired_contrasts}.csv`; config `configs/experiments/jedc_A09_impact_long_v1.yml` | Solo impattoON/OFF, non griglia0/.25/1/2. G_ON55.12±13.84, G_OFF53.14±18.47, D=-1.99±4.63, MCSE2.67. Non equivalenza statistica o invarianza universale. |
| A12 | `scripts/analysis/signal_diagnostics.py:extract_block_signal_and_lvr`; `jedc_revision_A12_signal/pilot_1500_300_v1/summary_correlations.csv` | Sia DEX che CEX sono letti a t-1: il gap diagnostico è quello confermato all'inizio del blocco, non quello fresco prima del replay. Correlazioni numeriche conservate; eliminata l'inferenza di sufficienza statistica o identificazione causale. |

## Correzioni al paper oltre alle risposte

- Abstract e riepiloghi: domande economiche e risultati condizionati, senza riutilizzare i numeri obsoleti della lettera. Nessun vincitore universale o inversione dell'attuale vantaggio price-gap negli stress noise.
- Primo uso di HODL e smart router, flash loan e MEV: definizioni anticipate; concentrazione in-range distinta dall'inattività fuori range; vendere basso/comprare alto riferito al prezzo esterno contemporaneo.
- JIT: obiettivo inventory-aware del produttore effettivo A07 (`source_snapshot/core/jit.py`), variazione principale+fee−costo flash; ammesse soluzione nulla e soluzioni di bordo. Il cap90% non è una quota fissa o empiricamente ottimale. Non basta confrontare il tasso swap col tasso flash per garantire l'ottimo interno.
- Heston: QE-M128 supera i gate numerici dichiarati ma mantiene un atomo artificiale materiale in zero; la frequenza86.887% non è una proprietà del CIR continuo. Nessun confronto economico con due stati è dichiarato eseguito.
- Arrivi: trader Poisson ogni secondo; target LP Poisson una volta per blocco, poi eleggibilità e selezione. Gli smart CEX eseguono in intake, non nel replay DEX. La descrizione Bernoulli degli LP non corrispondeva al codice.
- Oracle: risposta esplicita di perimetro su re-pegging, non implementato. Non se ne rivendica superiorità; resta un limite rispetto all'alternativa proposta dal reviewer.
- Seed: illustrazioni storiche separate dai confronti nuovi indexed_v1; un seed nominale non certifica input identici.
- Teoria LVR: benchmark continuo zero-fee distinto dalle mediane a blocchi del simulatore; T fisso in blocchi cambia l'orizzonte fisico TB. Nessuna deduzione della linearità discreta dalla formula continua.

## Copertura e limiti

Gli ID locali R1.1–R1.13 e R2.1–R2.15 seguono l'ordine ragionato dei report originali, non una numerazione stampata in quei PDF. La lettera precedente aveva riassegnato numerosi ID a richieste differenti. Il testo corrente della lettera è il documento operativo di risposta; i blocchi preparatori B01–B31 e le ricevute antecedenti restano record storici, non certificazioni della versione corrente.

Restano esplicitamente non eseguiti: benchmark re-pegging, confronto economico a due stati di volatilità, identificazione separata del routing, ricerca di parametri con erosione100%, anti-JIT e frontiera statica con noise elastico. Tre seed non stabiliscono generalità, equivalenza o calibrazione empirica. I riferimenti puntuali ai libri sono conservati dal manoscritto: questo audit non certifica di nuovo le pagine sulle edizioni originali.

La riconciliazione non è invio, accettazione del referee o nuova certificazione completa dei bundle. Codice del simulatore, configurazioni, risultati, tabelle e asset scientifici non sono modificati da questo intervento. Le verifiche eseguibili e i relativi hash sono registrati separatamente in `abm_results/provenance/jedc_reviewer_alignment_v1/`.
