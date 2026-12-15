# A12 — Descrizione verificabile del segnale «toxicity» (solo presentazione)

## Stato, claim e perimetro

**Claim descrittivo:** nel codice corrente `toxicity` è una proxy oracle-assisted del disallineamento DEX/CEX eccedente la banda della **fee ereditata**, osservata all'apertura del blocco; dopo eventuale smoothing, determina la fee applicata **nello stesso blocco**, prima di diffusioni ed esecuzioni correnti.

Questo documento e `docs/figures/jedc_a12_signal_timing.svg` sono deliverable standalone, non modifiche al paper. La figura è uno **schema concettuale dell'implementazione**, non una traiettoria sintetica né un risultato empirico. Non è stata selezionata una cache economica per produrre la figura; non si afferma che tutte le cache siano assenti o inadatte. Nessun nuovo run, nessuna stima predittiva, nessuna promozione dei pilot A05 a risultato definitivo. Nessun nuovo AMM oracle-indexed o re-pegging.

Separazione A12: qui è svolta la **presentazione del meccanismo**; la relazione fra segnale disponibile e outcome successivi sotto fee fissa rimane **non valutata**. La precedenza temporale nel codice non dimostra causalità economica né capacità predittiva.

## Provenienza del codice e fonti locali

Riferimento: checkout locale con HEAD `e3ab366c4c70a94574d1ad3e38c3f2209ea83ce8`, **già dirty** all'avvio. I riferimenti di linea sotto appartengono ai byte di lavoro letti, non implicitamente alla versione committata. SHA-256 rilevati prima della documentazione:

| Fonte | SHA-256 |
|---|---|
| `scripts/run.py` | `04f172f92a2913c7c4a47a4c444a03e16e41135ceee84e40ac2a3edf0ac1546b` |
| `core/utils.py` | `fa8c7ae0f67e96c1bad5583460e6469051416f0bd25badfac9942760580447f3` |
| `core/uniswapv3_pool.py` | `c47cefae649177db0dadd51e84fa1f5ff0bfd3b574d859342dc0b9c37ceb1970` |
| `docs/reviewers_comments/Reviewer_1.pdf` | `bcd15a56ca5f8dff44a9038f08b40125d2e47741cbc0354172ed47f145d4b34f` |
| `docs/jedc_a02_rng_protocol.md` | `50744e3c9f68dc47fa4077376ea505704913723ee4b1ef146977f7e6d3b50525` |
| `docs/jedc_a04_accounting.md` | `9d79570a218a1d6dbec1f211c3e7480065e4fdc6001ec4d9a766536fc01ae5b6` |

Le tre osservazioni originali sono state lette anche direttamente a **p. 4 di `Reviewer_1.pdf`**, con estrazione `pdftotext -layout`, inclusa l'intera obiezione sul seed, non soltanto il testo troncato della lettura ragionata. Le sigle R1.9/R1.11/R1.12 seguono la mappa locale `docs/reviewers_comments/lettura_ragionata_reviewers.md:181–233`. Piano generale: `.hermes/plans/2026-10-27_153448-jedc-analisi-e-piani-implementativi.md:433–459`.

## 1. Oggetti, unità e istanti informativi

Indichiamo con `t` l'indice del blocco, con `open` lo stato prima dell'aggiornamento della fee e con `close` quello dopo esecuzioni e impatto. La notazione `f⁻_t` indica la fee presente in `pool.f` **prima** del controller; `f_t` quella **dopo**, applicata al blocco corrente. In una run ordinaria solo-toxicity `f⁻_t = f_{t−1}` per `t > 0`; al primo blocco è la fee inizializzata, non una fee precedente osservata.

| Quantità | Codice / unità | Informazione disponibile |
|---|---|---|
| `P_t^open` | `pool.price = pool.S²`; token1 per token0 | DEX allo stato ereditato dalla chiusura precedente, o iniziale |
| `m_t^open` | `ref.m`; token1 per token0 | riferimento CEX corrente all'ingresso del blocco, prima delle innovazioni del blocco t |
| `f⁻_t`, `f_t` | fee frazionaria su input, dimensionless | prima / dopo il controller; `10⁴ f` è la fee in bps |
| `g_t`, `b⁻_t`, `B_t`, `Bhat_t` | differenze logaritmiche adimensionali | raw gap, soglia, excess-gap, excess eventualmente smussato |
| `z_t` | `basis_ticks`, unità continue di price-tick | `Bhat_t / ln(1.0001)`, non tick spacing né tick arrotondato |
| `k_basis` | frazione di fee per price-tick | guadagno configurato; target fee = `k_basis × z_t` |
| `h` | `fee_half_life`, blocchi | half-life di EWMA, non secondi né sotto-passi Heston |

Fonte proprietà pool: `core/uniswapv3_pool.py:117–124`; costante tick: `core/utils.py:98–99`. La formula usa il **prezzo P**, non la radice S: non introdurre un fattore due spurio. Un price-tick è la variazione logaritmica `ln(1.0001)`, distinta dallo spacing della griglia.

### Clock effettivo

1. Inizializzazione snapshot validato: `scripts/run.py:3863–3868`.
2. A ogni blocco si copiano `validated_S`, `validated_tick`, `validated_cex` nei riferimenti agenti (`4111–4113`). Il controller toxicity legge direttamente `pool.price` e `ref.m` (`3977–3979`), non prezzi futuri né `agent_S_ref` manipolati a posteriori.
3. `_update_preblock_dynamic_fee()` viene chiamato come prima azione dinamica del blocco (`4115–4125`); per toxicity il commit è immediato (`3994–3999`). `r = pool.r` è poi letto dalla fee **aggiornata** (`4125`).
4. Successivamente si costruiscono gli intenti durante i micro-step e si diffonde il CEX con `ref.diffuse_only()` (`5029–5058`). Il prezzo CEX che esiste **dopo** questa diffusione non entra nella fee già impegnata all'apertura.
5. L'arbitrage intent usa `cex_ref_for_agents`, snapshot validato ereditato, e viene accodato prima del replay (`5060–5065`). Replay e impatti avvengono dopo (`5225–5235`). Le serie `P_series`, `M_series` registrano la **chiusura** (`5260–5265`), non lo stato raw letto dal controller allo stesso indice.
6. Il nuovo snapshot validato viene assegnato a fine blocco (`5528–5530`), e diviene disponibile alla prossima apertura.

La fase 4 dello SVG è aggregata, non una lista esaustiva di ogni decisione LP: la proprietà rappresentata è la precedenza del controller rispetto alle azioni e alle innovazioni del blocco corrente. Le fasi non hanno durata grafica proporzionale al tempo fisico. Il ramo `lvr_fee_ewma` è diverso e ritardato (`4116–4122`, `5431–5434`); non usarlo per descrivere il clock toxicity.

## 2. Formula effettiva: raw gap, excess gap, smoothing

Per rispettare le guardie numeriche implementate, porre:

```text
P̃_t = max(P_t^open, 1e−18)
m̃_t = max(m_t^open, 1e−18)
g_t = |ln(P̃_t) − ln(m̃_t)|
b⁻_t = −ln(1 − f⁻_t)                    [codice: −math.log1p(−pool.f)]
B_t = max(0, g_t − b⁻_t)                [B_obs]
λ = exp(−ln(2) / max(1, h))
Bhat_t = λ Bhat_{t−1} + (1 − λ) B_t     [se fee_use_ewma = true]
Bhat_t = B_t                            [se fee_use_ewma = false]
z_t = Bhat_t / ln(1.0001)
u_t = k_basis × z_t                     [f_raw, target NON ancora applicato]
```

`Bhat_{−1} = 0` all'inizializzazione (`scripts/run.py:3227–3230`). EWMA include l'osservazione di **questa apertura**, non soltanto le aperture precedenti (`core/utils.py:106–123`). `fee_use_ewma=None` seleziona per toxicity lo smoothing come default storico; un override `false` lo disattiva (`scripts/run.py:2171–2176`). Non confondere il raw gap `g_t` con il raw **excess** `B_t`: entrambi precedono EWMA ma sono oggetti diversi.

Corrispondenza esatta delle istruzioni: `scripts/run.py:3977–3983` (soglia, log-gap, excess, EWMA, conversione in tick); `3985–3986` (diagnostiche); `3994–3999` (segnale toxicity e target). I logaritmi sono naturali. Per prezzi positivi ordinari `ln P − ln m = ln(P/m)`; non è invece `P/m − 1`, né `|P−m|/m`, né un gap monetario. Queste ultime espressioni non sono sostituzioni esatte. Lo SVG omette le guardie `max(…,1e−18)` per leggibilità e presuppone prezzi positivi ordinari.

### Soglia del segnale (fee ereditata)

Per `0 ≤ f⁻_t < 1`, sui prezzi positivi:

```text
B_t = 0  iff  |ln(P_t^open / m_t^open)| ≤ −ln(1 − f⁻_t)
         iff  1 − f⁻_t ≤ P_t^open / m_t^open ≤ 1/(1 − f⁻_t).
B_t > 0  iff  il raw log-gap supera strettamente la soglia.
```

L'uguaglianza è quindi dentro la zona di excess nullo. La banda è simmetrica in **log-prezzo**, non in differenza aritmetica dal midprice. Con EWMA, `z_t` può essere ancora positivo se `B_t=0`; il residuo della memoria non è un gap raw corrente positivo. La sottrazione della banda avviene **prima** dello smoothing. Il codice non sottrae né flash fee, né gas, né un costo totale di arbitraggio in `B_obs`.

## 3. Dal target alla fee effettivamente applicata

Definire `d_min = fee_step_bps_min / 10⁴`, `d_max = fee_step_bps_max / 10⁴`, `Δ_t = u_t − f⁻_t`, e `clip(x) = min(f_max, max(f_min, x))`. La funzione `_bounded_fee_step` implementa:

```text
candidate_t = clip(f⁻_t)                                      se |Δ_t| < d_min
candidate_t = clip(f⁻_t + sign(Δ_t) min(|Δ_t|, d_max))        altrimenti
f_t = candidate_t  se |candidate_t − f⁻_t| ≥ 1e−12
f_t = f⁻_t        altrimenti
```

Fonti: `scripts/run.py:3921–3929`, `3931–3948`, `3994–3999`. La disuguaglianza del deadband è **stretta**; esattamente alla soglia si procede al passo. Il target `u_t` non è clippato prima del calcolo del passo: il clamp è sul candidato finale. Non c'è un termine additivo `f0` nella formula toxicity. `f0` inizializza la fee, non è l'intercetta del target. La fee può scendere quando il segnale scende; non si garantisce aggiornamento se il target differisce meno del deadband o il clamp satura.

Il controller prima misura `B_t` con `f⁻_t`, poi applica `f_t`: **nessuna iterazione di punto fisso**, nessun ricalcolo del medesimo `B_t` con la nuova fee. L'excess-gap è quindi endogeno anche alla storia della policy attraverso la fee ereditata e lo stato del mercato.

La fee applicata è simmetrica (`fee_x_to_y_current = fee_y_to_x_current = pool.f`, `3998–3999`); i wrapper di esecuzione passano al pool la fee corrente e ne registrano l'uso contabile (`3883–3919`). `fee_series` è appendata a fine blocco (`5460–5464`): per toxicity è la fee già applicata all'apertura di quel blocco, non una raccomandazione per il successivo.

## 4. Non confondere soglia del segnale e banda target di esecuzione

Il modello conserva anche una banda target per l'arbitraggio, distinta dalla soglia usata per `B_obs`. Per la policy simmetrica toxicity:

```text
r_t = 1 − f_t
 a = 1 + flash_loan_fee
m_snapshot = cex_ref_for_agents = validated_cex ereditato
band_lo_target[t] = m_snapshot × r_t / a
band_hi_target[t] = m_snapshot × a / max(r_t, 1e−18)
```

Fonti: `scripts/run.py:2228–2230`, `4111–4125`, `5060–5065`; le medesime soglie sono usate dall'arbitraggio (`3728–3733`, `3834–3838`). La soglia signal usa **fee precedente** ed esclude il flash cost; la banda target usa **fee corrente** e lo include. Nel dominio ordinario `r_t>0` la half-width logaritmica della banda target è `−ln(1−f_t) + ln(a)`. Il centro rimane il **CEX di apertura congelato**, non il CEX successivo alla diffusione o alla chiusura.

La decisione operativa usa anche tolleranze (`P < lo × (1−1e−9)` nel ramo up) e controlli di profitto per size finita (`scripts/run.py:4787–4796`); il bordo analitico non certifica da solo un profitto netto. Liquidità, price impact, size e costi di finanziamento contano. Una figura della banda target sopra prezzi di chiusura non è una misura del gap osservato dal controller all'apertura.

## 5. Famiglie informative e interpretazione economica consentita

| Policy | Input del segnale fee nel codice | Famiglia informativa |
|---|---|---|
| `volatility_dex` | quadrato del log-return fra due osservazioni DEX pre-block | DEX-observed (solo segnale fee; non si dichiara oracle-free l'intero ABM) |
| `volatility_cex` | quadrato del log-return fra due osservazioni CEX pre-block | oracle-assisted |
| `toxicity` | log-gap DEX/CEX eccedente la banda della fee ereditata | oracle-assisted |

Fonti: `scripts/run.py:3958–3983`, `3988–3999`. Le famiglie restano separate. La presenza del riferimento CEX non implica un re-pegging del pool: questo controller aggiorna il cuneo di fee, non `pool.S` per riportarlo a `ref.m`. Non viene aggiunta una nuova architettura oracle.

Un gap oltre la banda ereditata segnala un possibile disallineamento rispetto al riferimento esterno: un arbitrageur potrebbe comprare dal lato relativamente economico e vendere dal lato relativamente caro, esponendo gli LP a esecuzione contro prezzi stale. Questa è la motivazione del nome storico `toxicity`, **non** la misurazione di un attributo privato dell'ordine. L'osservabile è lo stato dei prezzi e della fee, non un'etichetta di trader informato, una probabilità di perdita, il profitto netto futuro dell'arbitrageur o una misura universale di order-flow toxicity.

Non si misura LVR con `B_t` o `z_t`. La convenzione contabile A04 è residuale: per gli ordinari `LVR_residua = fee_convenzione − H`; con costi flash isolati la forma è `fee_convenzione − H − flash_cost`. Non è una misura indipendente delle perdite di arbitraggio e non coincide automaticamente con arb PnL (`docs/jedc_a04_accounting.md:34–41`). Il segnale è adimensionale/in tick; gli outcome contabili sono valorizzati in token1. La proxy non dimostra da sola né LVR realizzata né un suo cambiamento causale.

## 6. Perché non si presenta una figura empirica in questo task

Il raw gap e `B_obs` sono variabili locali del controller (`scripts/run.py:3977–3983`), mentre le diagnostiche aggiunte sono `basis_ticks` smussato e controller signal (`3985–3986`, `4023`). I prezzi nativi di blocco vengono registrati alla chiusura (`5260–5265`); i recorder possono essere disattivati in light/selective mode (`2986–2987`, `3038–3047`). Non si deve associare automaticamente `DEX_price[t]`, `CEX_price[t]` e `fee_series[t]` per ricostruire il segnale di apertura allo stesso t.

In una cache completa e compatibile potrebbe essere possibile ricostruire `open[t]` da `close[t−1]` per `t>0`, con `f⁻_t` dalla fee precedente. Servirebbero però inizializzazione esatta per t=0, opzioni effettive di smoothing, intera storia pre-warmup per EWMA, schema/versione dei recorder e sorgenti/config con hash riconciliati. Una serie già troncata al warmup non identifica lo stato EWMA iniziale. Qui **non viene dichiarata né eseguita questa ricostruzione**. Lo schema evita di inventare dati economici in assenza di una catena di provenienza verificata per una figura empirica.

## 7. Caption inglesi copy-ready

### Caption completa per il nuovo SVG

> **Information timing of the oracle-assisted excess-gap fee signal (conceptual schematic, not simulation results).** At block opening, the controller observes the inherited DEX price P, external CEX reference m and pre-update input fee f⁻. It computes the absolute natural-log price gap g = |ln P − ln m|, subtracts the inherited fee-band half-width b⁻ = −ln(1−f⁻), and truncates at zero: B = max(0, g−b⁻). Optional EWMA smoothing precedes conversion to continuous price-tick units, z = Bhat/ln(1.0001). A bounded step towards k_basis × z sets the symmetric fee f applied in the current block before current-block CEX diffusion and execution; B is not recomputed using f. Panel A describes the signal threshold, whereas panel B describes the distinct execution target band, which uses the current fee, flash-loan costs and the frozen opening CEX snapshot. Phase widths do not encode elapsed time. The signal is an oracle-assisted proxy for stale-price arbitrage exposure, not private information, measured LVR or net arbitrage profit. No predictive relationship, causal policy effect or shared-shock comparison is established by this schematic.

### Caption breve alternativa (non un secondo risultato)

> **Block-open signal and fee timing: a conceptual implementation schematic.** The oracle-assisted controller forms a positive-part absolute log DEX/CEX gap after subtracting the inherited fee band; optional EWMA and bounded fee adjustment determine the fee applied before the current block's innovations and executions. The signal threshold uses the previous fee and excludes flash financing; the execution target band uses the current fee, flash financing and the frozen opening CEX reference. No empirical trajectory is shown. This proxy is neither private information nor measured LVR, and the schematic provides no evidence of predictive accuracy or causal effectiveness.

Queste caption sono alternative per **questa** figura. Non attribuirle alle figure storiche senza una nuova verifica della loro provenienza, né presentare lo schema come sostituzione già integrata nel manoscritto.

## 8. Risposte ai reviewer (inglese, stato onesto)

### R1.9 — Motivare «toxic», non rinominare una misura inesistente

Originale, R1 p. 4 (rimando a p. 22 del paper): «I did not understand why this would be toxic … Help the reader and expand.»

> We agree that the term “toxicity” requires qualification. The implemented signal is a proxy for exposure to stale-price arbitrage: it measures the positive part of the opening absolute log DEX/CEX price gap after subtracting the band implied by the inherited input fee. Such a discrepancy can create incentives to trade against stale AMM quotes, but realised profitability also depends on trade size, liquidity, impact and financing costs. We have prepared a code-linked definition and a standalone timing schematic that explicitly separate the inherited-fee signal threshold from the current-fee execution target band. The proxy neither identifies private information nor directly measures LVR or future arbitrage profit. Predictive validation under a fixed fee has not been performed in this descriptive task, and no manuscript amendment is claimed here.

**Copertura:** motivazione e definizione chiarite nella nota; validità predittiva ed efficacia economica non verificate.

### R1.11 — Banda illeggibile nella figura originale

Originale, R1 p. 4: «I do not see any no-arbitrage band in the figure, I just cannot see it…»

> We acknowledge the visibility problem. The new standalone schematic explicitly labels two different objects: the inherited-fee threshold used to construct the signal, and the current-fee execution target band including flash-loan costs. It also identifies the frozen opening CEX snapshot and distinguishes opening observations from closing prices. The schematic contains no empirical path and is not presented as a corrected rendering of the original figure. Improving and checking the original empirical figure at final manuscript scale remains an integration step; no replacement of that figure or amendment of the manuscript has been made in this task.

**Copertura:** distinzione e leggibilità dello schema nuovo; **non chiuso** il problema della figura originale nel PDF del paper. Nessuna falsa dichiarazione di aver verificato la scala pagina di un manoscritto intoccabile.

### R1.12 — Il seed non dimostra allineamento degli shock

Originale, R1 p. 4: critica alla frase «attenuated in the same representative seed», esempio dei draw aggiuntivi che spostano gli input successivi, richiesta finale di salvare i numeri casuali per assegnare gli stessi draw agli stessi agenti nei modelli differenti. È stata letta l'intera osservazione, non interpretata come semplice preferenza grafica.

> We agree that a common seed alone does not establish a matched counterfactual experiment when branches consume random draws differently. This descriptive schematic contains no seed-selected trajectories or cross-policy comparison and therefore makes no claim of attenuation under common shocks. The separate A02 work documents an explicit indexed-input protocol and retained receipts/traces for checking the exogenous inputs intended to be shared; that evidence applies to the audited configurations, not automatically to historical figures or every future experiment. Endogenous actions, execution, impact and prices may still differ. Any future paired empirical figure must identify and verify its retained input evidence, while a comparison without such evidence must be labelled as separate illustrations rather than matched counterfactual paths. No new pairing audit or economic comparison was run for this task.

Fonte e limiti A02: `docs/jedc_a02_rng_protocol.md:7–9`, `48–60`, `70–83`. Questa nota non trasferisce ai vecchi grafici il protocollo `indexed_v1`, e non certifica le produzioni A05 attualmente in corso. **Copertura:** risposta metodologica corretta e rinvio all'evidenza separata; nessuna nuova validazione del confronto storico.

## 9. Verifiche, immutabilità e riproduzione senza simulare

- Prima di scrivere: acquisito un baseline SHA-256 dei file esistenti sotto `core/`, `scripts/`, `configs/`, `tests/`, `paper/` e dell'eventuale `ABM_paper.tex` in root. Il confronto finale riguarda i byte di lavoro **preesistenti**, inclusi i file già dirty e i manoscritti untracked, non il solo `git diff`.
- Verificare che tutte le citazioni `path:linea` puntino a file/range presenti e che i frammenti formula corrispondano alle istruzioni citate. Le soglie analitiche sono una riscrittura del codice, non una stima dai dati.
- SVG standalone con `title`, `desc`, `aria-labelledby`, quattro fasi ordinate, soglia signal e banda execution esplicitamente distinte; nessuna immagine esterna, nessun dato di simulazione incorporato, nessun clipPath.
- Il controllo XML e quello geometrico/rendering non costituiscono un test del simulatore, né una valutazione della figura storica al formato finale del paper.
- Non vengono lanciati pytest, runner scientifici, benchmark, stime o compilazioni LaTeX; nessun producer, configurazione, test o grafico paper viene modificato.

Comando di controllo XML, dalla root del repository:

```bash
/home/danielemdn/miniconda3/envs/main/bin/python -c "import xml.etree.ElementTree as E; r=E.parse('docs/figures/jedc_a12_signal_timing.svg').getroot(); assert r.attrib['viewBox']=='0 0 1800 1280'; print('SVG XML OK')"
```

### Esiti effettivamente verificati

- XML parse e attributi semantici: **PASS**; `viewBox="0 0 1800 1280"`, ID delle quattro fasi e delle due bande presenti, riferimenti accessibili `title`/`desc`, nessuna risorsa esterna e nessun clipPath.
- **6 hash di fonte** della tabella riconciliati; **16 riferimenti espliciti `path:linea`** controllati automaticamente per esistenza/range. I range abbreviati sono stati letti nel contesto delle funzioni citate. Verifica di corrispondenza letterale delle istruzioni log-gap, soglia fee, EWMA, conversione tick, target, deadband, clamp e banda target: **PASS**; parsing AST del simulatore senza eseguirlo: **PASS**.
- Rendering con `/usr/bin/google-chrome` già installato, nessuna installazione: **48 elementi text** controllati mediante `getBBox()`, nessun overlap fra testi, nessun testo fuori viewBox o dai margini interni dei pannelli. Il primo controllo aveva individuato un titolo troppo lungo nel primo pannello: accorciato a “1 Opening state”, poi controllo ripetuto con **zero violazioni**.
- PNG derivato `docs/figures/jedc_a12_signal_timing.png`, **1800 × 1280 pixel**, prodotto esclusivamente dal nuovo SVG con Chrome headless. Ispezione visiva del PNG: **PASS**, nessun clipping/overlap/problema di glifi visibile; natura concettuale e distinzione `f⁻`/`f` leggibili. Non è una verifica della resa nel paper, che resta fuori perimetro.
- Baseline di **315 file preesistenti protetti**: hash identici dopo le scritture e il rendering (**zero file cambiati**), inclusi i manoscritti e i producer già dirty/untracked. Nessun commit e nessuna modifica a test, configurazioni o asset del paper.

Wrapper HTML, script di verifica e receipt geometrico restano nello scratch di sessione, fuori dal repository: `$TMPDIR/a12_verify.py`, `$TMPDIR/a12_render_qa.html`, `$TMPDIR/a12_svg_geometry.json`, `$TMPDIR/a12_immutable_baseline.json`. Sono ausili tecnici di questa sessione, non dipendenze della figura. Il PNG è soltanto una derivazione del medesimo SVG, non un ulteriore grafico empirico.

## Limiti residui della fase descrittiva (storico)

A12 descrittiva non chiudeva da sola A12 predittiva, non selezionava policy o statiche, non rispondeva al benchmark oracle alternativo, non dimostrava identificazione dell'informazione privata e non risolveva automaticamente la leggibilità delle figure originali.

## Riconciliazione del parent (storico)
Handoff con limite iterazioni verificato sugli artefatti reali: sei hash fonte coincidenti, formule lette nel runner, XML/viewBox/48testi verificati e PNG ispezionato indipendentemente, senza clipping o sovrapposizioni. Lo SVG è uno schema standalone, non l'algoritmo completo: smoothing,inizializzazione e regola bounded esatta sono nella nota. Il simbolo m del primo pannello indica il riferimento all'apertura, uguale al validated_cex ereditato in questo ordine del loop, non il successivo CEX diffuso. I155file non-cache nel baseline protetto sono invariati al readback del parent; sei cache Python3.13 sono state rigenerate dai successivi test del parent, senza cambiamenti di fonti o manoscritti. La verifica storica315/315 del child non è reinterpretata come immutabilità futura delle cache. Evidenza strutturata e hash dei deliverable conservati in `abm_results/scenarios/jedc_revision_A05_benchmarks/execution_long_20261030_v1/parallel_preparation.json`.

## 10. Completamento empirico e grafico A12 (E20 / B31 / C14)

La parte predittiva e grafica di A12 (`R1.9`, `R1.11`, `R1.12`) è stata completata e integrata in `docs/jedc_a12_signal_results.md`, con driver `scripts/analysis/signal_diagnostics.py`, test `tests/test_signal_diagnostics.py`, configurazione `configs/experiments/jedc_A12_signal_diagnostics_v1.yml` e bundle `abm_results/scenarios/jedc_revision_A12_signal/pilot_1500_300_v1/`:

1. **Diagnostica a 4 policy ($T=1500$, finestra $[300,1500)$, $N=3$ seed `1701..1703`, protocollo `indexed_v1`):**
   - Sotto fee costante `matched_toxicity` ($5.5722$ bps), il gap assoluto di apertura $g_t = |\ln(P^{\text{DEX}}_{t-1}/m_{t-1})|$ predice positivamente la LVR flow del blocco $Y_t$ ($\mathrm{Pearson}(g_t,Y_t)=0.534\pm 0.044$, $\mathrm{Spearman}(g_t,Y_t)=0.387\pm 0.015$), e l'excess-gap $B_t=\max(g_t-f_{t-1},0)$ è ancora più associato ($\mathrm{Pearson}(B_t,Y_t)=0.633\pm 0.085$, $\mathrm{Spearman}(B_t,Y_t)=0.451\pm 0.020$).
   - Sotto le regole di volatilità (`volatility_dex` e `volatility_cex`), sia $g_t$ sia $B_t$ conservano correlazioni positive elevate ($\mathrm{Pearson}(B_t,Y_t)=0.571\pm 0.166$ e $0.627\pm 0.097$).
   - Sotto la regola `toxicity`, la correlazione sul gap grezzo resta positiva ($\mathrm{Pearson}(g_t,Y_t)=0.345\pm 0.021$, $\mathrm{Spearman}(g_t,Y_t)=0.468\pm 0.028$), mentre l'associazione sull'excess-gap $B_t$ si azzera ($\mathrm{Pearson}(B_t,Y_t)=0.012\pm 0.071$, $\mathrm{Spearman}(B_t,Y_t)=0.050\pm 0.017$) perché l'adeguamento endogeno di $f_{t-1}$ allarga la banda no-arbitrage durante le fasi di disallineamento persistente.
2. **Riconciliazione su orizzonte lungo ($T=13000$, finestra $[3000,13000)$, $N=6$ seed da A08 `q=0.5` e A09 `impact=1.0`):**
   - Conferma la stessa separazione qualitativa e quantitativa su $10\,000$ blocchi per replica: `matched_toxicity` ha $\mathrm{Pearson}(g_t,Y_t)=0.471\pm 0.043$, $\mathrm{Pearson}(B_t,Y_t)=0.514\pm 0.047$; `toxicity` ha $\mathrm{Pearson}(g_t,Y_t)=0.334\pm 0.059$, $\mathrm{Pearson}(B_t,Y_t)=0.084\pm 0.078$.
3. **Visibilità della banda a scala pagina (`R1.11`):**
   - Generata `paper/images/jedc_a12_microstructure_band_visibility.pdf` (e `.png`) dai dati trattenuti `paper/tables/microstructure_price_zoom_values.csv`, con pannello superiore di prezzo (includendo inset zoom sugli step $4920\text{--}4955$) e pannello inferiore esplicito di disallineamento relativo $(P^{\text{DEX}}_t - m_t)/m_t$ in bps contro la banda no-arbitrage simmetrica $\pm 2.0$ bps ($1$ bps pool fee + $1$ bps flash-loan cost).
   - Generata `paper/images/jedc_a12_signal_lvr_diagnostics.pdf` (e `.png`) con profili binned di $Y_t$ e correlazioni per replica sulle quattro policy.
   - Entrambe le figure e il testo corrispondente (`B31`) sono stati integrati in `paper/ABM_paper.tex` e compilati in `paper/ABM_paper.pdf`.
