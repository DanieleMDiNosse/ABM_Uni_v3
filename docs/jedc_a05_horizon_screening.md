# A05 — Screening della sensibilità a durata e burn-in

## Stato e domanda
Screening chiuso nel perimetro descrittivo verificato; review del disegno, grafici e codice riconciliate.36traiettorie,2592righe finestra,7776summary e1296confronti temporali adiacenti; exit0 in10m25.93s. Chiusura `execution_20261030/closure.json`. Questo non chiude la valutazione economica definitiva A05, non avvia A06 e non certifica600blocchi o un burn-in sufficiente.

Domanda: quanto dipendono PnL, fee/LVR residuale, attività LP e volumi/routing dall'avvio, dalla durata osservata e dal burn-in? Il confronto di bande temporali può evidenziare deriva; non prova stazionarietà, equilibrio o superiorità generale.

## Disegno
`configs/experiments/jedc_A05_horizon_screening.yml`; stessa base `configs/scenarios/jedc_revision_A05_benchmark_pilot.yml`. Model1 principale e Model0 controllo, JIT disabilitato. Statiche fisse1/30/100bps, volatility_dex (dipendenza decisionale DEX), volatility_cex e toxicity (oracle-assisted). Guadagni e regole invariati.

36traiettorie:2modelli×6policy×3seed410/411/412, ciascuna fino a600blocchi B5s. Prefissi40/200/600blocchi con burn-in0/20%/50%, e bande disgiunte[0,200),[200,400),[400,600) di durata uguale. I prefissi derivano dalla medesima traiettoria massima: niente simulazioni ridondanti o presunzione che le finestre siano repliche indipendenti. Test reali T3/T6 su entrambi i modelli e tutte le quattro regole simmetriche confermano uguaglianza esatta dei prefissi native e ledger nel perimetro senza JIT usato.

Questo insieme di fee è un controllo della sensibilità temporale, non una nuova calibrazione o selezione. La selezione della statica e il mean matching della futura valutazione manterranno il protocollo calibration-only e un nuovo split separato. I seed dello screening non diventano test set non visto.

## Metriche e unità
- H: PnL hedged aggregato della coorte, token1; differenza degli snapshot agli endpoint a−1/b−1 per[a,b).
- H_per_second: H/((b−a)*B), token1/s. Il tempo è fisico, non numero di righe; i livelli cumulativi restano separati dai tassi.
- H_return_per_second: H/(capitale iniziale*secondi), solo con capitale iniziale positivo, altrimenti null. Non equivale a rendimento sul capitale effettivamente impiegato/in range.
- Fee-flow/secondo e LVR residuale flow/secondo conservano la valorizzazione A04; LVR non è una misura indipendente delle perdite di arbitraggio.
- Mint/burn: conteggi reali e operazioni/s. Non sono numero di LP distinti attivi né prova di completa attivazione della popolazione.
- Volume: input lordo DEX valorizzato al CEX mid pre-swap, token1 e token1/s; contesto dell'intero pool ripetuto nelle righe coorte, non attribuzione maker.
- Fee media: media temporale della schedule simmetrica nella finestra, inclusi blocchi senza swap.
- Routing: rapporto dei conteggi smart DEX/(DEX+CEX) nella finestra, null con denominatore zero. Non media dei rolling ratio.

Media e SD campionaria ddof1 sono calcolate fra seed entro modello/policy/coorte/finestra. Le bande della stessa traiettoria non aumentano N. I confronti tra bande adiacenti sono paired per seed, seconda−prima, con SD e MCSE distinte; un rapporto indefinito non viene scartato per selezionare complete cases. Non sono test di equivalenza o stazionarietà.

## Implementazione, verifiche e costo
Nuovo orchestratore `scripts/analysis/screen_horizons.py` riusa simulatore, checkpoint/provenienza A05 e contabilità A04. Nuovi output sotto una root separata; niente modifiche al motore, a default, a scenari precedenti o ai manoscritti. Manifest e piano finestre vengono scritti prima dei run. Il resume verifica fonti e configurazioni; verify ricostruisce le tabelle senza scrivere o risimulare.

Test-first: import modulo assente RED;18test GREEN, inclusi8casi reali di equivalenza dei prefissi, finestre/tassi/endpoint, seed nuovi, durata bande e vero process pool con readback/resume.85test focalizzati complessivi passati in14.83s; Ruff nuovi file e diff-check passati. La suite completa è stata poi eseguita con i file grafici finali (vedi sotto).

Suite canonica successiva488passed in38.74s, inclusi12test grafici. Il gate sui prefissi è stato esteso all'evidenza trattenuta:12simulazioni corte T40, un seed per entrambi i modelli e tutte le sei policy effettive, confrontate con i corrispondenti T600. Configurazioni uguali salvo T/output, native esattamente uguali nel prefisso, snapshot e tutte le sei liste eventi esattamente uguali; `execution_20261030/prefix_equivalence.json`. Questi12run di verifica sono distinti dalle36traiettorie scientifiche. La schedule theta risolta è null in tutti i36run e JIT disabilitato; questa condizione è essenziale: nel motore una schedule theta nonnull divide i regimi in funzione di T e può invalidare l'equivalenza. Non estendere il risultato a quel caso.

Preflight reale200blocchi:12.582s simulatore,0.289s per3finestre. Proiezione lineare del solo simulatore: circa5.66min ideali a4worker per il batch; non una garanzia e non include overhead/scalabilità non lineare. Il primo health-check vedeva il parent e4worker attivi, ciascuno vicino a100%CPU e circa103000KiB RSS, MemAvailable circa13GB. RSS non è memoria privata sommabile; la telemetria per worker conserva l'high-water del processo, non un picco isolato per ogni traiettoria.

## Artefatti e riproduzione
Root eseguita e riletta: `abm_results/scenarios/jedc_revision_A05_horizons/screen_20261030/`; log/risorse: `execution_20261030/`. Preflight distinto: `preflight_20261030/`.

    python -m scripts.analysis.screen_horizons --config configs/experiments/jedc_A05_horizon_screening.yml --output abm_results/scenarios/jedc_revision_A05_horizons/NEW_screen
    python -m scripts.analysis.screen_horizons --config configs/experiments/jedc_A05_horizon_screening.yml --output abm_results/scenarios/jedc_revision_A05_horizons/NEW_screen --resume
    python -m scripts.analysis.screen_horizons --config configs/experiments/jedc_A05_horizon_screening.yml --output abm_results/scenarios/jedc_revision_A05_horizons/NEW_screen --verify

Tabelle attese: `window_replicas.csv`, `summary.csv`, `temporal_paired.csv`. Ledger/native/receipt/config rimangono per ogni traiettoria, con checkpoint e hash. Le risorse sono diagnostica operativa separata dalle metriche scientifiche. Nessuna conclusione dai file parziali.

Prima della chiusura: leggere risultati e risorse effettivi, verificare tabelle/coupling/sorgenti, grafici alle scale pertinenti e review. Se la dipendenza dal tempo resta evidente o l'incertezza è ampia, proporre una seconda estensione controllata; non dichiarare automaticamente600blocchi sufficienti.

## Readback e riconciliazione del disegno
- Tutti i36checkpoint e17fonti correnti corrispondenti verificati,144hash dei file di evidenza ricontrollati alla chiusura. Tassi e contabilità ricostruiti dal ledger A04; manifest/config/receipt e shared input entro modello/seed controllati. Review codice `deleg_324138b3` PASS circoscritto al disegno attuale, riconciliata dal parent; il gate osservato non è autenticazione o replay RNG indipendente.
- Parent ha rieseguito il probe avversariale su un bundle isolato T6: verify senza simulazione e con byte/mtime invariati; resume senza chiamare simulate; sette corruzioni respinte (fonte omessa, piano alterato, finestre alterate, native corrotto in resume, hash checkpoint omesso, config e receipt incoerenti anche dopo rehash). Verificati capitale iniziale nullo/JIT, routing indefinito e null propagato a tutti gli aggregati delle differenze senza selezione complete-case. Script archiviato `execution_20261030/review_probe.py`, output `review_probe_parent.log`, exit0; verifica ad hoc distinta dalla suite488test. Il controesempio con theta schedule nonnull produce prefissi diversi in PnL e routing: conferma il limite già dichiarato, non un difetto del disegno eseguito con theta null. Nessun sorgente scientifico modificato per la riconciliazione.
- Review disegno `deleg_d935f679`: prefissi e bande sono oggetti diversi, burn-in non azzera agenti/capitale; Model0 è controllo di composizione e non mercato LP immobile. Le review e i cooldown/k_out hanno scale più lente dell'EWMA fee; non dedurne un burn-in sufficiente per sola moltiplicazione di quei clock.
- Oltre ai1296contrasti adiacenti del bundle, ricalcolate tutte le tre coppie di bande (inclusa ultima−prima) in `execution_20261030/all_temporal_pairs.csv`:1944righe. Calcolo indipendente con statistics.mean/stdev e riconciliazione dei1296originali a atol1e-15/rtol1e-12; hash e formula in `all_temporal_pairs_provenance.json`. Le SD delle differenze non sono sommate e N resta3.
-24PNG e24HTML realmente prodotti per modello/coorte e tipo diagnostico in `figures_20261030/`,49artefatti hash-verificati incluso sorgente plot. Ispezionati3PNG ordinary: testo/assi/legenda senza clipping, ma sovrapposizioni locali di linee/barre e compressione delle serie basse; CSV/HTML restano disponibili. Non asset del manoscritto. Handoff grafici `deleg_80f36832` ricevuto con limite iterazioni e riconciliato con esecuzione reale del parent: sorgente/input/49hash coincidono, Ruff sui due file PASS. Ultimo pytest canonico488passed in36.53s,exit0; nessun sorgente cambiato dopo. La fixture IO del child da sola non certificava il bundle reale, verificato invece dal parent.
- Tempo totale osservato10m25.93s, CPU user2415.08s, massimo RSS di processo196372KiB (non somma del pool). Maggiore della proiezione del solo simulatore: include validazioni ripetute, IO e processi; non gonfiare il budget basandosi soltanto su una stima lineare. Risorse `execution_20261030/resource.txt`.
- Hash dei manoscritti e di tutti i17produttori A04 invariati. Nessun commit/push, modifica del motore o avvio A06. Stato integrato in `execution_20261030/parent_reconciliation.json`.

## Osservazioni descrittive
H degli LP ordinari per secondo (token1/s), media±SD campionaria fra i3seed. Bande ciascuna di1000secondi: gli endpoint fisici sono[0,1000),[1000,2000),[2000,3000). Non sono nove repliche e le barre SD non sono intervalli di confidenza.

Model1:

| Policy | Banda iniziale | Banda centrale | Banda finale |
|---|---:|---:|---:|
|static_1bps|-0.001394 ± 0.001438|-0.001168 ± 0.000677|-0.001905 ± 0.001755|
|static_30bps|+0.009046 ± 0.001790|+0.015954 ± 0.005015|+0.022979 ± 0.011339|
|static_100bps|+0.032846 ± 0.009733|+0.061815 ± 0.021840|+0.073752 ± 0.028189|
|volatility_dex|-0.000803 ± 0.001394|+0.000421 ± 0.000837|+0.001598 ± 0.002382|
|volatility_cex|-0.000135 ± 0.000520|+0.000093 ± 0.000460|+0.000033 ± 0.000926|
|toxicity|+0.001372 ± 0.000695|+0.002732 ± 0.001144|+0.004679 ± 0.002473|

Model0:

| Policy | Banda iniziale | Banda centrale | Banda finale |
|---|---:|---:|---:|
|static_1bps|-0.000015 ± 0.000080|+0.000290 ± 0.000163|+0.000253 ± 0.000230|
|static_30bps|+0.001369 ± 0.000202|+0.006302 ± 0.004434|+0.009877 ± 0.001650|
|static_100bps|+0.006746 ± 0.002781|+0.015698 ± 0.008183|+0.030409 ± 0.000952|
|volatility_dex|+0.000422 ± 0.000402|+0.003158 ± 0.002646|+0.003329 ± 0.001411|
|volatility_cex|+0.000101 ± 0.000013|+0.000474 ± 0.000265|+0.000789 ± 0.000184|
|toxicity|+0.000802 ± 0.000238|+0.005289 ± 0.004568|+0.004210 ± 0.000425|

Non è soltanto un aumento del livello cumulativo dovuto alla durata: cambiano le medie di H/secondo. Per static100bps in Model1 l'ultima−prima banda è+0.040905token1/s, SD0.019163 e MCSE0.011064; in Model0+0.023664, SD0.002382 e MCSE0.001375. Sono contrasti descrittivi, senza soglia economica di equivalenza/stazionarietà fissata prima dei risultati.

Il burn-in conta ancora: sul prefisso massimo di Model1, H/secondo static100bps è0.056137 senza burn-in,0.064083 con20% e0.071897 con50%; toxicity0.002928,0.003438,0.004340. Per volatility_dex la media cambia segno tra bande iniziali e finali, con SD ampia. Nessun burn-in va scelto per ottenere un segno desiderato.

Anche gli aggregati per coorte evolvono diversamente: in Model0 static100bps H/secondo ordinary passa da0.006746 a0.030409, mentre all_lp passa da0.052978 a0.070181 e seed da0.046233 a0.039772. Questo giustifica mantenere il dettaglio distributivo, ma non identifica causalmente la parte dovuta a redistribuzione delle posizioni rispetto a variazione della domanda o del mercato. Mint/burn sono azioni aggregate, non copertura di tutti gli agenti.

## Conseguenza per il prossimo disegno
Lo screening non giustifica certificare600blocchi o un burn-in standard come sufficienti. Serve una scelta esplicita dell'orizzonte economico oppure un'ulteriore estensione controllata per diagnosticare quanto persistano questi transitori; non basta aumentare le repliche di un estimatore ancora sensibile alla finestra. Non si impone convergenza al simulatore, che può avere dinamiche di capitale endogene non stazionarie. Il futuro confronto può essere legittimamente a orizzonte finito, purché quel tempo sia motivato e comune a tutte le policy. Nessun ulteriore esperimento definitivo lanciato dopo questo screening.
