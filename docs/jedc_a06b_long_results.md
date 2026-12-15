# A06b — Risultati lunghi con domanda noise sensibile alle fee

## Stato e messaggio principale

Analisi dei risultati verificati, senza nuove simulazioni e senza modificare manoscritto o bundle originale. Ricostruzione indipendente delle statistiche dai CSV completata e riconciliata con la diagnosi economica indipendente `economic_diagnostic_review_v1.md` nella provenienza lunga: numeri primari, raccordo pagatori/coorti e funnel concordi. Il simbolo G nella tabella attività della diagnosi secondaria indica input lordo per secondo; qui G_c indica esclusivamente il gap di H definito sotto.

La sensibilità della domanda riduce fortemente H degli LP ordinari. Non elimina però, nei tre seed e nei livelli studiati, il vantaggio della policy price-gap rispetto alla costante congelata di 5.5722 bps o al riferimento di 1 bps. Occorre distinguere robustezza del confronto relativo da conservazione del profitto assoluto: quest'ultimo non è conservato. Non è dimostrata la superiorità sulle migliori fee statiche nel nuovo ambiente.

## Protocollo e significato delle quantità

Fonte: `abm_results/scenarios/jedc_revision_A06b_elastic/long_13000_3000_10workers_v1/`, certificata da `abm_results/provenance/jedc_A06b_long_13000_3000_10workers_v1/completion_readback.json`.

- Model1, JIT off, seed 1201/1202/1203; finestra primaria [3000,13000), blocchi di 5 s. H è PnL coperto rispetto al benchmark, espresso in token1 sulla finestra: non rendimento annualizzato o profitto non coperto.
- Intensità noise: lambda_ref exp[-kappa(f_bps−1)], lambda_ref=0.16/s. Livelli kappa: zero, ln(2)/9 e ln(10)/9 bps^-1. Le etichette 50% e 10% indicano il flusso atteso a 10 bps rispetto a quello a 1 bps, non il flusso effettivamente osservato in ciascuna policy.
- Controllo 5.5722 bps congelato da A05; non rifittato, non uguale alla fee media dinamica nel nuovo campione. Statica 1 bps eseguita una volta per seed e riusata nei confronti: 21 traiettorie effettive, non 27 e non nove repliche indipendenti del riferimento.
- Tutti i ± nelle tabelle dei livelli sono SD campionarie tra tre seed, ddof=1. MCSE dei contrasti è riportato separatamente. Nessun p-value o soglia critica stimata dai tre punti.
- Quota smart DEX = esecuzioni smart DEX / (DEX+CEX), calcolata per seed prima della media. Non è quota di mercato totale né quota dei volumi.

## 1. Livelli: H, partecipazione e attività

| Policy | Sensibilità | H ordinari, media ± SD (token1) | Quota smart DEX | Arrivi noise medi | Fee media (bps) |
|---|---|---:|---:|---:|---:|
| Price-gap | Nessuna | 142.37 ± 2.29 | 30.87% | 7980 | 5.186 |
| Price-gap | 50% a 10 bps | 80.38 ± 7.60 | 30.87% | 6232 | 4.939 |
| Price-gap | 10% a 10 bps | 26.86 ± 14.30 | 30.98% | 4207 | 4.674 |
| Costante 5.5722 bps | Nessuna | 65.18 ± 24.61 | 14.37% | 7980 | 5.572 |
| Costante 5.5722 bps | 50% a 10 bps | 14.98 ± 25.08 | 14.25% | 5615 | 5.572 |
| Costante 5.5722 bps | 10% a 10 bps | −47.06 ± 19.47 | 14.20% | 2466 | 5.572 |
| Costante 1 bps | Invariante, riferimento condiviso | −149.59 ± 26.93 | 31.02% | 7980 | 1.000 |

H price-gap scende del 43.54% nello stress intermedio e dell'81.13% in quello forte rispetto alla propria baseline. Rimane positivo in ciascuno dei tre seed: nello stress forte 15.66, 42.96, 21.96 token1. La costante 5.5722 bps ha H negativo in un seed nello stress intermedio e in tutti e tre nello stress forte; 1 bps è negativo in tutti e tre.

La quota smart price-gap non collassa: le esecuzioni smart DEX medie sono circa 2465, 2465 e 2474. Ma l'attività non è invariata: gli arrivi/esecuzioni noise diminuiscono e il valore lordo scambiato dagli utenti del pool (incluse operazioni di arbitraggio) scende da 549591 a 392663 token1 nella policy price-gap, −28.55%. Questo valore lordo è sommato ai prezzi contemporanei degli swap, non un controvalore a prezzo finale. Non confondere quota condizionale smart stabile con volume totale preservato.

## 2. Vantaggio relativo: confronto entro seed

G_c(kappa)=H_price-gap(kappa)−H_c(kappa), D_c(kappa)=G_c(kappa)−G_c(0). Differenze costruite prima di aggregare sui seed; non sottrazione delle SD marginali.

| Controllo | Sensibilità | G medio | SD(G) | MCSE(G) | D medio | SD(D) | MCSE(D) |
|---|---|---:|---:|---:|---:|---:|---:|
| 5.5722 bps | Nessuna | 77.19 | 26.63 | 15.37 | 0.00 | 0.00 | 0.00 |
| 5.5722 bps | 50% a 10 bps | 65.40 | 21.96 | 12.68 | −11.79 | 6.90 | 3.99 |
| 5.5722 bps | 10% a 10 bps | 73.93 | 14.95 | 8.63 | −3.27 | 19.04 | 10.99 |
| 1 bps condiviso | Nessuna | 291.96 | 29.00 | 16.75 | 0.00 | 0.00 | 0.00 |
| 1 bps condiviso | 50% a 10 bps | 229.97 | 24.50 | 14.15 | −61.99 | 7.95 | 4.59 |
| 1 bps condiviso | 10% a 10 bps | 176.45 | 21.67 | 12.51 | −115.51 | 14.88 | 8.59 |

G è positivo in ogni seed per entrambi i controlli a tutti i livelli. Rispetto a 5.5722 bps, l'erosione descrittiva della media del gap è 15.28% nello stress intermedio e 4.23% nello stress forte: non è monotona. Per lo stress forte i D individuali sono −12.10, +18.58, −16.29: non è supportata un'erosione certa o monotona né l'assenza di qualunque effetto. Rispetto a 1 bps il gap si contrae più nettamente, del 21.23% e 39.56%, pur restando positivo. Queste percentuali sono rapporti tra medie con gap iniziale positivo, non medie di rapporti o stime di un'elasticità empirica.

## 3. Commissioni: distinguere dipendenza dal flusso noise e origine del gap

Fee-flow agli LP ordinari, media sui seed, token1 valutati al momento dei trasferimenti; già compreso in H, non da aggiungere una seconda volta.

| Policy/sensibilità | Smart | Noise | Arbitraggio | Totale |
|---|---:|---:|---:|---:|
| Price-gap / nessuna | 30.48 | 135.16 | 207.43 | 373.06 |
| Price-gap / intermedia | 29.45 | 83.47 | 195.08 | 308.00 |
| Price-gap / forte | 27.68 | 42.40 | 178.29 | 248.37 |
| 5.5722 bps / nessuna | 14.77 | 154.76 | 130.51 | 300.04 |
| 5.5722 bps / intermedia | 14.33 | 108.21 | 121.79 | 244.34 |
| 5.5722 bps / forte | 14.12 | 49.08 | 111.81 | 175.00 |
| 1 bps / riferimento | 5.58 | 27.66 | 44.37 | 77.61 |

La dipendenza dal flusso noise è evidente nei livelli: per price-gap il fee-flow noise scende da 135.16 a 42.40. Nel passaggio baseline→stress forte, il fee-flow complessivo cala di 124.69, mentre il residuo LVR contabile cala soltanto di 9.18: la differenza ricostruisce il calo di H di 115.51, con flash cost nullo. Questo è un raccordo contabile, non una misura indipendente di adverse selection.

Il vantaggio rispetto alla costante, invece, non coincide con incassare più fee dai noise: la componente noise del fee-gap è negativa a tutti i livelli (−19.60, −24.74, −6.68). Le componenti arbitraggio sono +76.92, +73.29, +66.48, e quelle smart +15.71, +15.11, +13.56. La maggiore componente positiva del fee-gap proviene quindi dall'arbitraggio. Non è un'identificazione causale separata: quantità, prezzi, distribuzione della liquidità e fee cambiano endogenamente; fee pagate dagli arbitraggisti non equivalgono al loro profitto né a una misura di benessere.

Il risultato non sembra un semplice trasferimento dagli LP seed agli ordinari: H medio della coorte seed price-gap è positivo e superiore al controllo a tutti i livelli (19.79, 12.71, 5.91); anche H all-LP resta positivo (162.16, 93.09, 32.77). Le medie active/passive e i contrasti per ciascuna coorte sono disponibili nei CSV originali e ricostruiti. Non si inferisce distribuzione individuale da medie di coorte.

## 4. Perché lo stress non equivale a eliminare tutti i noise

Nello stress forte l'intensità media realmente applicata è circa 0.08392/s con price-gap contro 0.04967/s con 5.5722 bps, da 0.16/s al riferimento. Gli arrivi noise non sono azzerati e quasi tutti sono eseguiti; non è osservato un contatore di bisogni latenti rinunciati.

La fee media price-gap scende da 5.186 a 4.674 bps, ma non va inserita da sola nell'esponenziale: nello stress forte questo darebbe circa 0.06251/s invece di 0.08392/s ottenuto integrando le intensità effettive. Il controller attraversa fee diverse; circa il 7.6% dei blocchi della finestra è sotto 1 bps, dove la domanda aumenta secondo la regola approvata. Il fatto che la media osservata degli arrivi sia vicina a quella prevista valida la lettura dell'esposizione, non stima kappa da dati reali.

## 5. Cosa dire al reviewer e come cambia il lavoro residuo

Risposta sostenibile: la partecipazione fee-elastica è stata introdotta senza trasformare i noise in router DEX/CEX. La riduzione del flusso comprime fortemente H assoluto. Nei tre seed e negli stress scelti il vantaggio price-gap sui due controlli mantenuti non scompare, senza un collasso della quota smart sul DEX. Il gap sul controllo baseline-calibration-matched non cala monotonamente; il controllo a 1 bps mostra invece una contrazione maggiore. Non sostenere che ogni vantaggio dipenda soltanto da domanda captive perfettamente inelastica, né che la dipendenza dal flusso noise sia trascurabile.

Il disegno risponde alla sensibilità richiesta nel perimetro Model1, JIT off, q_ref=0.5. Non identifica l'ottima fee statica con domanda elastica, il valore puro dell'adattività a fee medie uguali, il welfare, una curva empiricamente stimata o un'interazione con JIT. N=3 limita la precisione e la generalizzazione. La decisione di escludere 100 bps resta rispettata; nessun risultato di A05/A06a/A07 è cancellato o riclassificato.

Diagnosi indipendente completata e raccordata; bozza quantitativa R2.2 disponibile in A13/E17/B28, non inviata. Da fare: decidere l’integrazione dei risultati e limiti nel manoscritto, solo con autorizzazione. Non servono per chiudere questo confronto un nuovo refit, un'altra fee scelta dai risultati o un incrocio JIT×elasticità. Un aumento dei seed sarebbe pertinente a una richiesta di maggiore precisione; non è autorizzato automaticamente e non è necessario per rendere visibile l'attuale forte dipendenza dei livelli. Una risposta preparata non è una risposta inviata o accettata.

## Riproduzione, verifiche e artefatti

Script: `abm_results/provenance/jedc_A06b_long_13000_3000_10workers_v1/analyze_long_results.py`.

Esecuzione reale: `/home/danielemdn/miniconda3/envs/main/bin/python -E abm_results/provenance/jedc_A06b_long_13000_3000_10workers_v1/analyze_long_results.py`. Il comando rifiuta la root già esistente; un nuovo tentativo deve usare un nome nuovo nel solo consumer, mai sovrascrivere il bundle o i risultati dell'analisi.

Test: `PYTHONPATH="$PWD" /home/danielemdn/miniconda3/envs/main/bin/pytest -q abm_results/provenance/jedc_A06b_long_13000_3000_10workers_v1/test_economic_analysis.py` — 4 PASS. Il primo tentativo senza il path di progetto è fallito in collection, non nei test scientifici; la seconda esecuzione corretta è GREEN.

Il consumer autentica i nove CSV contro la receipt di completamento, ricostruisce 486 righe summary e 648 righe dei contrasti G/D, controlla identità di coorte e H=fee−residuo−flash, quota smart e somma dei fee-flow per pagatore. Per le intensità legge serie native e marker ancorati all'inventario della verifica read-only. Non ripete l'audit completo dei ledger: usa esplicitamente la verifica conclusa del producer. Nessuna simulazione o modifica ai file scientifici originali.

Root separata: `abm_results/scenarios/jedc_revision_A06b_elastic/analysis_long_13000_3000_v1/`.

- `ordinary_levels.csv`: livelli e incertezza, 7 combinazioni effettive.
- `paired_seed_contrasts.csv`, `paired_contrasts.csv`: G/D per seed e riepiloghi per tutte le coorti/metriche.
- `ordinary_fees_by_payer_seed.csv`, `ordinary_fees_by_payer.csv`: raccordo pagatori→LP ordinari.
- `noise_exposure.csv`: esposizione integrata e confronto con il plug-in scorretto della fee media.
- `H_participation.html`, `paired_advantages.html`: figure autonome, barre SD e seed, non grafici del manoscritto. Rendering browser verificato: 7 tracce nella prima, 16 tracce/48 punti nella seconda.
- `analysis_manifest.json`: input/output e hash del consumer, finestra, unità e limiti.
