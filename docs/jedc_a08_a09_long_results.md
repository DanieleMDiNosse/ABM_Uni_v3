# A08/A09 — analisi dei risultati lunghi

## Stato e protocollo

Analisi eseguita sui lunghi completati e verificati:30run A08 e12run A09, T13000 con finestra primaria **[3000,13000)**, durata50000secondi. Tre seed indipendenti per campagna (A08:1501–1503; A09:1601–1603), non504repliche indipendenti. Model1, JIT disattivato, arrivi smart/noise0.16/s, risposta noise alle fee disattivata. Nessuna nuova simulazione o modifica al manoscritto.

Ordine delle composizioni: **attivi/passivi**, quote del numero di100LP strategici. Capitale iniziale totale, budget per agente e bootstrap seed fissi; liquidità/posizioni, fee, attività e prezzi successivi sono endogeni. LP ordinari=active+passive; all_lp=ordinari+seed/background (JIT nullo). H è PnL hedged, fee sono flussi valorizzati in token1; LVR è il residuo fee−H−costi flash, non una seconda misura indipendente di adverse selection.

Price-gap è la policy `toxicity`; controllo statico5.572202735677404bps congelato da A05, non refittato e non necessariamente uguale alla fee dinamica media di queste run. Nessuna statica100bps e nessuna frontiera statica identificata.

Statistiche indipendenti dai producer: media, SD campionaria ddof1 e MCSE su tre seed. G=H_price-gap−H_costante entro seed; D=G_setting−G_reference entro seed. Riferimento composizione50/50 in A08, impattoON in A09. Null propagati senza complete-case o epsilon; rapporti definiti soltanto con denominatore strettamente positivo. Una SD non è un intervallo di confidenza; N3 non stabilisce equivalenza o generalità.

Consumer `abm_results/provenance/jedc_A08_A09_long_13000_3000_10workers_v1/analyze_long_results.py`. Autenticati tutti i CSV mediante la ricevuta della campagna e i252raw obbligatori mediante i marker; ricostruiti H, fee, costi e ricchezza ai due endpoint per42celle, senza ripetere il full audit contabile. Hash dei marker non costituiscono difesa da riscrittura coordinata. Diagnosi economica indipendente `economic_review_v1.md` riconciliata: livelli, contrasti appaiati, coorti e attività concordi; report autenticato nella provenienza lunga. I suoi controlli CSV non sono un secondo replay del ledger.

## 1. A08 — la composizione modifica il risultato aggregato, non soltanto la spartizione delle fee

Valori token1, media ± SD. Il vantaggio G usa SD delle differenze appaiate, non combinazione delle SD marginali.

| Attivi/passivi | H ordinari price-gap | H ordinari costante | G price-gap−costante |
|---|---:|---:|---:|
| 20/80 | 216.55 ± 4.93 | 136.46 ± 12.36 | 80.08 ± 16.38 |
| 40/60 | 152.74 ± 8.63 | 100.94 ± 19.15 | 51.80 ± 13.03 |
| 50/50 | 128.78 ± 8.22 | 83.57 ± 20.74 | 45.21 ± 14.96 |
| 60/40 | 113.72 ± 4.79 | 64.25 ± 24.14 | 49.47 ± 22.33 |
| 80/20 | 92.77 ± 7.78 | 31.07 ± 27.41 | 61.70 ± 24.46 |

H diminuisce all'aumentare degli attivi nelle cinque composizioni osservate, per entrambe le policy. Il vantaggio relativo price-gap resta positivo in ciascuna composizione e in ciascun seed; non è invece monotono nella composizione. Non si conclude che più passivi siano socialmente ottimali: la partecipazione smart e il volume cambiano in senso opposto.

| Attivi/passivi | Fee ordinari price-gap | LVR residuale ordinari price-gap | H all_lp price-gap | Fee all_lp price-gap | Quota smart DEX price-gap |
|---|---:|---:|---:|---:|---:|
| 20/80 | 320.14 | 103.59 | 266.00 | 375.94 | 27.04% |
| 40/60 | 330.50 | 177.76 | 178.76 | 362.81 | 29.26% |
| 50/50 | 344.66 | 215.88 | 149.02 | 371.65 | 30.30% |
| 60/40 | 362.72 | 249.00 | 131.12 | 386.62 | 31.00% |
| 80/20 | 402.55 | 309.78 | 112.48 | 432.20 | 31.80% |

Da20/80 a80/20, H ordinario price-gap varia di-123.78token1 (-57.16% del livello20/80); H all_lp varia di-153.52token1 (-57.71%). Non è uno spostamento puramente interno dagli ordinari al background, perché cambia anche il totale. La scomposizione contabile è:

    delta H ordinari = delta fee − delta residuo LVR
                    = +82.41 − +206.19
                    = -123.78 token1.

Le fee aumentano, ma il residuo aumenta di più. Non chiamare questa identità una stima causale del solo canale di rischio o una misurazione indipendente della LVR.

La quota smart DEX price-gap passa da27.04% a31.80%, mentre l'input lordo del pool passa da443,002.61 a620,664.61token1. È input lordo valorizzato, non volume economico unico o volume attribuito a ciascuna coorte. La fee media price-gap scende da6.663 a4.689bps; il controllo resta5.5722bps.

### Distribuzione e normalizzazione

- Con più attivi diminuiscono le fee per agente attivo e, nel confronto degli estremi, anche quelle per agente passivo; non basta osservare che cresce la quota totale degli attivi per dire che ogni attivo guadagna di più.
- Fee per LP attivo sotto price-gap: 13.540→4.967token1 tra20/80 e80/20.
- Fee per LP passivo sotto price-gap: 0.617→0.261token1 tra20/80 e80/20.
- Quota media per seed delle fee totali al background: 14.90%→6.68%. Denominatore=fee di tutti gli LP; non rapporto delle medie.
- H/capitale iniziale ordinari: 1.945%→0.833% nella finestra, non annualizzato. Il capitale iniziale totale è costante: la variazione di H aggregato non è spiegata da un aumento del capitale.
- La composizione è esogena e cambia anche disponibilità degli agenti, range e opportunità per agente a target aggregati del scheduler mantenuti fissi. Questi confronti non identificano una scelta endogena di strategia o una quota attiva ottimale.

### Rivalutazione dell'ipotesi e del lavoro

L'aspettativa «solo redistribuzione, piccoli cambiamenti globali» non è sostenuta dal lungo: l'effetto sui livelli aggregati è materiale, pur preservando il confronto favorevole price-gap/costante. Il pilot T200 non lo mostrava e non deve essere presentato come conferma economica. Per R1.10 riportare livelli aggregati, coorti e partecipazione insieme; non servono altri sweep scelti dopo aver visto il segno. Restano i limiti N3, intervallo20–80%, capitale uguale e composizione imposta.

## 2. A09 — l'impatto non è determinante per il vantaggio sulle due policy in questo disegno

ImpattoOFF elimina il feedback su tutti i canali del mercato esterno senza eliminare la diffusione. Stesse innovazioni esogene, non prezzi/decisioni uguali.

| Policy | H ordinari ON | H ordinari OFF | OFF−ON, media ± SD | MCSE della differenza |
|---|---:|---:|---:|---:|
| Price-gap | 144.80 ± 13.09 | 143.54 ± 13.86 | -1.26 ± 4.54 | 2.62 |
| Costante | 89.68 ± 13.59 | 90.40 ± 12.25 | 0.72 ± 2.28 | 1.32 |

G_ON=55.12 ± 13.84token1; G_OFF=53.14 ± 18.47token1. Il vantaggio resta positivo nei tre seed in entrambi gli ambienti. La variazione appaiata D=G_OFF−G_ON è-1.99 ± 4.63token1, MCSE2.67. I tre D hanno segni misti: non imporre un effetto direzionale generale.

- Price-gap: delta H medio/H medio ON = -0.87%; delta fee+3.20token1; delta input lordo+0.74%; delta smart DEX share+0.203punti percentuali. Percentuali monetarie=rapporti delle medie dichiarate, non media dei rapporti seed.
- Costante: delta H medio/H medio ON = +0.81%; delta fee+0.60token1; delta input lordo+0.17%; delta smart DEX share+0.105punti percentuali. Percentuali monetarie=rapporti delle medie dichiarate, non media dei rapporti seed.

La conclusione è di sensibilità piccola nei parametri e seed studiati, non equivalenza statistica o irrilevanza per qualsiasi mercato. L'impatto non risulta necessario al segno del vantaggio price-gap contro questa costante. Lo spegnimento globale non identifica gli effetti separati di arbitraggio, conversioni LP e routing; JIT rimane spento. Per R2.7 abbiamo il confronto esplicito richiesto, non solo una difesa della componente del modello. Non rendere obbligatoria una nuova griglia di impatto per cercare effetti maggiori.

La diagnosi indipendente conferma che il guadagno price-gap rispetto alla costante è positivo per active, passive, seed, ordinary e all_lp in tutti i seed osservati: nessuna perdita del background compensa il guadagno degli ordinari. Le fee totali cambiano: non una spartizione a torta fissa, né prova di welfare trader+LP+CEX. Per all_lp in A09, D è−0.0540token1 conSD7.2210 eMCSE4.1691: la sensibilità del totale e quella degli ordinari non vanno confuse.

## 3. Risposte proposte, non modifiche al manoscritto

### R1.10 — B29 (E18)

> We varied the active/passive composition over20/80,40/60,50/50,60/40 and80/20 while retaining total initial strategic capital, initial background liquidity and frozen fee controls. The30-run, three-seed experiment shows changes in aggregate outcomes as well as fee allocation. Under price-gap fees, ordinary-LP hedged PnL falls from216.55 to92.77token1 between the endpoints; all-LP hedged PnL falls from266.00 to112.48. Fee income rises, but the accounting LVR residual rises more. Smart DEX participation increases from27.04% to31.80%. The paired advantage over the retained constant remains positive in every composition and seed. These results show sensitivity to exogenous composition rather than endogenous selection of an optimal LP mix.

### R2.7 — B30 (E19)

> We performed a twelve-run paired ablation of external price impact, retaining three independent seeds and the frozen fee comparison. Disabling impact across all external-execution channels changes ordinary-LP hedged PnL by−1.26token1 under price-gap fees and+0.72 under the constant, with paired SD4.54 and2.28. The price-gap advantage is55.12token1 with impact and53.14 without it; the paired change is−1.99, SD4.63 and MCSE2.67. Thus the retained-control advantage does not require this impact feedback in the tested specification. This is a scoped sensitivity result, not a calibrated model of all external liquidity or a statistical equivalence claim.

## 4. Figure e didascalie standalone

A08 root: `abm_results/scenarios/jedc_revision_A08_lp_composition/analysis_long_13000_3000_v1/`.

- `composition.png`, `.pdf`, `.html`: sei pannelli con livelli H e fee per ordinari e tutti gli LP, residuo LVR e quota smart DEX. AsseX=percentuale del numero degli LP attivi; pannelli con scaleY indipendenti. Linee blu=price-gap, arancione=costante5.5722bps. Punti=medie di tre seed, barre=SD fra seed; livelli monetari in token1, quota DEX come frazione0–1 dei conteggi smart DEX/(DEX+CEX). H=Pnl hedged, residuo LVR=fee−H−costi. Finestra blocchi[3000,13000); non un confronto fra policy ottime.
- `allocation.png`, `.pdf`: fee per agente attivo/passivo, H/capitale iniziale ordinari e quota delle fee totali al background. Percentuali di capitale/quote rappresentate come frazioni0–1. Le medie dei rapporti sono calcolate dopo la divisione entro seed; seed/background esclusi dai denominatori ordinary. Stessi colori, finestra e barre SD.

A09 root: `abm_results/scenarios/jedc_revision_A09_impact/analysis_long_13000_3000_v1/`.

- `impact_contrasts.png`, `.pdf`, `.html`: differenze H e fee OFF−ON per policy; G=Hprice-gap−Hcostante in ON/OFF; D=GOFF−GON. Ogni contrasto formato entro seed prima di media/SD; non somme di SD marginali. AssiY in token1, linea tratteggiata=zero. OFF/ON riguardano il feedback d'impatto esterno globale, non gli shock esogeni. Finestra[3000,13000), N3.

QA dei tre PNG: nessun clipping evidente o collisioni di testi; colori/legende coerenti. Nei residui LVR le serie vicine si sovrappongono, non implicano identità dei valori; i CSV conservano i valori esatti. Figura A09: label della costante vicino al margine ma visibile. Didascalie sopra definiscono sigle, unità e frazioni; nessuna verifica o integrazione al PDF del paper rivendicata.

## 5. Verifica e riproduzione

- Consumer indipendente osservato RED6failed, poi6passed in0.48s; test SD/MCSE, null/nonfiniti, pairing G/D e aggregazione endpoint.
- Esecuzione reale dello script: exit0,42endpoint ricostruiti e252hash raw verificati; nuove root separate. Produce quattro CSV per campagna (`seed_levels`, `levels`, `paired_contrasts`, `seed_gaps`), figure e `analysis_manifest.json` con identità dello script, campagna e input/output.
- L'audit completo del ledger è quello già concluso nei compute/verify dei producer; questo consumer aggiunge autenticazione, controllo di conservazione delle coorti e ricostruzione indipendente di endpoint/statistiche, non un altro audit integrale.
- Nessuna nuova suite del simulatore invariata o run scientifica per questa analisi; nessun refit, commit, push, invio o modifica al manoscritto.

Comando di analisi dalla root (crea directory nuove e rifiuta quelle già presenti; non rieseguirlo per sovrascrivere questi risultati):

    /home/danielemdn/miniconda3/envs/main/bin/python -E abm_results/provenance/jedc_A08_A09_long_13000_3000_10workers_v1/analyze_long_results.py

Test consumer:

    pytest -q abm_results/provenance/jedc_A08_A09_long_13000_3000_10workers_v1/test_long_analysis.py --tb=short

