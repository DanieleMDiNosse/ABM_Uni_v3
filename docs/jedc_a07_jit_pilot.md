# A07 — Pilot T200/start40, seed1009

## Stato e perimetro

**Pilot autorizzato, eseguito e verificato. Non è la campagna lunga né chiusura economica di A07.** Sei traiettorie Model1/qnoise=.5: toxicity, matched_toxicity e static_100bps, ciascuna JIT off/on. T200 blocchi da5s, finestra primaria [40,200), seed1009 e2worker. N=1 percorso per cella: SD e MCSE restano null; sei celle non sono sei repliche indipendenti. Il seed era già usato dallo smoke tecnico previsto, quindi questo è un pilot operativo/esplorativo, non un holdout economico.

Configurazione: `configs/experiments/jedc_A07_jit_pilot_v1.yml`. Output: `abm_results/scenarios/jedc_revision_A07_jit/pilot_200_40_v1/`. Provenienza, review, checkpoint e readback: `abm_results/provenance/jedc_A07_pilot_200_40_v1/`.

I controlli A05 rimangono congelati: matched_toxicity fee0.0005572202735677404 e static100bps. Nessun refit o cambiamento a motore, routing, JIT inventory-aware/atomico, costo flash0.0001 o cap locale0.9. N_jit=3 rimane enable knob del singleton, non tre searcher. Sono cambiati soltanto il gate di scope esatto e i metadata del driver: technical_smoke resta valido, pilot richiede esattamente200/40/1009/2worker e il lungo resta rifiutato. I record dello smoke precedente non vengono rehashed; il diverso producer corrente è dichiarato.

## Risultati descrittivi nella finestra [40,200)

H è PnL hedged degli LP ordinary=active+passive, numéraire token1, esclusi seed LP e JIT. Le variazioni sono entro seed; i costi flash del jiter sono già inclusi nella sua wealth/H, non vengono sottratti agli ordinary una seconda volta.

| Policy | H ordinary off | H ordinary on | on−off | Bundle JIT nella finestra |
|---|---:|---:|---:|---:|
| toxicity |2.233147|1.802993|−0.430153|8|
| matched_toxicity |2.360568|1.918602|−0.441966|8|
| static_100bps |35.417834|14.594099|−20.823735|60|

Smart DEX share, conteggi DEX/(DEX+CEX), non volume o quota dell'intero mercato:

| Policy | off | on |
|---|---:|---:|
| toxicity |26.80%|27.45%|
| matched_toxicity |13.73%|12.42%|
| static_100bps |0.00%|0.00%|

Non chiamare static100bps una raccomandazione economica dalla sola H: in questo pilot la domanda smart non esegue sul DEX sotto quel controllo. I volumi e le fee possono comunque provenire da noise/arbitraggio. Gli effetti on/off includono interazioni endogene, non soltanto redistribuzione di un monte-fee fisso.

Il JIT esegue10/12/80bundle lifetime (toxicity/matched/static), di cui8/8/60 nella finestra:102lifetime e76post-burn-in complessivi, non tentativi. Finanziamento e fee in entrambi i token osservati in tutte e tre le celle on; zero attività/costi JIT nei bracci off. Questo risolve il supporto insufficiente dello smoke16 per le due policy a fee basse, senza ritoccare i parametri.

Quota fee event-valued catturata dalla coorte JIT nella finestra, sul totale di tutti i maker active+passive+seed+jit:6.44% toxicity,6.74% matched,52.92% static100bps. Non sono quote di liquidità post-mint o stime dei tentativi. Wealth finale lifetime del JIT:0.33491656594213737,0.3851504114290272,26.733898811436834 token1 rispettivamente; non confondere queste quantità lifetime con H/window e non dividere per capitale netto iniziale nullo.

## Contrasto price-gap–statica ed erosione

Per riferimento c, G_c(j)=H_toxicity(j)−H_c(j); E_c=G_c(off)−G_c(on), tutti in token1.

| Riferimento | G_off | G_on | E |
|---|---:|---:|---:|
| matched_toxicity |−0.12742114120101178|−0.11560855024436023|−0.011812590956651547|
| static_100bps |−33.18468738399406|−12.791106028311333|−20.393581355682727|

In questa breve realizzazione toxicity parte già sotto entrambi i riferimenti in H. Il JIT riduce H ordinary in tutte e tre le policy; il differenziale toxicity−matched cambia poco e il divario da100bps si restringe perché quel controllo perde molto di più. Non è erosione di un vantaggio inizialmente positivo: E negativo si conserva e le percentuali restano **non definite**, motivo `nonpositive_mean_G_off`, senza epsilon. Nessuna inferenza di superiorità o significatività da N1; non sostituisce le evidenze lunghe A05/A06a né conclude che il segno persista a T13000.

## Verifica e identità

- TDD gatepilot: RED per scope non abilitato, poi14test di accettazione/rifiuto passati;92regressioni A07 passate, Ruff e whitespace puliti.
- Ultima suite canonica `pytest` nell'ambiente main: **747passed in165.88s**, exit0, evidenza passed/full. Prima invocazione con Pythonbase3.13:6fallimenti versionali/renderer; main3.11 ripristinato esplicitamente,34regressioni pertinenti e suite completa tutte verdi senza patch al modello.
- Review indipendente `enablement_review.md`: scopedAPPROVED per il delta di abilitazione,14test e35probe invalidi; hash di driver/test/config riletti e verificati dal parent prima del lancio.
- Compute→verify→resume tutti exit0;175file del bundle identici in hash/mtime dopo verify/resume. Celle complete e marker prima della pubblicazione, riuso senza nuova simulazione.
- Readback parent di72righe replica: H da Δwealth−Δbenchmark e fee−residuo−flash, costi da financing, quote fee dei maker disgiunti con somma1 dove definite, mint=burn=totale nativo, wealth JIT non decrescente, fee JIT nei due token, coupling esogeno esatto, contrasti ordinary e N1null ricostruiti.
-27sorgenti correnti/snapshot e51dipendenze storiche originali/copiate validati. Baseline358file:356invariati, cambiati soltanto driver e relativo test;175file dello smoke precedente preservati. Nessun commit o modifica al manoscritto.

Ricevuta: `abm_results/provenance/jedc_A07_pilot_200_40_v1/completion_readback.json`. I controlli certificano questo pilot e la contabilità implementata, non un protocollo blockchain realistico o un risultato lungo.

## Costo misurato, non ETA della campagna lunga

- Compute:55.834732505027205s wall.
- Verify:2.0513026310363784s wall.
- Resume:2.581270601018332s wall; controller totale60.586064762901515s.
- Picco RSS aggregato campionato nel gruppo di processi:497.66MiB; sommaRSS può contare pagine condivise più volte, non è PSS né un massimo continuo garantito. Campionamento ogni0.5s; GNUtime grezzo anche conservato per fase.
- Bundle logico13.60MiB (14260047byte),175file.

Worker2, thread numerici1, limiti operativi espliciti4GiB RSS campionata/2GiB disco libero/540s wall controller; nessuna soglia raggiunta. Log e campioni: `execution_v1/`. Per cella simulation/observer/write circa17s e audit/aggregation circa0.02s, misure concorrenti non tempi seriali da sommare per ottenere wall. Il pilot200 non certifica crescita di memoria, storia, costo del receipt o saturazione a8worker su13000blocchi; non moltiplicare ingenuamente questi numeri per promettere una durata lunga.

## Riproduzione e prossimo gate

Ambiente: `/home/danielemdn/miniconda3/envs/main/bin/python`, Python3.11, variabili PYTHONPATH/PYTHONHOME rimosse e thread numerici1. Comando compute eseguito (root ora esistente, non sovrascrivere):

    python -m scripts.analysis.jit_counterfactuals --config configs/experiments/jedc_A07_jit_pilot_v1.yml --output abm_results/scenarios/jedc_revision_A07_jit/pilot_200_40_v1

Per sola verifica o ripresa compatibile aggiungere --verify oppure --resume. Comandi esatti/interprete/env/risorse registrati in `execution_v1/execution.json` e log di fase. Nessun codice o risultato viene modificato per far passare verify.

**T5 completato nel perimetro autorizzato.** Il pilot dimostra eseguibilità, attività JIT in tutte le policy e contabilità verificabile. Il prossimo gate è l'approvazione separata della campagna lunga proposta18run, T13000/start3000, seed1010/1011/1012 e budget/risorse prudente; occorrerà abilitare il suo scope e testarlo senza allentare i gate. Nessuna campagna lunga avviata, nessun refit/estensione Model0 o modifica al paper implicita.
