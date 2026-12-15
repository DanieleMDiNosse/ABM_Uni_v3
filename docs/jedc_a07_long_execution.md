# A07 — esecuzione lunga autorizzata, T13000/start3000

## Claim e stato corrente

L'esperimento deve misurare, entro seed e con controlli A05 congelati,
come il JIT inventory-aware atomico modifica H ordinari e i differenziali
`toxicity − matched_toxicity` e `toxicity − static_100bps`.
La conclusione richiede contrasti paired tra seed; non deriva dal pilot.

L'autore ha autorizzato separatamente il lungo con «procedi», dopo la proposta
esplicita di 18 run. **Compute18/18 e verify conclusi exit0**, sessione
`proc_6bd69e3c2747`. Il parent ha autenticato manifest,10CSV,18marker e108raw
canonici,27sorgenti originali/copie e51dipendenze storiche originali/copie.
Ricostruiti endpoint contabili di tutte le216righe e statistiche summary/paired
indipendentemente, senza nuove simulazioni. Nessun discendente vivo dei due
gruppi compute/verify. Review economica indipendente `deleg_f4ce7def` PASS scoped,
report letto e autenticato contro receipt e10CSV dal parent. Chiuso il minimo
esperimento Model1/q.5; nessuna chiusura generale A07/A13 né integrazione nel manoscritto.

Gate esatto RED1→GREEN;116test mirati passati. Review indipendente
`deleg_4689b5b5` APPROVED scoped; parent ha riconciliato design e hash con il
preflight immutato. Supervisore consegnato da `deleg_013ebd84`, poi ispezionato
dal parent: corretto il default RSS inattivo con una regressione RED→GREEN.
Suite finale **774passed in182.47s**, Python3.11.14/main, evidenza passed/full;
Ruff4file e whitespace puliti. Nessuna modifica eseguibile dopo questa suite.

## Disegno congelato

- Config: `configs/experiments/jedc_A07_jit_long_v1.yml`.
- Scope: `long_13000_3000_v1`; Model1, noise_share 0.5.
- Policy: toxicity, matched_toxicity, static_100bps; ciascuna JIT off/on.
- Seed: 1010, 1011, 1012, distinti dal 1009 di smoke e pilot.
- Orizzonte: T13000, finestra primaria `[3000,13000)`, blocchi da 5 secondi.
- Due worker, un thread numerico per processo; 18 celle, N statistico = 3 seed.
- Solo `p_jit` e `N_jit` differiscono entro coppia off/on; `N_jit=3` è
  l'enable knob preesistente del singleton, non tre searcher concorrenti.
- Stessi matched/statici congelati A05, nessun refit, nessuna modifica a target,
  cap, costo flash, routing, obiettivo o atomicità del JIT.
- SD campionaria ddof=1 e MCSE tra seed. Rapporto di erosione solo se il
  differenziale medio off è strettamente positivo; altrimenti null motivato.

## Provenienza e risorse

Provenienza: `abm_results/provenance/jedc_A07_long_13000_3000_v1/`.
Root scientifica nuova: `abm_results/scenarios/jedc_revision_A07_jit/long_13000_3000_v1/`.
La baseline contiene 534 hash di codice/config/test/manoscritto e dei due bundle
smoke/pilot. Il solo nuovo gate cambia il producer hash: i vecchi manifest non
vanno aggiornati né ricertificati contro il nuovo producer.

Il supervisore conserva configurazione, identità sorgenti/helper, log e
telemetria separati dal bundle scientifico. Compute è seguito da verify
read-only: hash e mtime del bundle devono rimanere identici. Nessun retry
automatico, nessuna promozione di risultati parziali a verificati.

Limiti operativi attivi: MemAvailable almeno 2 GiB, spazio libero almeno
20 GiB, RSS aggregato campionato del gruppo al massimo 6 GiB; deadline
compute 8 ore, verify 4 ore. Sono arresti prudenziali, non risorse prenotate,
previsioni di costo o garanzie di completamento. La somma RSS può contare pagine
condivise più volte e il picco campionato non è il picco continuo esatto.
Un limite violato deve arrestare tutto il gruppo posseduto e preservare le
celle già pubblicate. Un eventuale resume è esplicito, con nuova ricevuta di
esecuzione e identici config/sorgenti; non si sovrascrivono risultati validi.

Il pilot misura fattibilità e supporto dei rami JIT, non un'ETA affidabile
su T13000. Non viene ripetuta A06a. Nessun manoscritto, commit o push.

Risorse subito prima del lancio: MemAvailable11077128192byte,
spazio libero530352140288byte; swap già usata12777889792byte, osservazione
del sistema e non memoria attribuita al job. Priorità CPU nice10; cinque
variabili thread numerici impostate a1. Campionamento ogni15secondi.

Consuntivo: compute10684.574710313s, verify30.139425055s, somma delle fasi
2.9763ore. Picco RSS aggregato campionato compute1081.38MiB,
verify1179.875MiB; output logico2158716736byte (2.01046GiB). Nessun limite
operativo violato. Il supervisore attesta343file identici in hash/mtime dopo
verify; parent ha autenticato nuovamente ricevuta, tabelle e raw senza riscriverli.
Baseline532/534file invariati, modificati solo driver/test previsti; core,
manoscritto e vecchi bundle smoke/pilot preservati. Il report Conda comparso
nella shell non era un errore del compute: parent aveva verificato processi
Python3.11/main attivi, poi entrambe le fasi sono effettivamente terminate exit0.

## Risultati primari: LP ordinari, finestra [3000,13000)

H è il PnL hedged in token1, ordinary=active+passive. Media±SD campionaria
fra tre seed, non errore standard; le differenze on−off sono paired entro seed.

| Policy | H off, media±SD | H on, media±SD | on−off, media±SD | MCSE differenza |
|---|---:|---:|---:|---:|
| toxicity |147.1823±28.9635|81.8682±14.6029|−65.3141±14.9249|8.6169|
| matched_toxicity |95.9542±19.4783|61.4097±13.1738|−34.5446±6.3500|3.6661|
| static_100bps |2875.7400±123.3942|1443.1195±81.9874|−1432.6205±58.3457|33.6859|

Controllo principale: G(j)=H_toxicity(j)−H_matched(j); E=G(off)−G(on), in token1.
Goff=51.2281 (SD12.9766,MCSE7.4920), Gon=20.4586 (SD3.4190,MCSE1.9739).
E=30.7695, SD9.7010, MCSE5.6009; rapporto delle medie E/Goff=60.0638%.
Goff,Gon ed E sono positivi in ciascuno dei tre seed:

| Seed | Goff | Gon | E |
|---|---:|---:|---:|
|1010|42.1943|17.3730|24.8213|
|1011|45.3919|19.8686|25.5233|
|1012|66.0980|24.1341|41.9639|

**Interpretazione sostenibile:** nel Model1/q.5 valutato il nuovo JIT riduce,
ma non annulla, il vantaggio price-gap sul controllo matched congelato. Il60.1%
è una frazione descrittiva su tre seed, non una soglia universale o stima precisa
per altri parametri. Il pilotN1 non mostrava Goff positivo: non sostituire quel
risultato storico con quello del lungo o trattarlo come replica omogenea.

Contro static100: Goff=−2728.5577, Gon=−1361.2513, E=−1367.3064
(SD43.7080,MCSE25.2348). Si riduce lo svantaggio di H di toxicity, non si erode
un vantaggio preesistente; frazione null, motivo `nonpositive_mean_G_off`.

Smart DEX share, media dei rapporti per seed, conteggi DEX/(DEX+CEX):
toxicity 30.3501→29.9442%, matched 14.1440→13.1054%, static100 0.9915→0.3603%.
La statica conserva H maggiore ma partecipazione smart molto bassa; non è
una raccomandazione congiunta PnL/share e non si inventa una soglia ex-post.

Identità descrittiva H=fee_flow−lvr_flow_residual−flash, non una decomposizione
causale: per gli ordinari flash=0. Fee on−off toxicity−70.6601,
matched−39.1902, static100−1445.3423; residuo on−off rispettivamente
−5.3460,−4.6457,−12.7218. La riduzione fee domina aritmeticamente il calo diH,
ma trattamento modifica anche prezzo, routing, attività e inventario. Non è
redistribuzione di un monte-fee fisso, né misura indipendente di arbitraggio.

## Supporto JIT e limiti

Nove celle on con bundle positivi; nove off con zero attività JIT. Fee nei due
token osservate in tutte le on. Bundle completati, non tentativi:

| Policy | Lifetime seed1010/1011/1012 | Finestra seed1010/1011/1012 | H JIT medio finestra |
|---|---|---|---:|
|toxicity|627/533/671|486/393/529|29.1954|
|matched_toxicity|690/648/775|541/485/619|25.7144|
|static_100bps|2784/3277/3144|2063/2633/2357|1043.4531|

H JIT finestra non è wealth finale lifetime né ricavo lordo; flash è già incluso.
Mint=burn e finanziamenti riconciliati. Witness chiusura inventario è il conteggio
abbinato più contratto atomico del runner, non traccia indipendente intrablocco.
Restano ipotesi singleton, accesso/ordinamento privilegiato, settlement CEX
esistente, assenza di nuove aste/gas/spread/concorrenza. Non prova realismo del
searcher o superiorità generale dell'adattività; price-gap resta oracle-assisted,
A11/R2.5 non risolte da questo esperimento. N=3 riguarda solo questi seed e
questo Model1/mix; Model0 o altri mix richiedono autorizzazione separata.

## Comando eseguito e monitoraggio

Eseguito una sola volta, come job persistente, non da rilanciare sulla root esistente:

    /usr/bin/nice -n 10 /home/danielemdn/miniconda3/envs/main/bin/python -E -m scripts.analysis.supervise_jit_counterfactuals --config configs/experiments/jedc_A07_jit_long_v1.yml --output abm_results/scenarios/jedc_revision_A07_jit/long_13000_3000_v1 --execution abm_results/provenance/jedc_A07_long_13000_3000_v1/execution_v1

Stato durevole `execution_v1/campaign.json`; fase compute in
`execution_v1/compute/status.json`, `child.log`, `samples.jsonl`, tutti sotto
la provenienza. Readback parent `launch_readback.json` e `checkpoint.json`.
Il supervisore è passato automaticamente a verify dopo compute riuscito.
Un'interruzione lascia le celle pubblicate: resume richiede arresto del gruppo
precedente, medesimi sorgenti/config e una NUOVA execution root con `--resume`.
Non modificare i sorgenti congelati durante il job. Nessun retry automatico.

## Readback e chiusura residua

Compute/verify, matrice18/18, audit contabile/coupling, identità e ricostruzione
statistica parent sono conclusi. Script riproducibile `completion_readback.py`
e ricevuta `completion_readback.json` sotto la provenienza. Comando eseguito:

    /home/danielemdn/miniconda3/envs/main/bin/python -E abm_results/provenance/jedc_A07_long_13000_3000_v1/completion_readback.py

Review economica indipendente PASS scoped riconciliata: `economic_review.md`,
SHA256 `6587f7d0d01d03b08366f835afb87ac1ebdd226d19a3e4ec23fb61af810f2ece`.
Tutti i10CSV e il receipt citati coincidono con il bundle parent. Il reviewer
ha ricostruito statistiche senza importare il producer e verificato share dal
funnel; nessun finding bloccante. A13 aggiornata nelle righe R1.5/R1.8/R2.3/R2.4,
con E16/B27,28ID conservati; sintesi C09 e prossime decisioni raccordate.
Ultima verifica eseguita `pytest`:774passed in183.15s/main3.11.14, nessuna modifica
al producer dopo questa suite; niente ulteriori rerun per modifiche documentali.
Prossimo gate: decisione autore su integrazione del risultato scoped e sui
claim residui, non lancio automatico di estensioni o riscrittura del manoscritto.

Raccordo documentale successivo fra A13, sintesi, piano generale e piani/rapporti
A06a/A07: `abm_results/provenance/jedc_documentation_reconciliation_A07_v1/`.
Le ricevute di esecuzione/review precedenti restano immutate: i loro hash dei
documenti certificano lo snapshot di allora, non le note aggiornate in seguito.
