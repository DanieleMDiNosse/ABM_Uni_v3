# A08/A09 — stima preventiva del lungo e nuova soglia dei pilot

## Stato operativo corrente — lungo concluso e verificato

A08 30/30 e A09 12/12 completate; compute e verify separati exit0, nessun discendente attivo. Readback finale confrontato con conteggi, hash delle tabelle e sorgenti congelati. Verify read-only:487file A08 e242 A09 invariati. I734file protetti dei pilot/analisi precedenti e i manoscritti sono preservati.

Durata osservata totale delle quattro fasi: 12.35h (A08 8.57h, A09 3.78h), superiore alla stima preventiva8–12h conservata sotto. Compute include il verificatore interno: non etichettare questo tempo come sola simulazione. Stato finale `completed_verified_not_economic_reviewed`; analisi economica lunga e diagnosi indipendente ora concluse, rapporto `docs/jedc_a08_a09_long_results.md`, E18/E19 e B29/B30. Nessuna modifica delle ricevute originali di compute/verify. Ricevute `execution_v1/campaign.json` e `completion_readback.json` nella provenienza lunga. Nessun rerun, refit o modifica al manoscritto.

## Avvio verificato (storico)

A08 avviata alle `2026-11-08T11:51:56.001649+01:00`; sessione `proc_fe46ec39ec30`, supervisore2358358. Readback reale:10worker, nice10, cinque limiti di thread numerici a1 e avanzamento CPU verificato. Matrice A08 di30job pubblicata; A09 di12job in coda automatica, senza pool concorrente. T13000/start3000, seed1501–1503 e1601–1603.

Gate finale: suite completa1007passed in294.53s, review indipendente driver/config PASS con sette hash e due mappe sorgente riconciliati; supervisore verificato anche dalla suite finale. Prima del lancio734file dei pilot/analisi e i manoscritti protetti risultano invariati. Nessuna modifica numerica al simulatore in questa estensione.

Ricevute `launch_gate.json`, `launch_readback.json` e `execution_v1/campaign.json` nella provenienza `abm_results/provenance/jedc_A08_A09_long_13000_3000_10workers_v1/`. Ogni fase conserva status, child.log e campioni risorse. Budget per fase: compute A08 12h/A09 8h; verify separati6h ciascuno; guardie RAM disponibile2GiB, disco20GiB, RSS aggregato campionato7GiB. Questi sono limiti, non ETA né durata totale promessa. Nessun resume/retry automatico; un'eventuale interruzione richiede riconciliazione dei risultati trattenuti.

Stima preventiva complessiva8–12h invariata, non aggiornata dai soli primi secondi di CPU. Avvio verificato non equivale a risultati economici o completamento; nessun manoscritto modificato.

## Preparazione precedente al lancio (storico)

Dopo aver ricevuto la stima, l'autore ha confermato «perfetto, procedi allora». Preparazione del lungo in corso; nessuna run lunga avviata finché configurazioni, verifica finale e supervisione non sono congelate.

- A08: `configs/experiments/jedc_A08_lp_composition_long_v1.yml`, seed1501–1503,30traiettorie.
- A09: `configs/experiments/jedc_A09_impact_long_v1.yml`, seed1601–1603,12traiettorie.
- Gate esatto T13000/start3000/10worker, matrici e controlli invariati; esportazioni A09 usano i seed effettivi del disegno, non quelli del pilot.
- Scansione pre-configurazione:95config/manifest per ciascun lettore, nessun overlap sui sei seed proposti. È copertura delle dichiarazioni scansionate, non prova di assenza in ogni possibile file storico.
- Test nuovi osservati RED3failed/16passed, poi gate mirato complessivo61passed in27.77s. Comprende smoke reali dei due driver, controlli del lungo e serializzazione dei seed corretti; nessuna simulazione T13000 durante i test.
-734file dei pilot e analisi già prodotti protetti per SHA-256+mtime; copie pre-edit dei driver e test nella provenienza `abm_results/provenance/jedc_A08_A09_long_13000_3000_10workers_v1/`.
- Supervisore sequenziale e test dedicati in implementazione separata; review indipendente dei driver/config in corso. Suite completa finale ancora da eseguire dopo l'ultima scrittura del supervisore/test. Nessun producer viene cambiato durante le run.
- Output previsti: `abm_results/scenarios/jedc_revision_A08_lp_composition/long_13000_3000_10workers_v1/` e `abm_results/scenarios/jedc_revision_A09_impact/long_13000_3000_10workers_v1/`. Directory nuove, nessun refit o sovrascrittura dello storico.

Le sezioni seguenti conservano la stima comunicata prima dell'autorizzazione finale; i tempi sono stime, non deadline implicite del wrapper.

## Decisione autore e stato

L'autore richiede da ora pilot almeno T1500 e autorizza di proseguire con il lungo, chiedendo prima una stima dei tempi. La stima seguente precede il lancio; nessun lungo A08/A09 è stato avviato da questa valutazione.

I vecchi T200 restano evidenza tecnica/esplorativa breve, non robustezza economica a regime. File, hash e ricevute storiche sono preservati. Gli smoke tecnici T2–8 sono distinti dai pilot scientifici. T1500 è una soglia minima per misure operative, non permette di scartare3000blocchi: per i risultati a burn-in3000 si mantiene il protocollo lungo.

## Perimetro assunto per la stima

- A08: composizioni attivi/passivi20/80,40/60,50/50,60/40,80/20, due policy e tre seed:30traiettorie.
- A09: impatto1/0, due policy e tre seed:12traiettorie.
- Totale42traiettorie a T13000/start3000, Model1/JIT off, controlli A05 congelati, nessun100bps/refit.
- Ipotesi operativa10worker, thread numerici1. Sistema verificato:8core fisici/16logici, circa9.36GiB disponibili e484.88GiB disco libero al controllo. Memoria e disponibilità CPU vanno ricontrollate al lancio.
- La stima riguarda l'esecuzione scientifica e le verifiche a codice pronto; l'estensione degli attuali driver, che rifiutano il lungo, e i relativi test sono preparazione separata. Seed lunghi, nomi/root, budget e freeze devono essere espliciti; nessun riuso dei risultati T200 come repliche lunghe.

## Misure usate

Ricevute e log `abm_results/provenance/jedc_A08_A09_pilots_200_40_v1/`:

| Campagna T200 | Run / worker | CPU compute user+system | CPU verifica separata user+system | Wall compute / verify (time -v) |
|---|---|---:|---:|---|
| A08 |30/2|558.82s|8.08s|4m42.03s /4.49s|
| A09 |12/2|226.55s|4.75s|1m55.07s /2.83s|

Il supervisore include anche il proprio intervallo di campionamento: i suoi285.91/115.43s non sono gli stessi tempi di time-v. Le misure CPU includono i figli.

Riferimento lungo reale A06b:21run T13000/10worker, pubblicazione scientifica dopo3.7733h; verifica read-only seriale recuperata in4.5043h. Questo dimostra che non è corretto stimare l'intero processo moltiplicando linearmente il wall dei T200.

## Modello di pianificazione, non benchmark del lungo nuovo

Il grafo A08/A09 richiama `_read` durante compute, nel verify interno e nella verifica separata. `_native_check` passa per `replica_rows -> summarize_window -> core.accounting.verify_accounting`, con controlli legacy quadratici nei blocchi/eventi. Le nuove campagne possono parallelizzare le letture per cella, diversamente dal verificatore A06b seriale, ma il costo resta.

Modello indicativo: sottrarre due passaggi di verifica dal CPU compute breve, scalare la parte residua linearmente per13000/200, scalare tre verifiche per il quadrato del rapporto e dividere per6–8core effettivi. È un'approssimazione: setup/I/O presenti nei tempi brevi, liquidità/attività transitorie, saturazione e carico concorrente limitano l'estrapolazione.

Risultati calcolati del modello:
- A08:4.78h con8core effettivi,6.37h con6.
- A09:2.58h con8core effettivi,3.44h con6.
- Totale7.36–9.81h prima di un margine operativo.

**Stima prudenziale da comunicare prima del lancio: A08 circa5–8h; A09 circa3–4h; entrambe circa8–12h, verifiche incluse.** Non è un orario di consegna garantito. Nessuna accelerazione non implementata del verificatore è contabilizzata. Un eventuale miglioramento deve mantenere tutte le guardie scientifiche e avere equivalenza/regressioni prima del freeze.

## Passi ancora da completare prima del lancio

Estendere e testare il gate lungo e le identità dei nuovi driver; congelare matrice/config/seeds e codice; configurare supervisione coerente con questa durata e le risorse reali; conservare la distinzione tra risultati pubblicati, verifica conclusa e analisi economica. La stima non è un nuovo esperimento, non modifica i risultati storici e non avvia un altro sweep block-time/JIT.
