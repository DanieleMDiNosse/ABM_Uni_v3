# A06b — Campagna lunga T13000/start3000, 10 worker

## Stato corrente

Campagna conclusa e verificata read-only il7novembre2026 alle10:04:56 CET:21/21simulazioni,3seed indipendenti,252righe replica e9tabelle. Verificatore congelato exit0; risultato restituito uguale al record pubblicato; tutti i614file scientifici invariati in SHA-256 e mtime. Contesto, matrice e identità di producer/helper riconciliati dal controller, nessun processo verifier residuo. Receipt finale: `completion_readback.json` nella root di provenienza. Analisi economica e diagnosi indipendente completate nel perimetro: rapporto `docs/jedc_a06b_long_results.md`, consumer e figure nella root sorella `analysis_long_13000_3000_v1`. R2.2 ha ora evidenza quantitativa e bozza E17/B28; integrazione al manoscritto e invio non effettuati.

Recupero concluso: una sola fase separata con il medesimo CLI congelato `--verify`, senza nuove simulazioni o cambi al producer. Durata16215.34s (circa4.50h), RSS massimo campionato613.64MiB, entro budget6h e guardie memoria/disco. Utility nella provenienza, quattro test reali T2 PASS in25.95s e review indipendente PASS, hash autenticati. Processo terminato `proc_f5a112d067e4`, supervisor1040567 e verifier1040872. Fonte finale `readonly_verification_v2/recovery.json`, status `completed_readonly_verified_not_economic_reviewed`; receipt lancio `readonly_recovery_launch.json`, log JSON `readonly_recovery_v2.log` autenticato. La prima esecuzione aveva pubblicato i risultati alle01:12:16 ed era stata fermata dal limite8h durante la verifica seriale interna; fallimento originale conservato in `execution_v1`, mai riscritto. Il pilot e il manoscritto restano intatti.

Lancio storico:6novembre2026 alle21:25:53 CET,21job con10worker reali verificati, nice10 e thread numerici1. Driver/supervisore929test completi e Ruff PASS, SPEC PASS e qualità APPROVED.0/21 al primo readback descrive soltanto l'avvio, non lo stato corrente.

Claim da rendere falsificabile: quantificare come cambiano H degli LP ordinari e partecipazione al DEX quando l'intensità noise risponde alle fee, mantenendo fissa l'architettura, il matched congelato e il comportamento DEX-only. Nessuna presunzione che price-gap vinca o perda.

## Disegno autorizzato

- Model1; JIT off; smart0.16/s, noise_ref0.16/s a1bps.
- T13000, blocchi5s; finestra primaria [3000,13000), senza cancellare stato/fee pregresse al burn-in.
- Tre seed economici congelati1201/1202/1203, disgiunti dal pilot1109 e dai seed A05/A06/A07 controllati. La scansione preliminare di54config/manifest non ha trovato sovrapposizioni; preflight e contesto lungo hanno riconfermato il controllo sugli input storici congelati.
- Price-gap e matched: tre sensibilità ciascuna, per tre seed,18traiettorie.
- Statica1bps: una traiettoria a kappa0 per ciascun seed,3traiettorie. L'invarianza al riferimento è già verificata nel pilot; il riferimento viene riusato nei contrasti entro seed senza fingere altri run o altre repliche indipendenti.
- Totale21traiettorie uniche. Nessuna statica100bps.
- Kappa0, ln(2)/9, ln(10)/9 bps^-1. Stessa formula, seed e distribuzioni dei mark; nessuna normalizzazione del flusso o refit.
- Matched: fee frazionaria0.0005572202735677404, provenienza A05. Il confronto non garantisce uguale fee media realizzata nel nuovo ambiente e non identifica la migliore costante.

## Statistica e riferimento condiviso

Raw `replicas.csv`: soltanto21×12righe effettive (due stimatori e sei coorti), nessuna cella statica fittizia. Summary e contrasti possono riutilizzare il riferimento1bps a kappa0 per le altre sensibilità, ma devono dichiarare il riuso e il valore sorgente di kappa. N=3seed, non9riferimenti né numero di blocchi.

G_c(kappa)=H_price-gap(kappa)−H_c(kappa); D_c(kappa)=G_c(kappa)−G_c(0), sempre entro seed. Riportare livelli, contrasti per seed, media, SD campionaria ddof1 e MCSE separati. H va letto insieme a smart DEX share, attività noise e fee-flow per pagatore/coorte. Null sui denominatori assenti, nessun epsilon. Nessuna percentuale di erosione se il gap di riferimento non è positivo. Le receipt dei domini realmente invariati si confrontano entro seed, mai tra seed diversi.

## Risorse e supervisione dell'esecuzione

Pool di10worker come richiesto, un thread numerico per worker e nice10. La macchina rilevata ha16CPU disponibili nell'affinità, MemAvailable circa14GB al controllo iniziale e circa488GiB liberi su disco; non sono un'ETA o una garanzia di disponibilità futura.

Envelope originale, ora concluso: campionamento15s, cap RSS aggregato del gruppo8GiB, floor MemAvailable2GiB e disco20GiB, deadline compute8h/verify4h. Il recupero separato e concluso ha usato6h per il solo verify. RSS campionato non è PSS né limite kernel: i picchi tra campioni possono sfuggire e pagine condivise possono essere contate più volte. Se una guardia fallisce, arrestare il gruppo posseduto, preservare gli output e registrare l'errore; nessuna riduzione silenziosa dei10worker e nessun retry automatico. Al primo readback: RSS gruppo1.684GiB, MemAvailable10.226GiB; non sono stime del picco finale.

Compute e verify sono fasi distinte. Freeze di config, sorgenti del producer, supervisore/helper e input storici prima del lancio; controlli di identità prima/dopo le fasi. Telemetria fuori dal bundle scientifico; verify deve lasciare invariati hash e mtime di tutti i file scientifici.

## Gate prima del lancio

1. Gate del driver esatto e TDD su21job,10worker, seed nuovi, confronto pairedN3 e riferimento1bps condiviso; scope pilot/technical preesistenti conservati.
2. Supervisore testato su processi veri brevi e smoke tecnico, con teardown gruppo, failure/no-retry e verifica read-only; nessun pilot T200 rifatto.
3. Review indipendente e suite finale nell'ambiente main dopo gli ultimi edit.
4. Freeze/preflight, autenticazione di tutti i222file del pilot e degli input storici, controllo risorse correnti.
5. Lancio; readback di manifest21job e processi effettivi del pool10, poi stato di esecuzione distinto da risultati completati/review economica.

## Provenienza e confini

Verifica alla ripresa: `pytest_full_resumed.log`, `verification_gate.json` e `preflight.json` nella root di provenienza. Preflight reale senza simulazione:21job unici,3riferimenti statici,31sorgenti producer,277artefatti storici. Conservati hash e mtime di468/471file originali; i soli tre cambiamenti sono driver, scheda A06b e piano A06b. Tutti i222file del pilot e i file manoscritto inventariati invariati. La piccola annotazione di tipo nel solo helper `preflight_long.py` non modifica i producer verificati dalla suite.

Baseline della preparazione: `abm_results/provenance/jedc_A06b_long_13000_3000_10workers_v1/before_hashes.json`,471file inventariati, inclusi222file del pilot. Il bridge al pilot deve leggere la sua identità storica, non pretendere uguaglianza dei suoi producer hash con il driver lungo esteso. Nessun hash o ricevuta storica riscritto.

Root scientifica: `abm_results/scenarios/jedc_revision_A06b_elastic/long_13000_3000_10workers_v1/`. Root esecuzione: `abm_results/provenance/jedc_A06b_long_13000_3000_10workers_v1/execution_v1/`.

Nessuna modifica al manoscritto, calibrazione nuova, campagna JIT/mix aggiuntiva o cambio delle fee ammessi da questo lancio. Le conclusioni del pilot non sono promosse a risultati lunghi.

## Lancio e ripresa operativa

Comando eseguito: `bash abm_results/provenance/jedc_A06b_long_13000_3000_10workers_v1/launch_long.sh`. Il wrapper usa Python main3.11 con `-E`, nice10 e thread1, poi invoca `scripts.analysis.supervise_elastic_demand` con config `configs/experiments/jedc_A06b_elastic_long_v1.yml`, root scientifica ed esecuzione sopra indicate. Gate completo eseguito e letto prima del dispatch (`launch_gate.json`).

Processo originale terminato: `proc_b1997f72c71f`; supervisor PID667180, compute PID667474. Receipt del pool reale: `launch_readback.json`; handoff processo/comando: `process_handoff.json`. Tutti sotto la root di provenienza. Log esterno `launcher.log`; stato originale fallito `execution_v1/campaign.json`, `execution_v1/compute/status.json`; campioni `execution_v1/compute/samples.jsonl`. La fase compute conteneva anche la verifica interna a `e.run`: questo ha impedito al supervisore originale di raggiungere la sua fase separata verify. Verificare identità e stato prima di qualunque ripresa; non duplicare il lancio. I PID e0/21 sono un'osservazione iniziale, non uno stato permanente. Non è stato installato un servizio o un riavvio automatico dopo chiusura della sessione/host.

Prossimo lavoro: integrare, se autorizzato, il risultato condizionato e i limiti nella risposta/manoscritto. H price-gap scende142.37→80.38→26.86token1; il gap sul matched congelato resta77.19→65.40→73.93, positivo in ciascun seed. Le nuove evidenze non richiedono refit o altre simulazioni per questo confronto; N3, domanda ipotetica, frontiera statica e interazione JIT restano limiti distinti. Analisi e review non equivalgono a risposta inviata o accettata.
