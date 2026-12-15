# Nuovi driver della campagna Feller: 2 seed di calibrazione, 10 di valutazione

## Perimetro e compatibilita

Il nuovo ingresso e `python -m scripts.analysis.revision_campaign`. I driver e i disegni storici A05–A12 conservano i propri vincoli originali: non sono stati resi permissivi per accettare silenziosamente nuovi seed o nuove costanti matched.

File di produzione:

- `configs/experiments/jedc_revision_feller_v1.yml`: 2 seed di calibrazione (21001,21002), 10 di valutazione (22001–22010), 12 worker.
- `configs/scenarios/jedc_revision_feller_v1.yml`: stessa specifica economica dello scenario A05 lungo, con i coefficienti Heston candidati a precisione completa, nuovo nome e seed iniziale.
- `scripts/analysis/revision_design.py`: contratto e appartenenza delle celle alle famiglie.
- `scripts/analysis/revision_evidence.py`: registrazione passiva e verifica scientifica comune.
- `scripts/analysis/revision_campaign.py`: orchestrazione, calibrazione, checkpoint e ripresa.
- `scripts/analysis/revision_reports.py`: tabelle riproducibili per famiglia.

Il rapporto di Feller e circa1.10. Rho=0 e mu=0 sono assunzioni, non stime. Il rispetto di Feller non certifica il fit empirico dei momenti della varianza. Vedere `docs/heston_data_informed_feller.md`.

## Matrice

36 traiettorie di calibrazione e 690 di valutazione uniche, totale726. Appartenenze alle analisi: A05-C36, A05-E240, A06a420, A06b70, A0760, A08100, A0940, A1240; totale1006. A12 e i controlli comuni riusano le traiettorie del catalogo canonico; non sono repliche indipendenti aggiuntive.

Le matched e la statica selezionata sono calcolate soltanto dopo tutte le36calibrazioni verificate. Nessun valore storico e hard-coded nel nuovo protocollo. Le costanti vengono congelate prima della valutazione. La statica100bp resta in A07 e non entra in A06b.

## Comandi

Dalla radice del repository, nell'ambiente del progetto:

    python -m scripts.analysis.revision_campaign --config configs/experiments/jedc_revision_feller_v1.yml --output /NUOVA/RADICE --validate-only

Il controllo e read-only: valida schema, parametri effettivi, sorgenti e seed prima di creare output. La selezione delle fee rimane irrisolta fino alla calibrazione reale; non si inventano valori di freeze per produrre una lista apparentemente completa.

L'esecuzione lunga richiede esplicitamente `--allow-long`. I comandi seguenti documentano il funzionamento, non indicano che le campagne siano gia state avviate o autorizzate:

    python -m scripts.analysis.revision_campaign --config configs/experiments/jedc_revision_feller_v1.yml --output /NUOVA/RADICE --stage calibration --max-new-runs 12 --allow-long
    python -m scripts.analysis.revision_campaign --config configs/experiments/jedc_revision_feller_v1.yml --output /STESSA/RADICE --stage calibration --resume --allow-long
    python -m scripts.analysis.revision_campaign --config configs/experiments/jedc_revision_feller_v1.yml --output /STESSA/RADICE --stage all --resume --allow-long
    python -m scripts.analysis.revision_campaign --config configs/experiments/jedc_revision_feller_v1.yml --output /STESSA/RADICE --verify

`--max-new-runs` limita le nuove simulazioni, non evita la verifica dei checkpoint esistenti. Le fasi accettate sono calibration,A05-E,A06a,A06b,A07,A08,A09,A12,all. Un riavvio richiede `--resume`: non sovrascrive automaticamente una directory preesistente.

Per prove tecniche usare `scope: technical_smoke`, 2–40blocchi, burn-in positivo, seed separati da quelli di produzione e 1–12worker. Anche nel collaudo restano2seedcalibrazione e10valutazione. Non modificare il disegno di una campagna gia inizializzata: usare una nuova radice.

## Provenienza, checkpoint e verifiche

- Manifest, scenario effettivo completo, versione Python/pacchetti, Git HEAD e hash dei byte correnti. HEAD da solo non descrive il repository dirty.
- Un unico pool spawn fino a12processi; le librerie numeriche dei worker ricevono un thread prima dell'import. Nessun pool per famiglia lanciato contemporaneamente.
- Ogni cella ha un identificatore canonico, senza etichetta della famiglia. L'identita include split,seed,modello,policy,mix,elasticita,JIT,quota passiva e impatto; configurazione completa e sorgenti sono legati al checkpoint.
- Ogni tentativo ha un percorso stabile. Il marker atomico appare soltanto dopo validazione semantica e controllo degli hash. Un tentativo fallito resta conservato; un checkpoint marcato ma corrotto viene rifiutato, non ricalcolato silenziosamente.
- Il recorder conserva tutti i prezzi di blocco, fee, conteggi, conti per coorte, flussi per pagatore e funnel. I test ne confrontano esiti economici e domini casuali con simulate senza observer.
- La copia archiviata della ricevuta casuale aggiorna soltanto il proprio percorso metadata alla copia in `rng_receipt.json`; l'originale resta in `simulation/`. Domini, hash, conteggi e specifica casuale non cambiano.
- `--verify` rilegge e ricostruisce le tabelle, senza modificare bytes o mtime dei risultati. `--resume` riusa soltanto checkpoint compatibili e semanticamente validi. Le tabelle per famiglia vengono pubblicate atomicamente dopo la popolazione completa.
- Confronti casuali limitati ai domini garantiti comuni: non si impone identita dei prezzi endogeni fra trattamenti.

Tabelle sotto `reports/<famiglia>/`: membership,replicas,summary,paired,interactions,payers,makers,diagnostics,initial,signal_correlations,signal_bins. Le medie/SD sono tra seed; ddof=1, errore Monte Carlo distinto dalla SD. Le quattro bande temporali non aumentano la numerosita. Rapporti o correlazioni indefiniti rimangono null; non si selezionano soltanto i casi completi.

Le prove T2–8 verificano contratti e integrazione, non economia di lungo periodo, tempo totale, spazio o memoria T13000. I collaudi di risorse T40/T1500 e la misura iniziale lunga del piano restano passaggi distinti, da eseguire solo nel perimetro autorizzato.

## Riprodurre i test

    pytest -q tests/test_revision_design.py tests/test_revision_evidence.py tests/test_revision_campaign.py tests/test_revision_reports.py tests/test_revision_integration.py
    pytest -q

La suite di integrazione esercita davvero la matrice completa726 su due blocchi, la ripresa di calibrazione parziale, il blocco della valutazione prima del freeze, la verifica read-only e l'equivalenza delle tabelle di calibrazione a1/12worker. Queste sono simulazioni tecniche, non risultati per il manoscritto. Stato corrente delle esecuzioni e ricevute nel progress `.hermes/plans/2026-11-18-revision-drivers-progress.md`.
