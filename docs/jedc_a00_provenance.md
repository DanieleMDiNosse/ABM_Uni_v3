# A00 — Audit della provenienza JEDC

## Esito e confini

A00 riguarda `paper/ABM_JEDC.tex`, non il manoscritto di lavoro. L'audit distingue l'identità dei file osservati dalla prova di come siano stati prodotti. Non sono state eseguite nuove simulazioni, modificate metriche, sostituite figure o corrette le tabelle del paper. L'eventuale riesecuzione integrale resta una decisione separata.

Inventario verificato: **5 figure, 6 inclusioni grafiche, 3 tabelle**, inclusa una longtable. Commenti e blocco `\iffalse` sono esclusi. Sei immagini non significano sei figure: `fig:microstructure_prices` contiene due asset.

Classificazione: **0 riproducibilità completa certificata, 5 sola rigenerabilità grafica, 2 ricostruzione parziale, 1 origine non risolta**. “Sola rigenerabilità grafica” indica la conservazione di coordinate/statistiche sufficienti a ricostruire i dati grafici; non certifica un rendering eseguito in A00, identità pixel-per-pixel, né riproduzione delle simulazioni.

## Baseline e artefatti

Radice finale riservata all'audit:

`abm_results/provenance/jedc_a00_baseline_20261027/`

Contenuti del bundle:

- `manifest.json`: oggetti attivi, sorgente TeX pertinente e riga, catene dichiarate, percorsi risolti, disponibilità, dimensioni e SHA-256; Git/ambiente **osservati oggi**, non retroattribuiti al run storico.
- `gaps.csv`: una riga per oggetto con stato, artefatti numerici, generatori/configurazioni candidate e lacune.
- `files/`: copie esatte del manoscritto sottomesso, sei asset, dati/manifest/configurazioni pertinenti e codice corrente; include i sorgenti storici recuperati descritti sotto.
- `receipt.json`: hash di manifest e tabella delle lacune; è un controllo d'integrità locale, non una firma autenticata.

La baseline finale è stata effettivamente creata e verificata: **75 file, 8 oggetti**. Non è il prototipo di prova nella scratch directory. I tre sorgenti storici nella baseline finale sono stati acquisiti dopo la correzione di una newline finale rimossa dal wrapper del terminale e verificati byte-per-byte contro Git.

Mappa dichiarativa: `docs/jedc_a00_sources.json`. Audit eseguibile: `scripts/analysis/audit_jedc_provenance.py`. Test: `tests/test_jedc_provenance.py`. Piano esecutivo: `.hermes/plans/2026-10-27-A00-provenienza-esecuzione.md`.

Il bundle deve rimanere immutato: l'audit rifiuta radici già esistenti. Aggiornamenti della mappa o recuperi di nuovi originali richiedono una nuova radice, non una sostituzione silenziosa. Gli esperimenti successivi useranno `config_name` e output nuovi, ad esempio la famiglia `jedc_revision_Axx_*`; i nuovi risultati non saranno chiamati repliche storiche senza verificarne il contratto.

## Inventario e lacune per oggetto

| Oggetto attivo | Evidenza numerica e generatore individuato | Classificazione e limite |
|---|---|---|
| `tab:common_params`, longtable, riga 1410 | Parametri nel TeX; scenario microstructure e quattro config Model2 block-size; implementazione in `scripts/run.py` | Ricostruzione parziale. Lo scenario microstructure dichiara esplicitamente di essere ricostruito; concordanza con il testo non equivale al config letto dal run storico. |
| `fig:microstructure_prices`, riga 1553, due asset | `representative_static_price_values.csv` e `microstructure_price_zoom_values.csv`; `microstructure_fee_diagnostics.py`, `regenerate_paper_figures.py` | Sola rigenerabilità grafica. Conservati 10.000 punti per il pannello statico e 122 righe nello zoom. Mancano gli array dei run originali. Il renderer corrente del pannello lungo richiede gli array o una copia dell'immagine: non legge automaticamente questo CSV. |
| `fig:microstructure_acf`, riga 1582 | `microstructure_acf_values.csv`, `microstructure_fee_diagnostics_values.csv`; stessi generatori microstructure | Sola rigenerabilità grafica. Conservate 30 autocorrelazioni (15 lag per due policy), non le serie complete per ricalcolarle. |
| `fig:pnl_heatmap`, riga 1627 | `pnl_heatmap_values.csv`, 36 celle incluse coorti inattive; `pnl_heatmap.py`, runner e fallback CSV del rigeneratore | Sola rigenerabilità grafica. Il CSV deriva da HTML; l'HTML ora non è disponibile. Nessuna tabella per replica. Esiste inoltre la discrepanza SD/SE documentata sotto. |
| `tab:routing_fee_summary`, riga 1673 | `routing_fee_summary_values.csv`, 12 righe; confronto con `fee_summary_values.csv`. Runner/common/scalar_heatmaps generano quantità a monte | Ricostruzione parziale. Disponibili gli aggregati, non le repliche né il generatore preciso del CSV/table LaTeX. Il collegamento al commit della nota generale non è una ricevuta di esecuzione della tabella. |
| `tab:arb_detailed`, riga 1945 | Numeri conservati nel TeX; contatori omonimi nel simulatore non costituiscono la sorgente della tabella | Origine non risolta. Non individuati un artefatto numerico indipendente, un generatore preciso, il campione effettivo o una versione produttrice verificata. Non estrarre i numeri del TeX e presentarli come dati originari. |
| `fig:model2_blocksize_ratio`, riga 2020 | `model2_blocksize_ratio_values.csv` e quattro `dLVR_over_dFees_summary.csv`; renderer `plot_model2_lvr_ratio_combined.py`, simulazioni via `LVR_vs_blocksize.py` | Sola rigenerabilità grafica. Tutte le 180 righe concordano numericamente con i summary locali conservati. Mancano gli input/risultati per singola replica. |
| `fig:delta_lvr_vsd_blocksize`, riga 2031 | `model2_delta_lvr_blocksize_values.csv` e quattro `dLVR_summary.csv`; renderer `plot_model2_delta_lvr_combined.py` | Sola rigenerabilità grafica. Verificate 180 righe e la scala `1000 × median`; non certificata la produzione delle singole simulazioni. |

Per tutte le figure: l'identità dell'immagine è congelata tramite hash, ma non è stata dimostrata in A00 l'uguaglianza fra asset e un nuovo rendering. Per tutte le simulazioni: seed/finestre/numerosità descritti nelle fonti sono dichiarazioni storiche, non verifiche di input esogeni identici.

## Evidenze che precisano il piano di revisione

### 1. SD e SE non sono intercambiabili

`paper/results_provenance.md` associa gli aggregati al commit `95b88ea3e838de999d0813b736b3d636b6fceb36`, a 100 seed per punto e al comando:

`python -m scripts.analysis.run_paper_figures --config configs/scenarios/section4_microstructure_model0_static.yml --runs 100 --output-dir paper/images/analysis`

Questa è la **comunicazione storica conservata**, non un comando eseguito in A00. Il seed-base non è esplicito nel comando; il parser di quel commit ha default 1. Ciò non prova da solo quali seed siano stati eseguiti.

Il commit è presente nel database Git. Sono stati recuperati, e confrontati byte-per-byte con `git show`, tre sorgenti in `docs/provenance/jedc_a00_historical_code/scripts/analysis/`: `pnl_heatmap.py`, `run_paper_figures.py`, `common.py`. Sono copie documentali, non entrypoint da eseguire nel checkout corrente.

Nel generatore storico `pnl_heatmap.py:82–83`, l'annotazione usa media e `np.std(vals)`, senza divisione per la radice della numerosità; anche la nota di provenienza dice mean ± sd. Il JEDC dice mean ± standard error. Il codice corrente è stato modificato verso SEM, ma questo non risolve retroattivamente la semantica degli asset.

Conclusione consentita: esiste una discrepanza sostanziale di documentazione/implementazione storica. Non è consentito certificare le annotazioni come SE né correggere numericamente tutte le incertezze senza le repliche e il legame esatto output/versione. A04/A05 dovranno produrre statistiche per replica e specificare la convenzione d'incertezza. Non trasferire automaticamente la discrepanza alla tabella routing: la sua versione produttrice non è certificata.

### 2. Il codice corrente non coincide con il disegno sottomesso

Il commit storico considera quattro fee. I generatori correnti includono `linear_asymmetric`, assente dai dati/manifest dei quattro regimi sottomessi. I renderer block-size possono leggere il CSV aggregato conservato a quattro regimi; invece il rebuild automatico dai summary prova a cercare anche il quinto. Il runner di nuove simulazioni può inoltre eseguire una famiglia diversa ai default.

Non è necessario modificare ora il modello: occorre mantenere separati rendering dei dati conservati, ricostruzione dei dati da summary e nuovi esperimenti. Nessun comando di produzione è stato rilanciato.

### 3. La provenienza degli aggregati block-size è più forte di quella per replica

Gli otto summary locali sono sotto `paper/tables/run_paper_figures_blocksize_sources/`. Le stringhe storiche indicano il checkout `/home/danieledinosse/repositories/ABM_Uni_v3/...`; la verifica applica una rilocazione esplicita, conserva le stringhe originali e registra percorsi risolti/hash delle copie.

Controllati: chiavi uniche `(fee_schedule, cohort, block_time)`, colonne n/media/std/mediana/quantili e scala di visualizzazione ΔLVR. Tolleranza relativa `1e-12`, assoluta zero, per la serializzazione dei float CSV. Non si tratta di repliche nuove. `n` nei summary rappresenta osservazioni aggregate: non va chiamato numero di seed indipendenti.

## Ricerca degli originali: perimetro realmente osservato

Sono state verificate le radici dichiarate dai manifest/generatori e i relativi percorsi candidati:

- `/mnt/external/scenarios`
- `/mnt/external/Backup/repositories/ABM_Uni_v3`
- `/mnt/external/Documents/repositories/ABM_Uni_v3`
- `/mnt/external`
- `/home/danieledinosse/repositories/ABM_Uni_v3`

`/mnt/external` è accessibile ma vuota e **non è un mount**; gli altri percorsi elencati non sono disponibili in questo ambiente. Le due radici di run microstructure indicate dal manifest non esistono nel checkout corrente. Anche i sidecar HTML citati sono assenti dalle radici accessibili.

Questa è una ricerca circoscritta, non un certificato di assenza globale. Non sono stati ispezionati dischi non montati, archivi remoti o l'intero filesystem dell'utente. Il recupero/mount di un backup può cambiare il quadro e richiederà un audit versionato aggiuntivo.

## Verifiche e riproduzione dell'audit

Ambiente: `/home/danielemdn/miniconda3/envs/main/bin/python`, Python 3.11. Il codice di audit non importa il simulatore né i renderer.

Creare la baseline soltanto se la destinazione non esiste:

```bash
/home/danielemdn/miniconda3/envs/main/bin/python -m scripts.analysis.audit_jedc_provenance \
  --spec docs/jedc_a00_sources.json \
  --output abm_results/provenance/jedc_a00_baseline_20261027
```

Verificare le copie anche senza gli originali live:

```bash
/home/danielemdn/miniconda3/envs/main/bin/python -m scripts.analysis.audit_jedc_provenance \
  --verify --output abm_results/provenance/jedc_a00_baseline_20261027
```

Per una nuova osservazione usare un'altra destinazione. Il verificatore confronta ricevuta e tutti i file congelati, non si limita a controllarne l'esistenza. I percorsi mancanti rimangono esplicitamente mancanti, con hash nullo.

Verifiche implementative eseguite: RED per modulo/funzione assenti; GREEN con 18 test mirati; `ruff check` sui due file nuovi; regressione completa `pytest -q` con ambiente main, 219 test passati. Le esecuzioni della baseline finale e gli eventuali aggiornamenti dopo review vengono registrati nel piano principale. La compilazione LaTeX non è necessaria qui: nessun sorgente TeX o asset è stato modificato, e A00 non certifica il build editoriale.

## Riscontro indipendente e controlli supplementari

L'audit read-only indipendente conferma le classificazioni e le lacune. Il controllo locale successivo ha riconciliato le 12 righe della tabella routing con il CSV: tutte le 53 coppie media/SE coincidono alla precisione stampata; i 12 totali fee sono additivi entro `2.28e-13` token 1. La heatmap conserva 36 celle, di cui 24 valorizzate. Ricevuta supplementare con hash degli input: `docs/provenance/jedc_a00_review_checks.json`; non è una modifica del bundle congelato né una verifica PNG↔CSV.

La revisione tecnica separata ha dato PASS sia alla conformità alla specifica sia alla qualità del codice e ha rieseguito i 18 test mirati. Il suo verdetto non era una verifica del bundle finale: questa è stata eseguita direttamente con il comando `--verify` e il confronto degli hash delle copie e degli input.

Ulteriori vincoli del percorso corrente, osservati nel codice:

- `scripts/analysis/common.py:244–274` elimina le directory dei run dopo l'estrazione; il runner colloca gli intermedi in una directory temporanea (`run_paper_figures.py:350–351`). Prima dei nuovi esperimenti va garantita una tabella durevole per replica: conservare solo i grafici finali non soddisfa il contratto della revisione.
- `common.py:153–157` intercetta qualsiasi errore nel salvataggio PNG. Un exit code zero del runner non prova l'aggiornamento dell'immagine; i nuovi run dovranno verificare artefatti attesi e hash, non solo lo stato del processo.
- `regenerate_paper_figures_manifest.json` elenca sei asset coperti ma conserva un solo piano, quello del prezzo rappresentativo. La copertura dichiarata non attesta l'esecuzione di tutti i renderer o la rigenerazione della heatmap.
- Alcuni valori di `tab:common_params` non sono chiavi esplicite del YAML ricostruito (prezzi iniziali, impatto CEX, cooldown): dipendono da default/implementazione, quindi il YAML da solo non è una configurazione effettiva completa.

Questi rilievi non sono stati corretti in A00: incidono sul contratto di esportazione/provenienza dei nuovi esperimenti e non autorizzano una modifica silenziosa del runner storico.

## Gate successivo

L'audit può chiudersi con lacune aperte: ha congelato ciò che esiste e identificato cosa non possiamo certificare. Prima di rivendicare nuove differenze statistiche o equivalenza con il sottomesso, serve decidere se recuperare il backup esterno o ricostruire una nuova base sperimentale dichiaratamente distinta. La riesecuzione integrale non è implicitamente autorizzata. La prossima scheda non viene avviata automaticamente.

### Decisione successiva dell'utente

Dopo la valutazione di A00, l'utente ha scelto di mantenere la **standard deviation** fra repliche come indicazione della dispersione dei risultati PnL e ha autorizzato A01. La discrepanza SD/SE resta documentata come fatto storico; nei futuri generatori/caption la dispersione PnL dovrà essere etichettata SD, con convenzione `ddof` esplicita, senza confonderla con l'incertezza sulle medie o differenze. Questa nota aggiorna la decisione di revisione, non il bundle A00 congelato e non gli asset sottomessi.
