# A01b — Andersen QE-M: verifica numerica e pilot ABM

## Stato e conclusione circoscritta

**A01b completata nel perimetro numerico dichiarato:** implementazione opzionale, esecuzioni reali, verifica degli artefatti e review scientifica indipendente riconciliate. Il confronto economico della scheda A01 rimane aperto e dipendente da A02/A04/A05.

Con i coefficienti Heston invariati, **128 sotto-passi per secondo** è il passo più grossolano della griglia provata che supera congiuntamente i gate numerici dichiarati. Il confronto a 256 sotto-passi è conservato. È un candidato pratico per i nuovi esperimenti controllati, non un certificato della legge continua completa, del comportamento esatto al bordo o di calibrazione ETH/USDC.

La distribuzione molto vicino a zero rimane un limite materiale: il QE mantiene un atomo artificiale in zero. Non interpretare i suoi periodi a varianza esattamente nulla come proprietà del CIR continuo. Il confronto economico tra policy e l'eventuale stabilità del ranking non sono stati eseguiti.

## Claim, unità e meccanismo

Il modello assegnato è `dS/S = mu dt + sqrt(V) dW_S`, `dV = kappa(theta-V)dt + eta sqrt(V)dW_V`, con correlazione `rho`. Il tempo è in secondi, `V` è varianza del log-prezzo per secondo. Restano `kappa=1`, `theta=1e-8`, `eta=0.001`, `rho=-0.5`, `v0=2.25e-8`, `mu=0`.

- `core/heston.py` implementa un kernel puro: due normali indipendenti fornite dal chiamante, nessun RNG interno. Rami quadratico/zero-esponenziale, `psi_c=1.5`, `gamma1=gamma2=1/2`.
- I primi due momenti condizionali CIR sono riprodotti dalla legge QE. La correzione M usa la log-MGF centrata e preserva `E[exp(log-return)|V] = exp(mu dt)` quando la MGF esiste. I domini non supportati falliscono esplicitamente, senza fallback o clipping dei parametri.
- `eta=0` usa l'integrale deterministico della varianza; zero significativo e casi degeneri sono espliciti. Il nuovo ramo non eredita il floor iniziale di varianza del legacy.
- `ReferenceMarket`, `simulate()` e la diagnostica delle distribuzioni ricevono la scelta di schema/sotto-passi. Un richiamo al mercato evolve ancora un solo secondo fisico; nessun agente agisce fra i sotto-passi.
- `euler_legacy` e un sotto-passo restano i default per compatibilità. Il metodo legacy è invariato anche nel confronto AST col codice di HEAD; test dedicati verificano la sequenza e lo stato RNG. Non è un'attribuzione di HEAD ai produttori storici.
- I nuovi run CLI registrano scelta effettiva e SHA-256 di kernel, mercato e runner. Gli archivi di verifica legano questi hash ai byte conservati.

**Migrazione esplicita:** per i nuovi run numerici candidati, impostare nella sezione YAML `simulate` le chiavi `cex_heston_scheme: qe_m` e `cex_heston_substeps: 128`. Non cambiare `block_time`, frequenze di arrivo o coefficienti Heston per compensare la discretizzazione. Gli YAML storici senza queste chiavi continuano a usare Euler.

## Disegno e gate

Disegno prefissato in `.hermes/plans/2026-10-27-A01b-qem-esecuzione.md`:

1. Ensemble dopo burn-in: 8 seed, 512 percorsi per seed/gruppo; orizzonte 512 s, burn-in 256 s. Sei passi QE-M, inizialmente 1, 1/4, 1/16, 1/64 s, poi 1/128 e 1/256 s dopo il fallimento del bordo. Riferimenti CIR marginale esatto e GBM(theta).
2. Ensemble terminale indipendente: 4 seed, 32768 percorsi per seed/passo, orizzonte un secondo da `v0`. Confronto dei primi due momenti CIR, CDF noncentral-chi-square a `V/theta = [0.01,0.1,1,10]`, martingala del prezzo e funzione caratteristica del log-rendimento.
3. Le frequenze della CF sono `[0.25,0.5,1,2,4]/sqrt(theta*1s)`. La formula continua è controllata anche integrando indipendentemente le equazioni di Riccati; i test includono correlazioni negativa/positiva, drift non nullo e vol-of-vol positiva molto piccola. Sono verificate le marginali del rendimento e della varianza, non l'intera distribuzione bivariata né tutti i momenti misti.
4. Gate media varianza e RV: scarto dal riferimento entro 2% più 6 errori standard Monte Carlo; CDF entro 0.02 più 6 MC-SE. CF e martingala: 6 MC-SE senza margine di bias aggiunto. Le piccole tolleranze di arrotondamento sono esplicite e scalate alle unità; non regolarizzano rapporti o denominatori.

Gli MC-SE sono calcolati fra percorsi indipendenti, non trattando osservazioni seriali come repliche. Per la CF complessa si usa `sqrt((1-|phi|²)/N)` come scala RMS Monte Carlo, non come intervallo normale unidimensionale esatto. Il criterio è uno screening numerico conservativo, non una prova che il bias sia inferiore al 2% con una specifica copertura statistica.

I metodi e i passi hanno stream indipendenti; nessun claim CRN. Gli stream A01a preesistenti non sono rinumerati. Il confronto CIR esatto riguarda solo la varianza, non un campionamento Heston congiunto esatto.

## Evidenze ottenute

Sono riconciliati **32768 percorsi diagnostici** (24576 QE-M e 8192 controlli) e **786432 percorsi terminali indipendenti**. Ogni passo terminale usa 131072 percorsi.

| Sotto-passi/s | Media V / theta | RV / theta | Tempo V <= 0.01 theta (%) | Gate |
|---:|---:|---:|---:|:---|
| 1 | 1.0106 | 1.0115 | 95.184 | FAIL |
| 4 | 1.0012 | 0.9922 | 93.083 | FAIL |
| 16 | 0.9748 | 0.9606 | 90.662 | FAIL |
| 64 | 0.9884 | 0.9828 | 88.301 | FAIL |
| 128 | 1.0030 | 0.9997 | 87.186 | PASS |
| 256 | 1.0169 | 1.0278 | 86.205 | PASS |

La probabilità stazionaria analitica `V <= 0.01 theta` è **85.289%**. Il tempo di occupazione usa lo stato sinistro alla griglia interna; le CDF di distribuzione usano osservazioni comuni a un secondo. Non sono la stessa statistica, pur condividendo il riferimento marginale dopo burn-in.

A un secondo da `v0`, il passo 1/64 presenta errore CDF alla soglia `0.01 theta` di **0.02922**, oltre il gate **0.02610**. Il raffinamento a 1/128 riduce lo scarto a **0.01768**, e a 1/256 a **0.01016**: non è stata allargata la tolleranza.

A 1/128:

- media temporale V: scarto nominale da theta **+0.302%**;
- RV: scarto nominale da theta **-0.034%**;
- massimo errore CF fra le cinque frequenze: **1.688 MC-SE**, rispetto al gate 6;
- crescita attesa scontata osservata a un secondo: **1.0000002682**, MC-SE **3.730e-7**, riferimento 1;
- tempo osservato a varianza esattamente nulla: **86.887%**. È l'atomo QE, non zero assorbente e non una proprietà certificata del CIR continuo. A soglie molto inferiori a `0.01 theta` la CDF resta sensibilmente distorta: non estendere l'accettazione a quel dominio.

La quasi correttezza della media già a passo grosso non era sufficiente: i controlli congiunti e di distribuzione hanno effettivamente escluso i primi quattro passi.

## Pilot ABM, ripetibilità e costo

Scenario dedicato `configs/scenarios/jedc_revision_A01b_qem_pilot.yml`: 40 blocchi da 5 s, 12 LP configurati, seed 10, policy statica, QE-M/128; output in `abm_results/scenarios/jedc_revision_A01b_qem_pilot/`. È un pilot meccanico da 200 s, non un run paper né un test di ranking.

Due invocazioni CLI reali creano `static_seed10` e `static_seed10_1` senza sovrascrivere: tutte le colonne dei summary coincidono eccetto `run_id`. Le metriche JIT inattive rimangono `nan`, non sono trasformate in zero né usate come prova di un canale attivo. Il test del runner verifica anche il numero di richiami al mercato `T*block_time`, indipendentemente dai sotto-passi.

Tempi wall osservati dei due pilot: **2.18 e 2.21 s**, picco RSS **152236 e 152024 KiB**. Log e output `/usr/bin/time -v` sono conservati in `execution_20261028/`. Questi costi non estrapolano automaticamente ai run lunghi o a popolazioni maggiori.

## Provenienza, verifiche e perimetro protetto

Root: `abm_results/scenarios/jedc_revision_A01b_qem_diagnostics/`.

- `screening_20261028_final/`: griglia iniziale selezionata; CSV per percorso, summary, CDF, momenti nel tempo, grafici e manifest.
- `refinement_20261028_final/`: stessa diagnostica ai due nuovi passi.
- `joint_20261028_final/`, `joint_refinement_20261028_final/`: controlli condizionali e array terminali NPZ con seed/path individuali.
- `verification_20261028_final/`: sorgenti/input congelati prima del run, manifest delle copie, log/risorse, verificatore eseguibile e `verification.json`. Verifica hash, cardinalità/unicità, ricalcolo di ogni media/SD(ddof=1)/MC-SE, statistiche terminali, CF contro Riccati, gate, ripetibilità dei due summary e identità del metodo legacy.

Le root precedenti senza suffisso `_final` restano record delle rispettive versioni e non sono le esecuzioni selezionate. `pilot_20261027/` e `screening_20261028/` precedono anche l'hardening dell'inizializzazione QE-M. Nessun output è sovrascritto. Le quattro nuove diagnostiche selezionate sono legate al driver finale congelato. Il kernel e gli adapter ABM non cambiano nella correzione analitica finale, quindi i due pilot CLI mantengono gli stessi hash del bundle selezionato.

La prima review indipendente ha confermato l'algebra del kernel e la CF nel regime A01b, ma ha trovato una cancellazione per `eta=1e-9`: l'espressione `a-d`, divisa poi per `eta²`, produceva un riferimento errato. Il difetto è stato riprodotto con test RED e corretto razionalizzando il rapporto e valutando `log1p(x)/x` stabilmente (serie locale con resto sotto roundoff, non fallback a eta=0). La regressione Riccati copre ora entrambi i segni di rho anche in questo limite. Tutte e quattro le esecuzioni sono state ripetute con il nuovo driver: la selezione 128/256 è confermata, senza modificare i gate. La frase della prima review «nessun passo selezionabile» riguardava soltanto la griglia iniziale fino a 1/64, non il successivo raffinamento.

La review di follow-up conclude **PASS circoscritto**, senza nuovi difetti riprodotti. Riporta 820 confronti CF/Riccati, inclusi 120 casi ai lati dello switch della serie, errore massimo 9.59e-14, e riconcilia esplicitamente i raffinamenti 128/256. Questa griglia estesa è evidenza riportata dal revisore; la verifica primaria qui conservata è costituita dai test di regressione eseguiti dal parent, dai ricalcoli del verificatore finale e dai sorgenti/input congelati. Il parent ha rieseguito il verificatore sul bundle `_final`, confermato i gate e verificato che tutti gli hash live di codice/config/test coincidano con lo snapshot. Il PASS non si estende all'intera legge bivariata, al bordo continuo, a una garanzia di errore <=2%, alla calibrazione o alle conclusioni economiche.

Checkpoint automatico finale: **288 test passati**, ultimo comando canonico `pytest` in **4.22 s** nell'ambiente Conda `main` (precedente `pytest -q`: 4.55 s); inclusi 25 test diagnostici e le due nuove regressioni tiny-eta. Nessuna modifica a sorgenti/test dopo questa suite. Ruff sui nuovi moduli/test, sintassi delle modifiche, `git diff --check` e QA visiva dei grafici passati; i grafici e CSV dello screening/raffinamento finale sono byte-identici a quelli già ispezionati. Baseline A00: **75 file / 8 oggetti** verificati offline, intatti. Ricevuta `verification_20261028_final/checkpoint_checks.json`. Nessun manoscritto/asset storico modificato da A01b, nessun commit/push. La SD della dispersione PnL scelta dall'utente rimane tale; gli MC-SE di questi controlli numerici hanno un significato diverso.

## Riprodurre

Dalla root del repository, con l'ambiente `main` sul PATH:

    python -m scripts.analysis.diagnose_heston --config configs/experiments/jedc_A01b_qem_diagnostics.yml --output abm_results/scenarios/jedc_revision_A01b_qem_diagnostics/NEW_screening
    python -m scripts.analysis.diagnose_heston --config configs/experiments/jedc_A01b_qem_diagnostics.yml --joint-validation --output abm_results/scenarios/jedc_revision_A01b_qem_diagnostics/NEW_joint
    python -m scripts.analysis.diagnose_heston --config configs/experiments/jedc_A01b_qem_refinement.yml --output abm_results/scenarios/jedc_revision_A01b_qem_diagnostics/NEW_refinement
    python -m scripts.analysis.diagnose_heston --config configs/experiments/jedc_A01b_qem_refinement.yml --joint-validation --output abm_results/scenarios/jedc_revision_A01b_qem_diagnostics/NEW_joint_refinement
    python -m scripts.run --config configs/scenarios/jedc_revision_A01b_qem_pilot.yml
    python abm_results/scenarios/jedc_revision_A01b_qem_diagnostics/verification_20261028_final/verify.py /home/danielemdn/Documents/repositories/ABM_Uni_v3
    python -m scripts.analysis.audit_jedc_provenance --output abm_results/provenance/jedc_a00_baseline_20261027 --verify
    pytest -q

Le root `NEW_*` devono essere nuove: il writer rifiuta directory esistenti. Il verificatore sopra controlla il bundle conservato, non seleziona implicitamente directory nuove. Gli hash provano identità/integrità, non autenticazione contro riscritture coordinate.

## Limiti e prossima decisione

La validazione riguarda il processo assegnato, la parametrizzazione e gli osservabili dichiarati. Non dimostra calibrazione Binance, accuratezza uniforme a ogni soglia, assenza dell'atomo QE o robustezza economica. Cambiare coefficienti/orizzonti o introdurre policy sensibili direttamente alla varianza vicinissima a zero richiede nuovi controlli. Un seed uguale non accoppia automaticamente run Euler/QE-M o policy diverse, perché il consumo RNG cambia. L'accoppiamento esogeno è A02, le metriche/incertezze sono A04 e il confronto di policy A05. Non sono stati avviati per implicazione.

Riferimento: Andersen (2008), DOI `10.21314/JCF.2008.189`; formula confrontata con QuantLib `HestonProcess::QuadraticExponentialMartingale`. Nessuna dipendenza QuantLib aggiunta.
