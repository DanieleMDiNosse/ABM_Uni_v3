# A01a — Verifica numerica del generatore Heston

## Esito e stato della scheda

**Diagnostica isolata eseguita; gate sul generatore ancora aperto.** Lo schema attuale non supera il controllo dei momenti della SDE dichiarata per i parametri dello scenario sorgente. Il raffinamento fino a 1/64 di secondo riduce la distorsione ma non la risolve. Non è stato modificato `ReferenceMarket`, non sono state eseguite nuove simulazioni ABM e non è stato misurato un nuovo ranking delle fee.

A01 è quindi distinta in: A01a (questa verifica), A01b (decisione e validazione di un eventuale schema congiunto nuovo, poi pilot ABM), robustezza economica Heston/GBM (dopo RNG A02, metriche A04 e disegno delle policy A05). Non dichiarare completata l'intera scheda o validato un nuovo Heston dalla sola transizione marginale CIR.

**Decisione PnL dell'utente:** mantenere la standard deviation fra repliche per rappresentare la dispersione dei PnL. È distinta dall'errore Monte Carlo della media diagnostica usato qui; nessuna figura PnL o baseline A00 è stata aggiornata.

## Dati di partenza e codice realmente eseguito

- Scenario: `configs/scenarios/section4_microstructure_model0_static.yml`, esplicitamente ricostruito secondo A00.
- Codice legacy osservato: `core/utils.py`, `ReferenceMarket._diffuse_heston`; due Gaussiane indipendenti per micro-step, proiezione della varianza, prezzo con varianza precedente. Un micro-step del runner vale un secondo (`scripts/run.py`, ciclo della diffusione).
- Parametri: kappa=1/s, theta=1e-8 (varianza del log-prezzo per secondo), eta=1e-3, rho=-0.5, v0=2.25e-8, mu=0. L'impatto CEX è escluso dalla diagnostica.
- `2*kappa*theta/eta^2 = 0.02`: la condizione di Feller non è soddisfatta. Ciò non rende inesistente il CIR e non implica zero assorbente quando theta>0.
- Nuova diagnostica: `scripts/analysis/diagnose_heston.py`; nessuna nuova dipendenza oltre allo stack già disponibile. NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 nell'ambiente main.

## Definizioni e controlli analitici

Lo schema legacy, qui chiamato **Euler proiettato**, applica:

`a = v + kappa*(theta-v)*dt`, `b = eta*sqrt(v*dt)`,

`v_next = max(0, a + b*z1)`,

`r = (mu - v/2)*dt + sqrt(v*dt)*(rho*z1 + sqrt(1-rho^2)*z2)`.

Il commento legacy “full truncation” non sostituisce questa definizione: qui lo stato memorizzato è direttamente proiettato a zero, senza uno stato ausiliario negativo. Per dt=1 il kernel diagnostico è stato verificato contro la classe reale su un percorso deterministico di shock; sono separatamente testati clipping, uscita da zero, varianza precedente nel prezzo, rho=-1/0/1, aggiornamento sigma e ramo GBM. L'equivalenza riguarda il dominio del presente scenario, lontano dai floor iniziali/di prezzo di sicurezza della classe.

Per una Gaussiana `X=a+bZ`, se b>0:

- `Pr(X<0) = Phi(-a/b)`;
- `E[max(0,X)] = a*Phi(a/b) + b*phi(a/b)`;
- `E[max(0,X)^2] = (a^2+b^2)*Phi(a/b) + a*b*phi(a/b)`.

Per CIR, posto `q=exp(-kappa*dt)`:

- `E[v_next|v] = theta + (v-theta)*q`;
- `Var[v_next|v] = v*eta^2*q*(1-q)/kappa + theta*eta^2*(1-q)^2/(2*kappa)`.

A v=theta e dt=1s, la media condizionale CIR è theta. Invece lo schema proiettato ha **46.0172%** di probabilità di proposta negativa e media **4.50935*theta**. Queste quantità sono condizionali a uno stato, non frequenze globali del run.

La transizione marginale CIR esatta usata come controllo è `c * noncentral_chisquare(df,lambda)`, dove `c=eta^2*(1-q)/(4*kappa)`, `df=4*kappa*theta/eta^2`, `lambda=v*q/c`. Il caso eta=0 usa la soluzione deterministica. Non è stato aggiunto un prezzo a questa transizione: campionare esattamente la sola varianza non specifica la corretta distribuzione congiunta con prezzo e integrale della varianza.

## Disegno eseguito e unità statistiche

Config: `configs/experiments/jedc_A01_heston_diagnostics.yml`.

- 8 seed espliciti: 101–108; 512 percorsi indipendenti per seed/metodo, quindi 4096 percorsi per ciascun metodo/passo.
- Orizzonte 512 secondi; burn-in 256 secondi; finestra di misurazione [256,512) secondi.
- Euler proiettato con dt=1, 1/4, 1/16, 1/64 secondi. Cambia solo l'integrazione del processo isolato: orizzonte e griglia osservativa non cambiano.
- CIR marginale esatto a intervalli di 1 secondo e GBM con varianza costante theta.
- Stream PCG64 distinti per seed, metodo e numero di sub-step. **Nessun claim di shock condivisi** fra metodi o passi; nessun consumo del RNG globale del simulatore.
- Unità statistica: il percorso indipendente, non i singoli step dello stesso percorso. I seed identificano batch di percorsi; la tabella `per_path.csv` conserva entrambe le identità.

Metriche:

- `mean_variance`: integrale a rettangoli degli stati sinistri sulla griglia interna, diviso per la durata dopo burn-in. Per il CIR esatto è una media di stati campionati a 1s, non un campionamento esatto del suo integrale continuo.
- `negative_proposal_share`: proposte Euler strettamente negative / numero di sub-step nella finestra. Non applicabile a CIR esatto/GBM: null, non zero.
- `zero_time_share`, `near_zero_time_share`: quota della griglia temporale interna con v=0 oppure v<=0.01*theta. Il secondo cutoff è una soglia diagnostica dichiarata, non un floor del modello.
- Spell: massima sequenza osservata di stati zero/near-zero nella finestra, espressa in secondi; censurata ai bordi e alla risoluzione della griglia. Non è il tempo medio di uscita dal bordo né una misura continua esatta delle escursioni fra osservazioni.
- Distribuzione: CDF delle varianze agli estremi destri di una griglia comune a 1s dopo burn-in.
- RV: somma dei rendimenti logaritmici a 1s al quadrato, divisa per la durata. Separatamente si esporta la varianza campionaria dei rendimenti a 1s.
- ACF: rendimenti a 1s al quadrato, centrati per percorso, denominatore dell'ACF campionaria biased; lag fisici 1/2/5/10/20s. Null se indefinita. Le piccole ACF negative dei controlli IID sono compatibili anche con il bias di campione finito, non una prova di mean reversion economica.
- SD dei risultati per percorso con ddof=1 e relativo Monte Carlo SE della media sono campi distinti, denominati esplicitamente. Non stimiamo il SE contando gli step temporali come repliche.

## Risultati osservati

Fonte: `screening_20261027_v2/summary.csv` e riconciliazione indipendente `verification.json`, sotto la radice indicata più avanti.

| Metodo | dt (s) | Varianza media / theta | Proposte negative (%) | Tempo near-zero (%) | RV / theta |
|---|---:|---:|---:|---:|---:|
| Euler proiettato legacy | 1 | 7.3485 | 32.0922 | 32.1161 | 7.2875 |
| Euler proiettato | 1/4 | 6.2554 | 26.8321 | 26.8990 | 6.2718 |
| Euler proiettato | 1/16 | 5.4690 | 22.8802 | 23.1016 | 5.5052 |
| Euler proiettato | 1/64 | 4.8780 | 19.8277 | 20.6082 | 4.8498 |
| CIR marginale esatto | 1 | 1.0051 | N/A | 85.2476 | N/A |
| GBM(theta) | 1 | 1.0000 | N/A | 0 | 1.0001 |

La varianza media teorica nella finestra, dato il burn-in lungo rispetto a 1/kappa, è numericamente theta. Per il CIR esatto la media osservata è compatibile con questo valore entro la tolleranza predefinita di sei Monte Carlo SE; per lo schema legacy la discrepanza non è spiegabile da tale errore Monte Carlo.

La legge stazionaria CIR è Gamma con shape `2*kappa*theta/eta^2` e scale `eta^2/(2*kappa)`. Essa assegna circa **85.2886%** della probabilità a v<=0.01 theta, coerente con il riferimento esatto campionato; l'Euler produce una distribuzione del bordo diversa. Questo confronto separa il problema di bordo dalla sola positività degli stati.

È stato osservato **un solo intervallo di griglia con zero numerico** nel riferimento CIR esatto, tra i 1.048.576 intervalli post-burn dei percorsi. Il campionatore opera in floating point: con parametro shape molto piccolo valori positivi estremamente piccoli possono diventare zero. La legge CIR a tempi deterministici con theta>0 ha una distribuzione continua, senza atomo a zero; quel singolo zero numerico non è prova di assorbimento. Non è stato introdotto un epsilon per eliminarlo.

L'Euler legacy trascorre invece circa **32.0970%** della griglia nello stato esattamente zero. Quando vi entra, al passo successivo la diffusione di varianza è nulla e il drift lo porta a kappa*theta*dt: il bordo non è assorbente, ma il trattamento discreto del bordo altera la distribuzione.

L'ACF media dei rendimenti quadratici a lag 1s è 0.1470 nel legacy, 0.1650 al passo 1/64s e -0.0028 nel GBM(theta). Queste sono diagnostiche del processo isolato sotto leggi con varianze effettive diverse: non identificano il contributo economico della volatility clustering.

## Cosa cambia nel piano

1. Non usare lo schema legacy come rappresentazione numericamente validata della SDE Heston con questi parametri. Può essere mantenuto soltanto come processo discreto esplicitamente definito o come baseline storica.
2. Non sostituirlo automaticamente con 64 sub-step: il residuo bias della varianza è ancora grande. Il presente screening non dimostra convergenza o accuratezza accettabile a quel passo.
3. Per mantenere l'interpretazione SDE, scegliere e validare uno **schema congiunto prezzo-varianza**, controllando momenti, distribuzione, correlazione e sensibilità al passo. Una transizione CIR esatta più un prezzo aggiunto senza derivazione non risolve questa verifica.
4. Il controllo GBM(theta) confronta la stessa varianza media **intenzionale**, non la stessa volatilità realizzata dell'Euler legacy. Un futuro confronto economico mirato al solo clustering deve specificare un abbinamento della variabilità su un campione di calibrazione separato; non scegliere il riferimento ex post sui risultati da valutare.
5. Prima dei confronti economici fuori campione servono A02/A04 e il disegno A05. Perciò la scheda non va chiusa artificialmente eseguendo ora policy su un generatore non ancora scelto.

**Raccomandazione:** conservare il legacy per confronto storico e scegliere un nuovo schema congiunto validato prima dei run di revisione. È una proposta da approvare, non una modifica già applicata.

## Artefatti, costo e riproduzione

Radice finale selezionata:

`abm_results/scenarios/jedc_revision_A01_heston_diagnostics/screening_20261027_v2/`

- `per_path.csv`: 24.576 righe, una per percorso/metodo/passo; seed e path espliciti.
- `summary.csv`: 84 righe metrica/metodo/passo, con n effettivo, SD e Monte Carlo SE distinti; null dove la misura non è eseguita.
- `time_moments.csv`, `distribution.csv`, `theory.json`.
- `design_snapshot.yml`, copie integrali dei due YAML e `manifest.json` con parametri, seed, hash codice/input/output, dipendenze e comando.
- `source_snapshot/`: copie esatte dei due sorgenti dichiarati nel manifest, aggiunte dopo aver verificato che i loro hash concordassero con quelli acquisiti dal produttore.
- `verification.json`: lettura e ricostruzione indipendente delle 84 righe aggregate dai percorsi, unicità/copertura, domini, null e integrità dei file. Include l'hash del manifest finale.
- `heston_diagnostics.png`: media nel tempo, distribuzione/CDF, ACF a lag fisici; CIR esatto non ha una curva di prezzo/ACF.
- `variance_bias.png`: varianza media/theta al variare del passo; barre dichiaratamente Monte Carlo SE, non SD dei percorsi.
- `execution.log`: exit status 0 e costo misurato con `/usr/bin/time -v`: **14.56s wall**, massimo RSS **183560 KiB**.

Il pilot (`pilot_20261027/`) ha verificato CLI/rendering su un campione piccolo: 384 righe, 1.50s wall. Il primo screening (`screening_20261027/`) è conservato ma **superseded**: un controllo visivo ha identificato una legenda condivisa con colori incoerenti nel pannello senza serie CIR. È stato aggiunto un test RED/GREEN e rieseguito tutto nel v2. I cinque hash numerici del primo screening e del v2 coincidono esattamente; sono cambiate soltanto presentazione e identità del sorgente renderer. Non usare i grafici del primo screening.

Da root, con una destinazione nuova:

```bash
/home/danielemdn/miniconda3/envs/main/bin/python -m scripts.analysis.diagnose_heston \
  --config configs/experiments/jedc_A01_heston_diagnostics.yml \
  --output abm_results/scenarios/jedc_revision_A01_heston_diagnostics/<nuovo_run>
```

La CLI rifiuta output esistenti, richiede griglia dt divisibile nella griglia comune 1s, e valida seed, orizzonte, burn-in, parametri finiti, metodi e lag prima di creare output. I file/configurazioni di input non vengono sovrascritti. La diagnostica non certifica da sola il modello per altri parametri, theta variabile o prezzi che raggiungano i floor di sicurezza.

## Verifiche implementative

26 test mirati passati dopo i cicli RED/GREEN per le nuove API e il mapping colori. Comprendono equivalenza del kernel legacy, momenti analitici/quadratura, transizione CIR contro momenti teorici con budget Monte Carlo fissato, caso eta=0, costanza/ACF indefinita, input invalidi, ripetibilità dei file numerici, isolamento del RNG globale e rifiuto di sovrascrittura. `ruff check` sui tre file nuovi passato. Regressione completa `pytest -q` nell'ambiente main: **245 passati**; `git diff --check` passato. Integrità della baseline A00 nuovamente verificata su tutti i 75 file. Controllo visivo finale del v2 superato, inclusi mapping colori e assenza della serie CIR dal pannello ACF.

**Revisione scientifica indipendente: PASS per lo scope diagnostico A01a**, senza difetti sostanziali rilevati. Ha verificato formule, varianza precedente nel prezzo, unità/clock, scope marginale CIR, stream indipendenti, unicità delle 24.576 righe e riconciliazione di hash/statistiche del v2. Le SD teoricamente nulle del GBM presentano soltanto residui floating-point trascurabili, mantenuti espliciti nei CSV anziché sostituiti con un floor. La review non approva un nuovo generatore né conclusioni economiche: il gate di scelta rimane aperto.

Non è stato compilato o modificato il manoscritto: sono diagnostiche nuove fuori dagli asset del paper, non una revisione delle figure sottomesse.
