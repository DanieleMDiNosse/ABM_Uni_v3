# Heston: parametrizzazione informata dai dati con vincolo di Feller

## Risultato e perimetro

È disponibile una **parametrizzazione candidata**, non una calibrazione completa di Heston. La scala della varianza e una scala temporale della sua persistenza sono ricavate dai dati; l'intensità degli shock alla varianza è limitata esplicitamente per rispettare Feller. Questo compromesso non riproduce bene l'ampiezza delle oscillazioni empiriche della varianza e non va presentato come tale al reviewer.

Nessun file del simulatore o manoscritto è stato modificato da questa analisi. Nessuna simulazione del modello ad agenti o graduatoria delle commissioni è stata rilanciata. Cambiare i coefficienti dei futuri esperimenti richiederebbe nuove simulazioni e una revisione delle relative conclusioni; la presente stima non convalida retroattivamente i risultati storici.

## Coefficienti candidati, tempo in secondi

| Quantità | Valore | Interpretazione e stato |
|---|---:|---|
| theta | 5.734804420004595e-9 s^-1 | Media della varianza realizzata nel training |
| kappa | 8.859975461080647e-4 s^-1 | Stima approssimata del decadimento dell'autocovarianza |
| sigma_v, indicata anche con eta | 3.0394445196850018e-6 s^-1 | Ampiezza degli shock ridotta dal vincolo di Feller |
| rho | 0 | **Assunzione neutrale, non stima**; i momenti usati non identificano la correlazione prezzo-varianza |
| mu | 0 | Assunzione di prezzo senza drift medio, mantenuta separata dalla stima |
| v0 | theta | Inizializzazione alla media di lungo periodo, non ricostruzione dello stato iniziale storico |
| cex_sigma | 7.572849146790522e-5 s^-1/2 | Radice di theta, coerente con v0 |

Verifica sui valori completi esportati:

    2*kappa*theta = 1.016204528706751e-11
    sigma_v^2    = 9.238222988243192e-12
    2*kappa*theta / sigma_v^2 = 1.10 > 1

L'ultimo rapporto può essere rappresentato in floating point come 1.0999999999999999; resta ampiamente sopra la soglia matematica1. La soglia progettuale1.1 introduce un margine esplicito del10% rispetto a Feller, non è stimata dai dati.

La scala sqrt(theta) corrisponde a circa42.53% di volatilità annualizzata su365giorni e24ore al giorno. La mezza vita della varianza condizionale stimata è circa782secondi, ovvero13.04minuti. Non attribuire a questa stima una precisione maggiore di quella supportata dalle sensibilità riportate sotto.

## Dati realmente utilizzati

- Fonte: archivi pubblici Binance Spot ETHUSDT, candele a un secondo, dodici mesi del2023; SHA-256 pubblicati e controllo integrale dell'integrità ZIP verificati.
-31,527,229 osservazioni; estremi2023-01-01 00:00:00 UTC e2023-12-31 23:59:59 UTC.
-26.38% delle osservazioni senza scambi, contro93.13% degli ETHUSDC precedentemente acquisiti. ETHUSDT è meno sparso in questo campione, ma **non è midprice** e USDT non è identico a USDC/USD.
-3,956 gap temporali, per8,771secondi mancanti. Nessuna interpolazione e nessuna rimozione dei rendimenti estremi per migliorare il fit.
- Le candele vengono etichettate dal timestamp di apertura anche se si usa il close; l'offset uniforme di un secondo non è corretto. I gap rendono non validi i rendimenti campionati e le finestre che li attraversano.
- È stato tentato l'accesso a campioni Tardis di quotazioni luglio/dicembre; non sono stati acquisiti a causa di risposte404 e successivi errori DNS. Non si dichiara un confronto empirico con midprice.

Training: gennaio–settembre2023. Periodo successivo separato: ottobre–dicembre2023. Queste scelte, la griglia principale5secondi e le finestre300secondi sono registrate in PLAN.md prima delle stime.

## Metodo e assunzioni

Il prezzo segue d log P = (mu - v/2)dt + sqrt(v)dW; la varianza segue dv = kappa(theta-v)dt + eta sqrt(v)dB. I due moti browniani possono essere correlati da rho, ma qui la procedura usa momenti della sola varianza e non identifica rho.

1. Si campionano i prezzi ogni5secondi e si sommano i rendimenti logaritmici al quadrato in finestre **non sovrapposte** di300secondi. La somma divisa per300 è una proxy della varianza media per secondo. Si conservano soltanto finestre con supporto completo, inclusi tutti gli zeri osservati.
2. theta è la media di questa proxy nel training.
3. Nel processo CIR (Cox–Ingersoll–Ross) stazionario, per alpha = 2*kappa*theta/eta^2, H durata della finestra e h>=1:

       Cov(vbar_j, vbar_(j+h)) = theta^2/alpha * A^2 * exp(-kappa*H*(h-1))
       A = (1-exp(-kappa*H))/(kappa*H)

   Questa formula tiene conto dell'aggregazione della varianza nel tempo. Non è la covarianza esatta della varianza realizzata con osservazione discreta, rumore di microstruttura, leverage e salti.
4. kappa è stimata dalla forma C_h/C_1 su ritardi fino a un'ora. L'ampiezza implicita è poi alpha_raw = theta^2*A^2/C_1. Si impone alpha = max(alpha_raw,1.1) e si ricava eta = sqrt(2*kappa*theta/alpha).
5. La separazione gerarchica preserva scala e persistenza approssimata quando la dispersione empirica è incompatibile con Feller. Un adattamento congiunto che tentasse di compensare la dispersione eccessiva abbassando kappa fino al bordo della ricerca non sarebbe una scelta ragionevole.
6. Le coppie dell'autocovarianza sono esatte nel calendario e interne allo stesso giorno; non vengono inventati collegamenti tra blocchi bootstrap. Le prime/ultime finestre incomplete di ciascun mese sono escluse. La sensibilità alla durata della finestra modifica sia l'aggregazione sia, vicino ai gap, il supporto.

## Il limite sostanziale del vincolo

Senza il vincolo, i medesimi momenti danno alpha_raw circa0.09480 e sigma_v circa1.03535e-5. Quindi i dati **non suggeriscono spontaneamente Feller soddisfatta**: il vincolo è una scelta modellistica deliberata.

Nel training, l'errore quadratico medio relativo sulle autocovarianze è circa91.07%. Non è un errore sulla media della varianza, né un errore numerico dell'integratore: è un forte scarto nella dispersione e nella dinamica di secondo ordine della proxy empirica. Il grafico diagnostics.png lo mostra senza comprimere o rimuovere i dati sfavorevoli.

Nel periodo successivo, la media della varianza è maggiore del3.54% rispetto a theta del training. Tuttavia le autocovarianze predette con i parametri congelati hanno ancora un errore relativo di circa86.60%. La buona corrispondenza della media non valida l'intera dinamica.

In un CIR stazionario, il coefficiente di variazione della varianza istantanea è1/sqrt(alpha); Feller limita quindi questa dispersione. La varianza media integrata è ulteriormente attenuata temporalmente. Non è possibile pretendere di preservare arbitrariamente l'ampiezza empirica e contemporaneamente imporre quel vincolo nel medesimo modello stazionario.

**Interpretazione consentita:** scenario Heston con scala e persistenza informate dai dati, volutamente meno intermittente per rispettare Feller. **Interpretazione non consentita:** calibrazione fedele dell'intera dinamica di volatilità di ETH o prova che il reviewer considererà sufficiente questa scelta.

## Stabilità e controlli

Ricampionamento di200repliche con blocchi mobili di7giorni, seed20261117; percentili2.5–97.5, da leggere come intervalli di stabilità approssimati, non intervalli di confidenza esatti:

| Quantità | Intervallo |
|---|---:|
| theta |4.853e-9 –7.067e-9 |
| kappa |4.656e-4 –1.462e-3 |
| sigma_v vincolata |2.244e-6 –4.096e-6 |
| mezza vita, secondi |474–1489 |
| alpha senza vincolo |0.0510–0.1854 |

Il vincolo è attivo in tutte le200repliche; nessuna stima di kappa raggiunge il bordo di ricerca. Le sensibilità a prezzi campionati ogni1/5/10secondi e finestre60/300/900secondi sono in sensitivity.csv. La dipendenza di kappa dalla finestra è materiale: non si sostiene una singola scala di decadimento robustamente identificata. Nessuna sensibilità è stata scelta per ottenere un esito economico favorevole.

Sei controlli numerici del kernel nativo QE-M (Quadratic-Exponential con correzione di martingala), con32,768percorsi per controllo, passano i criteri prefissati sui momenti condizionali e sulla martingala del prezzo. Orizzonti1/60secondi, passi1,1/128 e1/4secondi secondo il controllo; sono inclusi rho=-0.5,0,+0.5. Sono controlli numerici circoscritti, non prove di adeguatezza empirica o validazione di ogni possibile orizzonte.

Un esperimento sintetico separato, seed20261118, con16,384percorsi e transizioni marginali CIR esatte più una proxy di varianza realizzata, recupera theta,kappa,alpha con errori rispettivamente circa+0.14%,-2.32%,+0.69%. La parte di osservazione usa integrazione trapezoidale e incrementi gaussiani: non è un campionamento congiunto Heston esatto.

Verifica software finale: 20 test mirati passati e lint dei quattro nuovi file senza rilievi. Suite completa: 1030 passed in 222.53s, exit0, usando l'interprete di progetto. La shell di background ha emesso una diagnostica Conda prima dei test, senza impedirne l'esecuzione. Impronte dei nove artefatti e dei tre produttori confrontate con esito positivo; figura finale ispezionata. Questi controlli verificano implementazione e provenienza, non eliminano lo scarto empirico dichiarato.

## Artefatti

Radice: abm_results/scenarios/heston_feller_informed_20261117_v1/

- PLAN.md: disegno e aggiornamento interpretativo.
- prepared/preparation.json: provenienza, audit completo dei timestamp, gap e pannelli.
- estimates_v2/candidate_parameters.yml: patch candidata con precisione completa e stato di ciascun parametro; **non** è uno scenario completo da eseguire direttamente.
- estimates_v2/results.json: stime, sensibilità, controlli numerici e limiti quantitativi.
- estimates_v2/bootstrap.csv e sensitivity.csv: tabelle riproducibili.
- estimates_v2/diagnostics.png e diagnostics.pdf: diagnostiche leggibili.
- estimates_v2/producer_*.py e artifacts.json: sorgenti congelati e impronte dei risultati.
- estimates_v1: precedente esportazione preservata, stessi coefficienti; v2 aggiunge copie dei sorgenti e chiarisce la legenda della figura.

Dati originali: binance_data/ethusdt_1s_2023_20261117_180335/. Il repository era su e3ab366c4c70a94574d1ad3e38c3f2209ea83ce8 con modifiche preesistenti; gli hash dei produttori effettivi, non il solo commit, identificano questa analisi.

## Riproduzione

Usare /home/danielemdn/miniconda3/envs/main/bin/python. I comandi di preparazione e stima rifiutano una directory di destinazione già esistente; scegliere un nuovo suffisso per non sovrascrivere le evidenze.

    python -m scripts.analysis.heston_informed_fit acquire --raw-root binance_data/ethusdt_1s_2023_20261117_180335
    python -m scripts.analysis.heston_informed_fit prepare --raw-root binance_data/ethusdt_1s_2023_20261117_180335 --output-root abm_results/scenarios/heston_feller_informed_reproduction_v1/prepared
    python -m scripts.analysis.report_heston_informed --prepared-root abm_results/scenarios/heston_feller_informed_reproduction_v1/prepared --output-root abm_results/scenarios/heston_feller_informed_reproduction_v1/estimates
    python -m pytest -q tests/test_heston_informed_fit.py tests/test_heston_informed_report.py

Il riavvio dell'acquisizione riusa i file integri ma cambia i timestamp del manifest: per preservare il collegamento agli artefatti correnti non rieseguire quell'acquisizione nel percorso originale dopo il congelamento. Usare una nuova radice oppure conservare manifest e impronte originali.
