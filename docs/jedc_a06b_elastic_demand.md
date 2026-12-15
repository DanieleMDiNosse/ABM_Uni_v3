# A06b — Intensità noise fee-sensibile

## Stato e claim

Pilot completato e verificato: nove run T200/start40/seed1109, Model1/JIT off, senza statica100bps. Kernel e driver hanno SPEC PASS e qualità APPROVED scoped; il P2 di pubblicazione è chiuso dal follow-up indipendente, non ignorato. Driver36test, Ruff pulito, ultima suite completa892passati in210.97s. Compute exit0; readback indipendente e verify/resume autenticano il bundle e conservano hash/mtime di222file. Stato: `pilot_completed_verified_N1_not_long_economic_closure`. Campagna lunga21run successivamente conclusa/verificata e analizzata con diagnosi indipendente (`docs/jedc_a06b_long_results.md`, E17/B28); nessuna modifica al manoscritto. Piano: `.hermes/plans/2026-11-06_095015-A06b-domanda-fee-elastica.md`. A06a e A07 restano risultati storici intatti; R2.2 non è chiuso economicamente da questo pilot.

## Assunzione e unità

Nel runner il microstep dura un secondo. Il conteggio degli arrivi noise è Poisson con intensità applicabile:

    lambda_N(t) = lambda_ref * exp[-kappa * (10000*f_t - 1)]

- lambda_ref: ordini attesi per secondo alla fee di 1 bps, non probabilità Bernoulli.
- f_t: commissione simmetrica sull'input in frazione; 1 bps = 0.0001.
- kappa: sensibilità in bps^-1, semi-elasticità rispetto alla commissione in bps.
- f_t è già pubblicata all'apertura del blocco, prima dell'intake; l'intensità resta costante nei suoi microstep. Nessuna dipendenza da una fee futura.
- Al riferimento lambda=lambda_ref esattamente; sotto aumenta e sopra diminuisce quando kappa>0. A kappa=0 si recuperano esattamente gli arrivi preesistenti, senza nuovi draw RNG.

Gli utenti rimangono DEX-only: nessuna valutazione del CEX, nessun instradamento alternativo e nessuna soglia individuale. Non cambiano size, distribuzione dei mark o slippage. Meno arrivi non sono utenti osservati che rinunciano: il modello ridotto non osserva i bisogni latenti né recupera successivamente gli scambi mancanti.

Nessuna rinormalizzazione del flusso totale, cap o floor positivo. kappa e input devono essere numerici finiti e non booleani, con kappa>=0. Il kernel valida fee in [0,1) e rate di riferimento nonnegativo. Overflow rifiutato, underflow a zero possibile e distinto da una domanda economicamente identicamente nulla. Le fee direzionali `linear_asymmetric` con kappa>0 sono rifiutate: non è stata specificata una curva per ciascuna direzione.

## Configurazione e provenienza

Parametro opzionale `simulate.noise_fee_kappa`, default0.0, aggiunto in fondo alla firma per preservare gli argomenti posizionali. Si usa con le intensità per secondo oppure con il fallback storico per blocco, convertito in intensità per secondo. La nuova serie `noise_arrival_rate_series` registra un valore per blocco e può essere richiesta con `record_keys`; non è il conteggio di arrivi osservati.

Le receipt per kappa=0 conservano la specifica esogena precedente. Per kappa>0 dichiarano il modello `exponential_committed_fee_1bps_v1` e non certificano `noise_arrivals`, `noise_side`, `noise_notional` come domini interamente condivisi fra policy: gli insiemi di eventi noise rispondono alla fee endogena. Il rumore indicizzato resta riproducibile, ma prezzi e flussi endogeni non sono input esogeni uguali.

Il bridge A07 dei controlli storici migra esplicitamente soltanto `noise_fee_kappa=0.0`; verifica che nessun'altra differenza di firma sia accettata. Non esegue sorgenti Python archiviati, non riscrive config/hash storici e non indebolisce le guardie A05/A06. I producer correnti includono `core/noise_demand.py` nel set di sorgenti congelati.

## Protocollo approvato per preparazione e pilot

Model1, JIT off, smart0.16/s e noise_ref0.16/s. Politiche: price-gap (`toxicity`), matched A05 congelata (f=0.0005572202735677404), statica1bps. La statica100bps è esclusa dal nuovo esperimento e dal pilot per decisione dell'autore, senza eliminare i suoi risultati precedenti.

Tre sensibilità: 0, ln(2)/9, ln(10)/9 bps^-1, equivalenti a rate a10bps pari a100%,50%,10% del riferimento. Sono stress dichiarati, non stime empiriche. Il matched non viene rifittato e non è necessariamente mean-matched nell'ambiente modificato.

Pilot eseguito: nove celle T200/start40, seed1109 distinto dai seed economici storici controllati, due worker e ambiente numerico a un thread per worker. Verificati meccanica, conservazione, equivalenza dell'osservazione, invarianza1bps, verify/resume e costo. N=1 non consente SD o MCSE fra repliche; non estrapolare conclusioni economiche lunghe dal pilot.

Il lungo proposto ha21traiettorie uniche: price-gap e matched × tre kappa × tre seed, più tre riferimenti1bps, dopo dimostrazione dell'invarianza del riferimento. Non è autorizzato dal pilot. H degli LP ordinari (token1) va letto insieme alla partecipazione smart e al flusso noise, non come ranking scalare di benessere.

## Evidenza disponibile prima del driver/pilot

- Kernel puro con62test unitari; integrazione runner con20test reali e controlli fail-fast.
- Set mirato kernel/integrazione/A07:148pass, inclusi66test A07; nessuna campagna storica rilanciata.
- Otto confronti esatti con il runner congelato prima di A06b: legacy/indexed × static/toxicity × seed71/72, T4, JIT off. Output numerici, ledger e receipt (eccetto path) invariati. Ricevuta `abm_results/provenance/jedc_A06b_pilot_200_40_v1/golden_comparison.json`.
- Checkpoint storico RED:836pass/17fail prima dell'integrazione (nuovo keyword ancora assente). Superato dalla suite finale892passati, non un errore ancora aperto.

Comando di verifica mirato eseguito nell'ambiente main:

    pytest -q tests/test_noise_demand.py tests/test_noise_demand_integration.py tests/test_jit_counterfactuals.py --tb=short

## Driver e pilot verificati

Driver `scripts/analysis/elastic_demand.py`, configurazione `configs/experiments/jedc_A06b_elastic_pilot_v1.yml`. Preflight reale conferma nove celle, seed1109 distinto dai seed storici controllati, migrazione esplicita default0 e freeze del matched, senza creare l'output. Il solo scope lungo è rifiutato dal driver. Le tabelle `paired_policy.csv` e `paired_sensitivity.csv` usano prima meno seconda policy/sensibilità; `paired_advantage.csv` esplicita G=toxicity−reference e D=G(kappa)−G(0). SD/MCSE tra seed sono null nel pilot N1.

Comando di preflight eseguito prima del lancio (ora l'output esiste e il preflight di creazione deve rifiutarlo):

    python -E -m scripts.analysis.elastic_demand --config configs/experiments/jedc_A06b_elastic_pilot_v1.yml --output abm_results/scenarios/jedc_revision_A06b_elastic/pilot_200_40_v1 --validate-only

La CLI compute usa gli stessi argomenti senza `--validate-only`; `--verify` e `--resume` verificano il bundle completo senza risimulare. Entrambe le modalità sono state esercitate anche sul T200:222file hash/mtime invariati. Pubblicazione atomica no-overwrite non significa durabilità a power-loss/fsync; i controlli dei symlink non sono un sandbox contro sostituzioni concorrenti ostili.

## Readback del pilot e limiti economici

Root: `abm_results/scenarios/jedc_revision_A06b_elastic/pilot_200_40_v1/`. Ricevuta parent `abm_results/provenance/jedc_A06b_pilot_200_40_v1/completion_readback.json`; script indipendente `completion_readback.py` nella stessa directory. Autenticati54raw,30sorgenti,54input storici, nove CSV. `replicas.csv` contiene108righe, `arrival_funnel.csv`1800, `demand_diagnostics.csv`18. Manifest e verification SHA sono nella ricevuta.

Finestra [40,200), H ordinari in token1, singolo seed; valori arrotondati solo in questa tabella:

| Sensibilità | H price-gap | H matched | G=price-gap−matched | Arrivi noise price-gap | Arrivi noise matched |
|---|---:|---:|---:|---:|---:|
| zero | 0.806197 | 1.119117 | -0.312921 | 137 | 137 |
| half_at_10bps | 0.685484 | 0.711962 | -0.026478 | 125 | 108 |
| tenth_at_10bps | 0.219237 | 0.350980 | -0.131743 | 77 | 50 |

Il riferimento1bps ha traiettorie native, ledger, draws, funnel e domini RNG identici per tutti i kappa; H=-0.49627985362349136 e137arrivi noise nella finestra. La price-gap applica anche fee inferiori a1bps: il rate osservato varia da0.0125672 a0.1705042 nel caso half e da0.00236183 a0.1911185 nel caso tenth, contro riferimento0.16/s. Quindi è esercitato anche l'aumento sotto la fee di riferimento, non solo la contrazione.

Nel pilot il vantaggio sul matched è negativo già a kappa0 e rimane negativo: non definirne una percentuale di erosione di un vantaggio positivo. I valori D sono0.28644230993904785 e0.18117826040815999token1, ma il singolo seed breve non dimostra miglioramento, non monotonicità generale o robustezza. SD/MCSE sono null. Non ritoccare kappa o controlli per ottenere un segno desiderato.

## Risorse osservate e prossima decisione

Compute95.81s wall, incluso verify finale del driver; user168.97s/system0.59s con due worker. RSS massimo riportato da GNU time185440KiB=181.09375MiB: non è un picco RSS aggregato campionato del gruppo. Bundle19.4461MiB. Fonte `abm_results/provenance/jedc_A06b_pilot_200_40_v1/pilot_time.txt` (exit0). I tempi del readback parent successivo non sono inclusi nel compute.

Il pilot giustifica conservare meccanismo, livelli e disegno proposti: rate corretti, supporto noise positivo in tutte le celle, invarianza del riferimento e contabilità verificati. Non fornisce motivi economici per scegliere altri parametri. Resta da predisporre e approvare il driver/config lungo21traiettorie, con tre seed economici nuovi e disgiunti, freeze e budget/supervisione. Il driver corrente rifiuta lo scope lungo. Non estrapolare un'ETA affidabile linearmente daT200: popolazione, observer e costo possono crescere con l'orizzonte. Nessun rilancio invariato di test o simulazioni è richiesto dal solo raccordo documentale.

Comando effettivo di compute, con PATH dell'ambiente main e thread numerici a1:

    /home/danielemdn/miniconda3/envs/main/bin/python -E -m scripts.analysis.elastic_demand --config configs/experiments/jedc_A06b_elastic_pilot_v1.yml --output abm_results/scenarios/jedc_revision_A06b_elastic/pilot_200_40_v1

È stato eseguito sotto `nice -n 10`, GNU time e deadline540s; nessun retry automatico. Per un bundle già completo usare `--verify` o `--resume`, non compute senza resume.
