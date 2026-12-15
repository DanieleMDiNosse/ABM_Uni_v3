# A08/A09 — risultati dei pilot mirati T200/start40

## Perimetro

Due pilot verificati, non campagne lunghe:30traiettorie A08 e12 A09, tre seed indipendenti per disegno. Model1, JIT off, trader smart/noise0.16/s ciascuno, noise non elastico. Policy price-gap e costante5.572202735677404bps A05 congelata; nessun refit o100bps. Composizione in ordine **attivi/passivi**. Quote di agenti, non vincoli sulle quote di liquidità realizzata.

H e fee sono livelli della finestra [40,200), in token1; non rendimenti percentuali o annualizzati. Gli aggregati ordinary escludono seed/background e JIT; all_lp comprende tutte le coorti. Tabelle qui: media sui tre seed; SD/MCSE e differenze appaiate nei CSV. Nessuna conclusione di equivalenza statistica o stabilità sul lungo dai soli pilot.

## A08 — composizione LP

| Attivi/passivi | H price-gap | H costante | Fee ordinary price-gap | Fee all_lp price-gap |
|---|---:|---:|---:|---:|
| 20/80 | 1.6255 | 1.8166 | 2.6804 | 4.9976 |
| 40/60 | 1.5604 | 1.5985 | 3.1843 | 5.3268 |
| 50/50 | 1.5357 | 1.6172 | 3.6062 | 5.4662 |
| 60/40 | 1.5462 | 1.6434 | 3.6183 | 5.4536 |
| 80/20 | 1.4626 | 1.5779 | 3.3704 | 5.4601 |

La previsione di assenza di grandi cambiamenti di H è compatibile con questi primi livelli, ma non è una prova di pura redistribuzione a totale invariato. Nel20/80, le fee ordinary price-gap sono inferiori del25.67% al50/50; anche il totale all_lp cambia. La quota media per seed delle fee ricevuta dalla liquidità iniziale/background sale dal32.62% al44.28%. Quota media dei rapporti per seed, non rapporto fra fee medie.

Le SD marginali di H price-gap sono circa1.1–1.2token1: per valutare la sensibilità usare le differenze entro seed, non confrontare soltanto queste SD. Contro50/50, delta H price-gap è +0.0897 (SD0.0867) nel20/80 e−0.0731 (SD0.1618) nell'80/20. Capitale iniziale strategico, budget per agente e valore della liquidità seed sono riconciliati; la L seed è fissata dal bootstrap, non verificata da una traccia indipendente di tutte le posizioni.

In questo pilot H ordinary price-gap è inferiore alla costante nelle cinque composizioni: non promuovere i livelli di un avvio breve a conferma o confutazione del ranking sul lungo. La strategia modifica anche liquidità, tempi e attività effettivi: redistribuzione contabile non identifica un canale causale isolato.

## A09 — impatto esterno

Differenze OFF−ON appaiate entro seed, prima dell'aggregazione; SD campionaria con ddof1.

| Policy | H ON | H OFF | Delta H | SD delta H | Delta fee | Delta input lordo pool |
|---|---:|---:|---:|---:|---:|---:|
| Price-gap | 1.387732 | 1.374689 | -0.013043 | 0.020947 | -0.013933 | +5.283065 |
| Costante | 2.151306 | 2.146631 | -0.004674 | 0.002834 | +0.004610 | +6.617292 |

- Price-gap: rapporto fra delta H medio e H medio ON = -0.940%; variazione DEX share smart = +0.000punti percentuali. Non è media dei rapporti individuali, stima di equivalenza o effetto sul lungo.
- Costante: rapporto fra delta H medio e H medio ON = -0.217%; variazione DEX share smart = +0.271punti percentuali. Non è media dei rapporti individuali, stima di equivalenza o effetto sul lungo.

L'effetto osservato è piccolo in questi seed e nel breve orizzonte. Lo zero disattiva l'impatto su tutti i canali senza disattivare la diffusione; prezzi CEX e decisioni endogene non sono imposti uguali. Il pilot, con JIT off, non estende il risultato economico ai canali JIT anche se questi sono esercitati nei test del parametro.

## Evidenza tecnica e artefatti

-42test mirati passati in25.68s; suite completa971passati in278.41s, dopo l'ultima modifica funzionale del producer. L'analisi successiva è un consumer separato, esercitato sui CSV autenticati; non modifica i sorgenti congelati dei pilot.
- A08 compute exit0 in285.91s e verify read-only exit0;485file scientifici invariati nel verify. A09 compute exit0 in115.43s e verify read-only exit0;239file invariati. Ricevute nella provenienza `abm_results/provenance/jedc_A08_A09_pilots_200_40_v1/completion.json`.
- Analisi riproducibile con `abm_results/provenance/jedc_A08_A09_pilots_200_40_v1/analyze_pilots.py`; root di analisi nuove, rifiuto della sovrascrittura, hash degli input e degli output nei rispettivi `analysis_manifest.json`.
- A08: `abm_results/scenarios/jedc_revision_A08_lp_composition/analysis_pilot_200_40_v1/`.
- A09: `abm_results/scenarios/jedc_revision_A09_impact/analysis_pilot_200_40_v1/`.
- Entrambe le root contengono `seed_levels.csv`, `levels.csv`, `paired_changes.csv`, `pilot_diagnostics.html`. Nella diagnostica A08 gli error bar sono SD dei livelli; in A09 SD delle differenze appaiate, non SD marginali combinate.
- Rendering Plotly verificato tramite browser/DOM: A08 dodici tracce/sessanta punti, A09 quattro tracce/otto punti; titoli, pannelli e SVG presenti. Non è verifica della resa in un PDF del manoscritto.

## Conseguenze per il lavoro successivo

A08: conservare una lettura a tre livelli (ordinary totale, active/passive, background), non raccontare soltanto una spartizione interna. A09: il piccolo effetto nel pilot supporta la fattibilità del confronto richiesto, non chiude automaticamente l'irrilevanza economica sul lungo. Per conclusioni paper-grade definire separatamente l'eventuale orizzonte lungo; i due pilot non lo autorizzano né lo sostituiscono.

Nessun altro sweep sul block time avviato; A10 resta anzitutto chiarimento del trasferimento teorico. A12: i prezzi sono ora conservati, ma correlazioni per tutte le fee schedule e figura finale della banda non ancora prodotte. Estensioni JIT/routing sospese per decisione autore. Manoscritto e risposta inviata non modificati.
