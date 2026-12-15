# A08/A09 — preparazione dei confronti mirati autorizzati

## Domande e perimetro

A08/R1.10 confronta20/80,40/60,60/40,80/20 attivi/passivi, con50/50 come controllo. A09/R2.7 confronta impatto esterno acceso/spento. La previsione dell'autore (redistribuzione delle fee, modesti effetti globali) è un'ipotesi da verificare, non un criterio di selezione degli esiti.

I due disegni brevi mantengono Model1, JIT off, trader smart/noise0.16/s ciascuno, domanda noise non elastica, price-gap e costante5.572202735677404bps congelata da A05. Nessun100bps o refit. A08:30traiettorie, seed1301–1303; A09:12traiettorie, seed1401–1403. Per entrambi T200/start40 e massimo2worker; non sono evidenza lunga equivalente ad A05/A06b. I run50/50 A08 e scala1 A09 sono nuovi controlli dello stesso producer e orizzonte, non confronti impropri con livelli storici di altre finestre.

Piano operativo e decisioni A10/A12/Heston/JIT: `.hermes/plans/2026-11-07_111952-A08-A09-A10-A12-decisioni-autore.md`.

## Parametro d'impatto

`external_impact_scale` è un moltiplicatore adimensionale del coefficiente storico1e-3 della `ReferenceMarket` condivisa. È aggiunto in fondo alla firma di `simulate`, dopo `noise_fee_kappa`, per preservare l'ordine degli argomenti precedenti.

- Default1: coefficiente storico; non si cambia l'equazione concava dell'impatto.
- Zero: nessun aggiornamento di prezzo da impatto; la diffusione esogena resta attiva.
- Valori negativi, Booleani, non numerici o non finiti sono rifiutati prima di output e consumo RNG.
- L'intervento deve coprire arbitraggio, smart CEX, conversioni LP e regolamento JIT. Il pilot non attiva JIT ma i test devono esercitare anche quel canale.
- Prezzi CEX uguali tra scala0 e1 NON sono un invariante: sono un esito dell'intervento. Si appaiano gli input esogeni consentiti, non prezzi e decisioni endogene.

Il loader YAML esistente ricava il nuovo default dalla firma; non sono introdotti alias di configurazione o nuove dipendenze.

## Compatibilità con la provenienza storica

Il bridge di lettura in `jit_counterfactuals.historical_inputs` continua ad autenticare sorgenti, controlli, ricevute e calibrazione A05 congelati. La migrazione esplicita dei parametri neutrali ora è esattamente:

    noise_fee_kappa = 0.0
    external_impact_scale = 1.0

Entrambi sono registrati nella nuova evidenza di lettura. Qualunque parametro aggiuntivo non dichiarato, default modificato o Booleano rimane rifiutato; non si accettano nuove firme genericamente. Questo è caricamento del controllo storico nel nuovo producer, non una dichiarazione che il codice corrente abbia prodotto i risultati archiviati. I manifest/hash/marker storici non vengono aggiornati o riscritti.

Snapshot pre-migrazione e test nella provenienza `abm_results/provenance/jedc_A09_neutral_compatibility_v1/`. Il nuovo test positivo è stato osservato RED (1failed/2passed); dopo la migrazione e l'estensione del controllo negativo Booleano, il gate mirato complessivo ha restituito60passed in32.33s, exit0:

    pytest -q tests/test_impact_historical_compatibility.py tests/test_noise_demand_integration.py tests/test_elastic_demand.py --tb=short

Gate finale del producer coordinato successivamente completato:42test mirati passati in25.68s e971test dell'intera suite passati in278.41s, exit0. I test includono smoke reali dei due CLI, prezzi conservati, non-interferenza della registrazione, contabilità, tutti i canali d'impatto e verifica/tamper dei nuovi output. Il preflight congelato lega i31sorgenti A08 e35 A09; ricevuta `abm_results/provenance/jedc_A08_A09_pilots_200_40_v1/preflight.json`.

## Stato della preparazione

Preparazione e pilot completati: A08 30/30 e A09 12/12, compute e verify read-only exit0, rispettivamente485 e239file scientifici invariati nel verify. Due worker per campagna, esecuzione sequenziale, guardie risorse rispettate. Risultati preliminari, CSV e figure in `docs/jedc_a08_a09_pilot_results.md`; ricevuta `abm_results/provenance/jedc_A08_A09_pilots_200_40_v1/completion.json`. A09 mostra piccoli effetti sul breve; A08 richiede una lettura che includa anche la liquidità background, non soltanto redistribuzione active/passive. Nessuna chiusura della robustezza lunga implicata e nessun lungo avviato.

I nuovi output conservaranno prezzi DEX/CEX, ledger, conteggi e configurazioni effettive per le successive diagnosi. L'assenza dei prezzi nelle cache A05 ispezionate non viene sostituita con serie inventate. Nessun manoscritto modificato o risposta inviata.
