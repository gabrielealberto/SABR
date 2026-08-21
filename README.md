# SABR volatility calibration

Pipeline accademica in Python per scaricare option chain europee da Yahoo
Finance, ricavare forward e volatilità implicite, calibrare una smile SABR HKLW
per ogni scadenza e costruire visualizzazioni 2D e 3D.

Il ticker predefinito è `^SPX`. Il progetto usa prezzi Black-76 e seleziona una
sola serie (`SPX` oppure `SPXW`) per scadenza, evitando di mescolare contratti
con convenzioni di settlement differenti.

La formulazione matematica, le convenzioni e i limiti sono descritti in
[`METHODOLOGY.md`](METHODOLOGY.md).

## Requisiti

- Python 3.11;
- connessione Internet per Yahoo Finance;
- dipendenze fissate in [`requirements.txt`](requirements.txt) per rendere
  riproducibile l'ambiente verificato.

Installazione in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Utilizzo

Singola scadenza, scelta il più vicino possibile a 60 giorni nel range 30–90:

```powershell
python main.py --symbol ^SPX
```

Tutte le scadenze tra 30 e 180 giorni e superfici 3D:

```powershell
python main.py --symbol ^SPX --all-expirations
```

È possibile fissare esplicitamente `beta` e un tasso continuo flat:

```powershell
python main.py --symbol ^SPX --all-expirations --beta 0.5 --rate 0.04
```

Opzioni disponibili:

```text
--symbol             ticker Yahoo Finance
--output-dir         directory degli output, default data
--beta               beta SABR fissato, default illustrativo 0.5
--rate               tasso annuo continuo flat; se omesso usa ^IRX
--all-expirations    calibra tutte le scadenze nel range 30–180 giorni
```

## Pipeline

1. Scarica bid, ask, volume e open interest.
2. Filtra quote non valide, illiquide o con spread relativo superiore al 20%.
3. Separa serie con radice diversa e conserva quella più liquida.
4. Converte `^IRX` in tasso continuo oppure usa il tasso fornito dall'utente.
5. Stima il forward mediante put-call parity e filtro robusto MAD.
6. Inverte Black-76 con una bisezione vettoriale.
7. Calibra `alpha`, `rho` e `nu` direttamente sui prezzi OTM; `beta` resta
   fissato per evitare il problema di identificabilità con `alpha`.
8. Verifica bounds, condizionamento e arbitraggio statico nel dominio 80–120%
   del forward.
9. Genera smile, slice SABR e superficie continua interpolata sulla varianza
   totale.

## Output

Gli artefatti vengono scritti in `data/` e non sono versionati:

| File | Contenuto |
|---|---|
| `options_clean*.parquet` | chain filtrate, forward e metadati |
| `options_iv*.parquet` | chain con volatilità implicita Black-76 |
| `options_calibrated*.parquet` | prezzi, IV SABR, errori e diagnostiche |
| `sabr_parameters*.parquet` | una riga di parametri per scadenza |
| `sabr_smile.png` | smile statica di una scadenza |
| `sabr_surface.png` | slice SABR con marker di mercato |
| `sabr_surface.html` | versione 3D ruotabile con marker |
| `sabr_surface_smooth.png` | superficie continua senza marker |
| `sabr_surface_smooth.html` | superficie continua ruotabile |

## Verifica

I test non sono necessari per eseguire la pipeline, ma sono mantenuti perché
verificano le proprietà matematiche dichiarate e proteggono da regressioni:

```powershell
python -m unittest discover -v
```

Coprono Black-76, put-call parity, inversione IV scalare e vettoriale, valore di
riferimento HKLW, limite a vol-of-vol nulla, recupero di parametri sintetici,
stima robusta del forward, separazione delle serie, arbitraggio statico e
regressione isotona.

## Struttura

```text
main.py                  orchestratore CLI
src/download_data.py     download, filtri, tasso e forward
src/black_scholes.py     prezzi Black-76 e implied volatility
src/sabr.py              formula lognormal SABR HKLW
src/calibrate.py         calibrazione e controlli per scadenza
src/multi_expiry.py      acquisizione multi-scadenza
src/plot.py              volatility smile 2D
src/surface.py           superfici 3D statiche e interattive
METHODOLOGY.md           equazioni, assunzioni e limiti teorici
tests/                   test matematici e di regressione
data/                    output generati, esclusi da Git
```

## Limiti

Yahoo Finance non è un feed professionale sincronizzato. `^IRX` è un proxy
flat, non una curva OIS, e il day count usa date ACT/365 senza distinguere
l'orario esatto di settlement. HKLW è una formula asintotica e non garantisce
assenza globale di arbitraggio nelle ali.

La superficie continua è una visualizzazione delle slice calibrate: la
proiezione isotona e PCHIP controllano la varianza totale sulla griglia a `K/F`
costante, ma non costituiscono una dinamica SABR multi-scadenza né un solver PDE
arbitrage-free. Il progetto è quindi adatto a studio e ricerca riproducibile,
non a pricing ufficiale o trading live.
