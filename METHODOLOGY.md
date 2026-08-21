# Metodologia quantitativa

## 1. Convenzioni

Il progetto tratta opzioni europee su un forward positivo. I prezzi vengono
espressi con Black-76:

\[
C=D(T)\,[F\,N(d_1)-K\,N(d_2)],\qquad
d_{1,2}=\frac{\log(F/K)\pm\frac12\sigma^2T}{\sigma\sqrt{T}}.
\]

La put è ottenuta dalla stessa volatilità e soddisfa
\(C-P=D(T)(F-K)\). Il tempo è ACT/365 basato sulle date, il tasso è composto
continuamente e il discount factor è \(D(T)=e^{-rT}\).

## 2. Dati, discount factor e forward

Il tasso può essere fornito esplicitamente con `--rate`. In assenza di override,
`^IRX` viene interpretato come bank-discount yield del Treasury bill a 13
settimane, convertito in zero rate continuo e usato come proxy flat. La fonte è
salvata in `rate_source`.

Per ciascuna scadenza il forward è ricavato dalla put-call parity:

\[
F_i=K_i+\frac{C_i-P_i}{D(T)}.
\]

La stima aggregata è una mediana pesata per l'inverso dello spread call-put;
gli outlier vengono eliminati mediante MAD. `forward_pairs` e `forward_mad`
rendono osservabile la qualità della stima.

Se Yahoo restituisce nella stessa data serie con radici differenti (per esempio
`SPX` e `SPXW`), queste non vengono mescolate: possono avere settlement AM/PM
diverso. Si conserva la serie con maggiore somma di open interest e volume e la
radice scelta viene salvata in `option_series`.

## 3. Modello SABR

Sotto la misura forward si assume

\[
dF_t=\alpha_t F_t^\beta dW_t^{(1)},\qquad
d\alpha_t=\nu\alpha_t dW_t^{(2)},\qquad
dW_t^{(1)}dW_t^{(2)}=\rho\,dt.
\]

Il codice implementa la volatilità Black implicita asintotica HKLW al primo
ordine nel tempo. La valutazione di \(z/x(z)\) usa lo sviluppo in serie vicino
all'ATM per evitare cancellazione numerica. Il dominio è
\(F,K,\alpha,T>0\), \(0\leq\beta\leq1\), \(|\rho|<1\), \(\nu\geq0\).

`beta` è fissato prima della calibrazione: su una singola smile è fortemente
confuso con `alpha`. Il valore 0.5 è un default illustrativo e non una stima né
una costante universale; l'analisi di sensibilità si esegue con `--beta`.

## 4. Calibrazione

Si usa una sola quotazione OTM per strike: put per \(K<F\), call per
\(K\geq F\), limitatamente a \(0.8F\leq K\leq1.2F\). Questo riduce gli effetti
di microstruttura delle opzioni ITM. La calibrazione minimizza residui di prezzo
normalizzati:

\[
r_i(\theta)=\frac{B(F,K_i,T,D,\sigma_{SABR}(K_i;\theta))-M_i}
{\max((ask_i-bid_i)/2,10^{-5}F)}.
\]

La loss `soft_l1` limita l'influenza degli outlier. Quattro punti iniziali e la
parametrizzazione adimensionale
\(\widehat\alpha=\alpha/F^{1-\beta}\) migliorano il condizionamento.
Vengono salvati RMSE in volatilità, RMSE in prezzo, RMSE normalizzato per
half-spread, numero di valutazioni, condizionamento della Jacobiana e presenza
di parametri sui bounds.

## 5. Arbitraggio e superficie

Ogni slice calibrata viene verificata su una griglia tra 80% e 120% del forward.
Il prezzo call deve essere decrescente, avere slope tra \(-D\) e zero ed essere
convesso nello strike. Il controllo è locale al dominio dichiarato: la formula
asintotica di Hagan non è globalmente arbitrage-free.

Le scadenze sono calibrazioni SABR indipendenti, non una singola dinamica SABR
con parametri costanti. La superficie continua è una visualizzazione: a ogni
\(K/F\) proietta la varianza totale sulle sequenze non decrescenti tramite
regressione isotona L2 e interpola con PCHIP senza estrapolare. Questa procedura
evita overshoot temporali sulla griglia, ma non costituisce una prova completa
di assenza di calendar arbitrage a strike assoluto costante.

## 6. Riproducibilità e limiti

Eseguire:

```powershell
python -m unittest discover -v
python main.py --symbol ^SPX --all-expirations
```

Yahoo Finance può fornire quote ritardate o asincrone e non documenta il tipo
di settlement con precisione sufficiente per un day count intraday. Inoltre il
proxy flat `^IRX` non sostituisce una curva OIS. Di conseguenza il progetto è
adatto a studio, calibrazione e diagnostica accademica, non a pricing ufficiale
o trading live.

## Riferimenti

- Hagan, Kumar, Lesniewski, Woodward, *Managing Smile Risk* (2002):
  https://www.maths.univ-evry.fr/pages_perso/crepey/Equities/SABR.pdf
- Hagan et al., *Arbitrage-Free SABR* (2014):
  https://doi.org/10.1002/wilm.10290
- Paulot, *Asymptotic Implied Volatility at the Second Order* (2009):
  https://arxiv.org/abs/0906.0658
