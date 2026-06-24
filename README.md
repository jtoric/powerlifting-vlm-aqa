# Analiza powerlifting videa (Gemma 4)

Python skripta koja iz powerlifting videa prepoznaje **koja je vjezba** prikazana i
procjenjuje **je li tehnika ispravna**, koristeci multimodalni model Gemma 4
lokalno preko [Ollame](https://ollama.com). Rezultat se ispisuje u konzolu.

## Trenutno stanje

Skripta radi s modelom **`gemma4:e4b`** uz **default parametre** (bez dodatnih
opcija) i ispisuje rezultate analize u konzolu. Pokreni:

```bash
python analyze_lift.py data\squat.mp4 --model gemma4:e4b
```

Primjer ispisa u konzoli:

```
Izvuceno 5 frameova, saljem modelu 'gemma4:e4b'...
Vjezba: Squat (pouzdanost 95%)
Tehnika: ISPRAVNA
Problemi:
  - Nema vidljivih ozbiljnih problema; tehnika je vrlo dobra.
Napomena: Dubina cucnja je adekvatna, koljena prate liniju stopala.
```

> Napomena: model `gemma4:e2b` je manji i brzi, ali u praksi cesto krivo
> prepoznaje vjezbu (vision mu je preslab). Za pouzdanije rezultate koristi
> `gemma4:e4b`.

## Kako radi

LLM-ovi gledaju slike, ne video. Skripta uzorkuje frameove iz videa (zadano ~1 fps,
ravnomjerno kroz cijelo trajanje), salje ih modelu kao niz slika i trazi strukturirani
JSON odgovor, koji potom formatira i ispisuje u konzolu.

## Instalacija

1. Instaliraj Ollamu: https://ollama.com
2. Povuci model:
   ```
   ollama pull gemma4:e4b
   ```
3. Python ovisnosti:
   ```
   pip install -r requirements.txt
   ```

## Koristenje

```bash
# Preporuceno: default parametri + e4b model
python analyze_lift.py data\squat.mp4 --model gemma4:e4b

# Cisti JSON izlaz
python analyze_lift.py data\bench.mp4 --model gemma4:e4b --json
```

> Savjet: drzi se default `--fps` (1.0). Visoke vrijednosti (npr. `--fps 10`)
> nagomilaju previse slicnih frameova i znaju pogorsati rezultat.

### Opcije

| Opcija         | Default      | Opis                                              |
|----------------|--------------|---------------------------------------------------|
| `video`        | (obavezno)   | Putanja do video datoteke                         |
| `--fps`        | `1.0`        | Koliko frameova/sek uzorkovati                    |
| `--max-frames` | `8`          | Maksimalan broj slika poslanih modelu             |
| `--model`      | `gemma4:e2b` | Naziv Ollama modela (preporuka: `gemma4:e4b`)     |
| `--json`       | (off)        | Ispis cistog JSON-a umjesto formatiranog teksta   |

## Napomene

- Gemma 4 modeli su **multimodalni** (tekst + slika), dizajnirani za lokalno
  pokretanje. (Napomena: `gemma3n:e2b` je preko Ollame text-only i NE prima slike.)
- Ovo su relativno mali lokalni modeli: prepoznavanje vjezbe je obicno solidno,
  dok je ocjena tehnike okvirna i ne zamjenjuje strucnu procjenu trenera.
- Vise frameova = sporija analiza i veci kontekst; 5-8 frameova obicno je dovoljno
  za jedno ponavljanje.
```
