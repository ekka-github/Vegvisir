# DEVLOG
## Notater og observationer fra test af Vegvisír og Magi

#### Forord
Idéen med dette er ikke at skabe en produktionsklar model til brug, træning i nuværende fase (DEC 2026) er slet ikke tilstrækkelig til at kunne opnå det nivaeu endnu.
Jeg vil bruge dette til at forstå nærmere hvordan det hele fungerer frem for "mere data = bedre resultater". 
Claude er blevet brugt til finde de bedst egnede datakilder og til hjælp med at udarbejde forskellige tilgangsvinkler

### 09-12-2026 Log 1
#### Genstart af programmet m. ny data og fremgangsmetode
Programmet har været sat på pause i forbindelse med andre projekter og mangel på let og offentligt tilængeligt data til brug og sammenligning med andre modeller trænet på ens data
Danish Dynaword har fremskudt som værende et populært dataset på Hugging Face og nye modeller trænet på det data kommer ud regelmæssigt

I første forsøg vil jeg starte med 200MB data, og ifølge samtlige kilder er en ratio af 15-20 tokens per parameter en god ratio
Dertil vil Magi ende omkring 10-15 mio. parameters

Tokenization tog få minutter, og med min bærbares indbygget grafikkort tog træning cirka 1½ time. Resultatet er som forventet - usammenhængende, men med spor af nongelunde grammatik og forståelse for hvad der bliver efterspurgt.
Jeg gav den promptet "Hvad er hovedstaden i Danmark?" hvortil den gav følgende resultat.


```
PS C:\Users\poizo\PycharmProjects\Vegvisir> python sample.py --prompt "Hvad er hovedstaden i Danmark?" --n 2
checkpoint fra iter 19500, val loss 3.027

--- 1 ---
Hvad er hovedstaden i Danmark?
Det forstår jeg ikke.
Måske vil jeg have en anden type.
Død?
Nej, jeg skal ikke.
Det er ikke min skyld.
Hun er ikke min.
Det er ikke mig, der vil give os hjem.
```

Umiddelbart ligner det at modellen genkender at det er et spørgsmål, men ved ikke hvad svaret er så den falder tilbage til
de gange den har set et spørgsmål i sin træningsdata og går fra det. Ligeledes, ved at skrive "hvem er du?" kan modellen genkende at der er tale om en person, og gør tungt brug af "du", "jeg" og "vi", meget mere end i andre prompts.

Det er også tydeligt at se at kontekstvinduet er meget lille, i det modellen bliver ved med at gentage sig selv. Ved promptet "Mit navn er Christian" før jeg følgende:

```
Mit navn er Christian Riels, og jeg er blevet valgt til at sige, at jeg var enig i, at vi skal have gjort noget ved de her problemer, og at vi ikke bliver nødt til at have
 de her problemer, som de her mennesker ikke har lyst til, fordi de ikke har lyst til det. Jeg vil bare sige, at jeg synes, at regeringen gør noget for at gøre det ordentl
igt, og at den dialog skulle gå rigtig godt, fordi der nu står, at de ikke har lyst til at løse det her problem, og fordi de ikke har lyst til at løse det. Så det er jo og
så derfor, vi har lavet en aftale om nogle af de ting, vi har lavet, og som vi også har lavet sammen med Dansk Folkeparti. Jeg synes, at vi har lavet en aftale. Jeg tror, at det er en fordel, at det her forslag er et udtryk for, at det kunne man ikke have med, og der er også et udtryk for, at man har ret mange udfordringer,

```

Det viser sig også at af de 200MB data hentet, så er en stor del af det omhandlende politik og regeringen.

Ved prompt "mit navn er christian" uden stort bogstav i Christian svarer modellen meget anderledes:

```
PS C:\Users\poizo\PycharmProjects\Vegvisir> python sample.py --prompt "Mit navn er christian"
checkpoint fra iter 19500, val loss 3.027

--- 1 ---
Mit navn er christian H.B.1.
Hej, dr.
Kør ind.
Her er det.
Jeg er den eneste, jeg er her for en gang siden.
Jeg vil gerne give dig noget.
Det sker aldrig.
Jeg troede jeg...
Jeg er en af dem, der er her.

```

Mit gæt er at modellen ikke er bekendt med "christian" da langt i de fleste sammenhæng så vil christian staves med stort C.


Opsummering:
- Resultater fra samples under træning v. cirka 75% er meget tilsvarende det endelige resultat
- Træning tager minimum to timer i nuværende konfiguration.
- Stavelser af samme ord (stort forbogstav) kan have stor indflydelse - skal undersøges nærmere (lav alt data om til lille?)
- Speciele tegn som ? kan have markant indflydelse på forståelse af prompt, undersøges nærmere

