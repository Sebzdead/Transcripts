# Garbled ASR from the first cut — findings and glossary actions

Source: `../Transcript checking/transcript-review.md`, a proofread of all 23 SRTs
from the first pipeline run. 34 Garbled findings (31 in the per-file tables,
3 from the global vocabulary sweep). This file records what each one was and what
was done about it.

## The finding that governs everything else

**Eleven of these garbles are terms that were already in the glossary, verified,
with a correct `sounds_like`.** Irving Fisher, Bishop Berkeley, Jeans, Eddington,
Meyerhold, Isaak Babel, Alan Woods, Leon Trotsky, Karl Kautsky, Milovan Djilas
and Friedrich Engels were all present and all mangled anyway.

They were mangled because `melia-1` never received them. Every ASR job in the run
logged `vocab=0`. Verified live against the API on 2026-08-18:

```
melia-1  + additional_vocab  ->  HTTP 400  "Additional property additional_vocab is not allowed"
melia-1  no vocab            ->  HTTP 201
language=en + additional_vocab -> HTTP 201
```

So enlarging the glossary cannot by itself fix a single one of these. The ASR
configuration decides whether any of this work reaches the recogniser.

**Resolution: keep `melia-1` and repair afterwards.** Stage S2b (`pipeline/correct.py`,
rules in `corrections.tsv`) applies these findings to the ASR text between
segmentation and transcript export, so the corrections are in place before a human
reads the transcript. 39 rules, 52 replacements across 17 of the 23 talks. The
stage is pure and re-runnable: `corrected_text` is recomputed from `asr_text`
every run, so a rule can be withdrawn as easily as added.

## Garbled findings

| File | Heard as | Should be | Action |
|---|---|---|---|
| 1926 | "journalist strike" ×2 | general strike | **added** |
| 1929 | "Erwin Fisher" | Irving Fisher | already present |
| 1929 | "Willis Oley" | Willis Hawley | **added** (+ Reed Smoot, Smoot-Hawley Act) |
| americanrev | "Ingalls" ×3 | Engels | present, `sounds_like` **extended** |
| build-the-rci | "New York comrades" | new young comrades | not addressable |
| build-the-rci | "Putin" | putting | not addressable |
| build-the-rci | "Hiram Hiram" | Hieronymus Bosch | **added** |
| build-the-rci | "al-Qaeda base", "companies" | cadre base, cadres | **added** |
| build-the-rci | "Nationals, Santana" | The Internationale (sung) | **added** |
| Chavez | "Alan Goodes" ×2 | Alan Woods | present, **extended** |
| cosmology | "Bishop Barkley/Barclay" | Bishop Berkeley | present, **extended** |
| cosmology | "genes" | James Jeans | already present |
| cosmology | "You can do it" ×6 | hallucination loop | not addressable |
| cosmology | "Eve" | ellipse | **added** |
| economics | "Python" ×4 | hyphen (Wellred URL) | Wellred Books **extended** |
| enlightenment | "Gummy", "Gaby" | Camus | **added** |
| france-1936 | "pleasant" | present | not addressable |
| france-1936 | "underworlds the hands of power" | handed power to Pétain | Pétain **extended** |
| france-1936 | "1999" | 1919 | not addressable (years are rejected) |
| lenin-trotsky | "Vronsky" | Trotsky | already present |
| marx | "the Prime Minister", "freedom" | Robert Owen passage | Robert Owen **added** |
| marx | "Arnold Rudge", "Althusarians", "Chatham Library", "Babov" | Ruge, Althusserians, Chetham's, Babeuf | **added** (Babeuf present) |
| multipolarity | "Lennon" | Lenin | present, **extended** |
| multipolarity | "anonymy" ×2 | an enemy | not addressable |
| progress | "initiative mood of production" ×2 | Asiatic mode of production | **added** |
| progress | "deserved", "ant" | dissolved, and | not addressable |
| rojava | "counterfeit" | portrait | not addressable |
| rojava | "Ocalan/Ojalan/Jalan" | Öcalan | present, **extended** |
| shostakovich | "Meyer Hall" | Meyerhold | present, **extended** |
| shostakovich | "Isaac Webel" | Isaak Babel | present, **extended** |
| shostakovich | "Gito", "Milo and Gilas" | Djido, Milovan Djilas | **added** / **extended** |
| social-democracy | "Leibniz" ×3 | Wilhelm Liebknecht | **added** |
| social-democracy | "Babel/Babels" ~15× | August Bebel | **added** |
| social-democracy | "Kowtsky/Kowtski" | Kautsky | already present |
| social-democracy | "Al Qaedas" | cadres | **added** |
| social-democracy | "Callahan" | James Callaghan | **added** (+ Harold Wilson) |
| world-perspectives | "Klaus von Clausewitz", "Klozewitz" | Carl von Clausewitz | **added** |
| yugoslavia | "purchase" ×7, "the Great Purchase" | purges | **added** |
| yugoslavia | "Komin forum" | Cominform | present, **extended** |
| fascism | "Bryning", "Kelle" | Brüning, Bukele | **added** |

Also fixed: two glossary rows damaged by PDF extraction from the 1929 leadoff —
`SMOOTH HAWLEY ACT` → **Smoot-Hawley Act**, `KREDIT ANSTALL` → **Creditanstalt**.

## Not addressable by a glossary

Roughly a third of the findings are ordinary-word confusions, not vocabulary:
*pleasant/present*, *Putin/putting*, *counterfeit/portrait*, *anonymy/an enemy*,
*deserved/dissolved*, *Python/hyphen*, *1999/1919*, and two stretches where the
recogniser hallucinated (the looping "You can do it" in cosmology and the sung
Internationale in build-the-rci). `additional_vocab` boosts terms; it cannot stop
a common word being preferred over another common word.

## Why `sounds_like` uses phonetics, never the attested wrong word

Writing `"purchase"` as a `sounds_like` for *purges* would fix seven captions in
yugoslavia and corrupt every genuine "purchase" in all 23 talks. The entries added
here carry phonetic renderings shaped by what the recogniser actually heard —
`"per jez"`, `"ing gals"`, `"al an gudz"` — which gives the same acoustic hint
without hijacking a real word. The two exceptions to that caution would have been
*Vronsky* → Trotsky (rejected: the Art talk discusses Tolstoy) and
*companies* → cadres (rejected: obviously).
