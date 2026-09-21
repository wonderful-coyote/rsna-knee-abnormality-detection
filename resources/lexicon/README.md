# Finding lexicon

`findings.csv` - 325 terms, seven languages, twelve findings.

| column | meaning |
|---|---|
| `finding` | one of the twelve labels, spelled exactly as in `train.csv` |
| `lang` | ISO 639-1, informational - matching does not filter by it |
| `kind` | `direct`, `anatomy` or `pathology` |
| `term` | the phrase, lowercase, accents optional (they are folded at match time) |

`direct` terms assert the finding alone ("derrame articular"). `anatomy` and
`pathology` must co-occur **in the same sentence**, which is what stops a tear
reported in one sentence from labelling a structure described as normal in the
next.

## Extending it

Edit the CSV. Nothing needs recompiling; `RuleExtractor` reads it at
construction. `scripts/build_lexicon.py` regenerates the file from source and
will overwrite hand edits, so add a language there if you are adding one
wholesale.

**The disagreement clusters tell you what to add.** A language the lexicon does
not cover shows up as one direction of disagreement concentrated on one
language and one finding, dozens or hundreds of rows at a time. That is a
missing row here, not a pile of judgement calls.

Coverage is a starter. Seven languages are represented; RSNA says roughly a
dozen are present. Turkish, Polish and the Scandinavian languages have negation
cues in `negation.py` but no finding terms here.

## Two traps

**Word boundaries are applied automatically**, on both sides, so do not write
your own. Do not add a term so short it matches inside other words: "oa" and
"lca" are fine because boundaries protect them, but a two-letter term in a
language with heavy compounding is still a bad idea.

**Severity and laterality are the whole discriminator.** "menisco interno" and
"menisco externo" differ by one word and map to different labels. Never add a
bare "menisco" - it would match both and label them together.
