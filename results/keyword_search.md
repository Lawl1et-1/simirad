## Keyword search (labels and reports, no model)

Archive: 15,121 images. Building the evidence for every finding takes 1.4 s once; a search then takes 4 ms on average.

### Report mentions checked by reading the clause (held-out half of the IU studies)

The rules (vocab.py) were written on one half of the IU studies. The other half (1,792 studies, 5,463 mentions: 1,308 definite, 270 possible, 3,885 negated by the present rules) is only used here: each round draws mentions at random, stratified by the rules' verdict and shuffled, and each clause is judged without seeing the verdict (results/keyword/check_rN.csv; the verdicts are in sample_rN.csv). One annotator, the developer, who is not a radiologist and who wrote the rules, so the check is not independent. Judged: present (stated, including 'consistent with'; a finding whose cause alone is hedged counts as present), uncertain (hedged: may, possible, suggesting, versus, a differential, borderline), past (only a previous finding), absent. A masked word (IU's de-identification left 'XXXX') was read as no word, except 'most XXXX', which both the rules and the judge read as 'most likely'; hedges hidden by the masking are missed by both. 95% Wilson intervals.

#### Round 1: the rules as first written (150 mentions)

| rules said | n | judged present | uncertain | past | absent | rules right | 95% CI |
|---|---|---|---|---|---|---|---|
| definite | 60 | 55 | 4 | 1 | 0 | 92% | 82% to 96% |
| possible | 40 | 2 | 29 | 0 | 9 | 72% | 57% to 84% |
| negated | 50 | 0 | 0 | 0 | 50 | 100% | 93% to 100% |

* Precision of report matches (the clause names the finding as present, uncertain or past): definite 60 of 60, possible 31 of 40. Definite matches the clause only hedges: 4; possible matches it states plainly: 2 (these rank lower than they should).
* Negation: 9 of 100 matches were negated in the clause (false matches; 95% CI 5% to 16%); 0 of 50 mentions the rules negated were not negated (missed matches).

| finding | rules said | judged | clause | note |
|---|---|---|---|---|
| pneumothorax | uncertain | absent | No focal consolidation, suspicious pulmonary opacity, pneumothorax or definite pleural effusion |  |
| effusion | uncertain | absent | No focal consolidation, suspicious pulmonary opacity, pleural effusion, or pneumothorax |  |
| opacity | uncertain | absent | No pneumothorax, pleural effusion or suspicious focal air space opacity |  |
| cardiomegaly | positive | uncertain | Accounting for technical factors heart size XXXX borderline enlarged | borderline |
| atelectasis | positive | uncertain | There is mild XXXX scarring and/or atelectasis in the lung bases | scarring and/or atelectasis: a differential |
| nodule | uncertain | absent | There are no suspicious pulmonary nodules or infiltrates |  |
| nodule | uncertain | absent | No suspicious pulmonary mass or nodule is seen |  |
| effusion | uncertain | present | Bilateral large pleural effusion, possibly from pleuritis or sympathetic from the known pancreatitis | the effusions are described; only their cause is hedged |
| opacity | uncertain | absent | No suspicious pulmonary opacities |  |
| atelectasis | positive | uncertain | There is bibasal interstitial opacity and left basal platelike opacity XXXX due to discoid atelectasis and/or XXXX scarring | masked word, then due to atelectasis and/or scarring |
| mass | uncertain | absent | No suspicious pulmonary nodules or masses |  |
| opacity | uncertain | present | Followup examination is suggested following treatment to confirm clearing of the opacities | a follow-up recommendation; the opacities exist now |
| pneumothorax | uncertain | absent | No focal consolidation, suspicious pulmonary opacity, pneumothorax or definite pleural effusion |  |
| opacity | uncertain | absent | No focal consolidation, suspicious pulmonary opacity, large pleural effusion, or pneumothorax is identified |  |
| pneumonia | positive | uncertain | It would be difficult to completely exclude a superimposed pneumonia | difficult to exclude |
| nodule | positive | past | Correlation with prior radiographs would be helpful to identify the location of the previously described nodule | previously described, not located on this exam |

#### Fixes after round 1

After round 1, five error patterns were fixed, by rule and not by sentence, and checked on the development
half, where they changed 117 of its 5,352 mention verdicts (93 uncertain to negated, 17 definite to possible, 7
possible to definite; the TB labels built with the same rules did not change):

* "suspicious" hedges only what it is suspicious *for*: "no focal consolidation, suspicious pulmonary opacity,
  pneumothorax or pleural effusion" is a list of negated findings (all 9 false matches of round 1);
* "borderline" inside a mention ("heart size borderline enlarged") makes it possible;
* "difficult to completely exclude", "cannot entirely exclude": an adverb no longer breaks the phrase;
* "scarring and/or atelectasis" is uncertain;
* a cue after a comma hedges what follows, not the mention: "large effusion, possibly from pleuritis" is an effusion.


With the fixed rules, 148 of the 150 round-1 mentions get the judged verdict (not an independent estimate: these mentions showed the errors).

#### Round 2: the fixed rules, on new mentions (120 mentions)

| rules said | n | judged present | uncertain | past | absent | rules right | 95% CI |
|---|---|---|---|---|---|---|---|
| definite | 40 | 37 | 1 | 1 | 1 | 92% | 80% to 97% |
| possible | 40 | 0 | 40 | 0 | 0 | 100% | 91% to 100% |
| negated | 40 | 0 | 0 | 0 | 40 | 100% | 91% to 100% |

* Precision of report matches (the clause names the finding as present, uncertain or past): definite 39 of 40, possible 40 of 40. Definite matches the clause only hedges: 1; possible matches it states plainly: 0 (these rank lower than they should).
* Negation: 1 of 80 matches were negated in the clause (false matches; 95% CI 0% to 7%); 0 of 40 mentions the rules negated were not negated (missed matches).

| finding | rules said | judged | clause | note |
|---|---|---|---|---|
| atelectasis | positive | uncertain | opacities are unchanged and compatible with subsegmental atelectasis or scarring | atelectasis or scarring: a differential |
| pneumothorax | positive | absent | Pleural effusions or pneumothorax | a fragment with no verb: it does not say either is present (the report has the sentence as is; 'No' was probably lost in dictation) |
| nodule | positive | past | However, given the presence of small nodules on the XXXX chest CT scan and patient history of prostate cancer, recommend further evaluation with XXXX scan (unless already recently performed) | seen on an earlier CT, not described on this radiograph |

### Report rules against IU's MeSH tags (held-out half)

1,792 studies. MeSH tags were coded by hand from the same reports, with negation resolved, but coders leave out minor findings and decide borderline ones, so this is agreement, not accuracy. Keyword search uses both: an IU exam matches when either names the finding.

| finding | MeSH | report definite | both | precision vs MeSH | recall vs MeSH | recall incl. possible |
|---|---|---|---|---|---|---|
| atelectasis | 130 | 115 | 110 | 0.96 | 0.85 | 0.98 |
| cardiomegaly | 135 | 133 | 127 | 0.95 | 0.94 | 0.95 |
| consolidation | 9 | 12 | 9 | 0.75 | 1.00 | 1.00 |
| edema | 19 | 17 | 15 | 0.88 | 0.79 | 1.00 |
| effusion | 70 | 55 | 54 | 0.98 | 0.77 | 0.94 |
| emphysema | 44 | 46 | 42 | 0.91 | 0.95 | 0.98 |
| fibrosis | 3 | 2 | 2 | 1.00 | 0.67 | 1.00 |
| hernia | 21 | 21 | 20 | 0.95 | 0.95 | 1.00 |
| infiltration | 27 | 24 | 22 | 0.92 | 0.81 | 1.00 |
| mass | 7 | 8 | 5 | 0.62 | 0.71 | 0.71 |
| nodule | 46 | 69 | 43 | 0.62 | 0.93 | 0.96 |
| pleural thickening | 17 | 10 | 10 | 1.00 | 0.59 | 0.71 |
| pneumonia | 18 | 20 | 15 | 0.75 | 0.83 | 1.00 |
| pneumothorax | 9 | 10 | 8 | 0.80 | 0.89 | 0.89 |
| opacity | 222 | 216 | 212 | 0.98 | 0.95 | 0.97 |
| granuloma | 186 | 184 | 183 | 0.99 | 0.98 | 0.99 |

### Labels

NIH ChestX-ray14 and Kermany exams (and, in the local app, the tuberculosis sets) match on their datasets' own labels, which cannot be checked without reading the images: NIH's were mined from reports by NLP (its authors reported over 90% precision on a hand-checked subset; later studies found more noise), Kermany's were graded by physicians, the tuberculosis sets' come with clinical readings. Keyword search is exact with respect to these labels; their errors are its errors.

### Matches per finding (public archive, as in the browser demo; definite + possible)

The local app also searches the two tuberculosis sets, whose data are not published.

| finding | images | iu_xray | kermany | nih_cxr14 |
|---|---|---|---|---|
| no finding | 5,756 | 2,435 | 1,102 | 2,219 |
| atelectasis | 951 | 554 + 98 |  | 299 |
| cardiomegaly | 701 | 534 + 71 |  | 96 |
| consolidation | 197 | 53 + 11 |  | 133 |
| edema | 187 | 81 + 55 |  | 51 |
| effusion | 623 | 256 + 47 |  | 320 |
| emphysema | 295 | 187 + 31 |  | 77 |
| fibrosis | 186 | 40 + 12 |  | 134 |
| hernia | 99 | 81 + 6 |  | 12 |
| infiltration | 721 | 106 + 58 |  | 557 |
| mass | 161 | 32 + 22 |  | 107 |
| nodule | 476 | 282 + 23 |  | 171 |
| pleural thickening | 176 | 66 + 10 |  | 100 |
| pneumonia | 3,254 | 87 + 68 | 3,054 | 45 |
| bacterial pneumonia | 1,951 |  | 1,951 |  |
| viral pneumonia | 1,105 | 0 + 2 | 1,103 |  |
| pneumothorax | 120 | 46 |  | 74 |
| tuberculosis | 15 | 8 + 7 |  |  |
| opacity | 901 | 889 + 12 |  |  |
| granuloma | 786 | 719 + 67 |  |  |
