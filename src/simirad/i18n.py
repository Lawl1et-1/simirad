"""User-facing strings of the app in English and French.

`tr(key, lang, **values)` returns the string for a language ("en" by default; unknown languages fall back to
English). Reports, labels and other archive data are never translated: they are shown as the source wrote them.
The text encoder only understands English, which the French UI says next to the text box.
"""

from __future__ import annotations

import string

LANGS = ("en", "fr")

STRINGS: dict[str, dict[str, str]] = {
    # ---------------------------------------------------------------- page
    "tagline": {
        "en": "Find similar past chest X-ray exams in a multi-institution archive, shown with their reports.",
        "fr": "Retrouvez des radiographies thoraciques similaires dans une archive multi-établissements, avec leurs "
              "comptes rendus."},
    "disclaimer": {
        "en": "<strong>Research prototype, not a medical device.</strong> SimiRad retrieves visually similar archived "
              "exams to assist a radiologist; it does not diagnose. Retrieved reports and labels describe other "
              "patients, not the query. Do not upload identifiable patient data; using a real archive requires ethics "
              "approval and anonymization.",
        "fr": "<strong>Prototype de recherche, pas un dispositif médical.</strong> SimiRad retrouve des examens archivés "
              "visuellement similaires pour aider un radiologue ; il ne pose pas de diagnostic. Les comptes rendus et "
              "étiquettes affichés concernent d'autres patients, pas la requête. N'envoyez pas de données patient "
              "identifiables ; utiliser une vraie archive exige l'accord d'un comité d'éthique et l'anonymisation."},
    "empty_state": {
        "en": "Upload a chest X-ray or pick an example, then press <strong>Find similar exams</strong>. The most "
              "similar archived exams appear here, each next to its report when the source has one. Or type a "
              "finding (pneumonia, pleural effusion...) to list the archived exams that have it.",
        "fr": "Déposez une radiographie thoracique ou choisissez un exemple, puis appuyez sur <strong>Trouver des "
              "examens similaires</strong>. Les examens archivés les plus similaires apparaissent ici, chacun à côté "
              "de son compte rendu quand la source en a un. Ou tapez une anomalie (pneumonie, épanchement pleural...) "
              "pour lister les examens archivés qui l'ont."},
    "missing_query": {
        "en": "Upload a query image or a DICOM file, or type a finding to search for.",
        "fr": "Déposez une image requête ou un fichier DICOM, ou tapez une anomalie à rechercher."},
    # ---------------------------------------------------------------- controls (labels go through gr.I18n)
    "examples_label": {"en": "Example queries: held-out exams, not in the archive (select one)",
                       "fr": "Exemples : examens mis de côté, absents de l'archive (cliquez pour en choisir un)"},
    "query_label": {"en": "Query image (PNG or JPG)", "fr": "Image requête (PNG ou JPG)"},
    "query_alt": {"en": "Your query image", "fr": "Votre image requête"},
    "search": {"en": "Find similar exams", "fr": "Trouver des examens similaires"},
    "text_label": {"en": "Find exams with a finding (optional): alone, or with the image",
                   "fr": "Trouver les examens avec une anomalie (facultatif) : seule ou avec l'image"},
    "text_placeholder": {"en": "e.g. pneumonia, or effusion and cardiomegaly (Enter to search)",
                         "fr": "ex. pneumonie, ou épanchement et cardiomégalie (Entrée pour chercher)"},
    "text_info": {
        "en": "Looks up the findings you name in every archived exam's labels and report (no model, so no guessing), "
              "in English or French: \u201cpneumonia\u201d, \u201ceffusion and cardiomegaly\u201d, \u201ceffusion "
              "without pneumothorax\u201d. With an image too, the matching exams are ranked by similarity to it.",
        "fr": "Cherche les anomalies nommées dans les étiquettes et le compte rendu de chaque examen archivé (sans "
              "modèle, donc sans deviner), en français ou en anglais : « pneumonie », « épanchement et "
              "cardiomégalie », « épanchement sans pneumothorax ». Avec une image en plus, les examens trouvés sont "
              "classés par similarité avec elle."},
    "kw_mode_label": {"en": "With several findings, find exams with", "fr": "Avec plusieurs anomalies, trouver les examens avec"},
    "kw_all": {"en": "all of them", "fr": "toutes"},
    "kw_any": {"en": "any of them", "fr": "au moins une"},
    "kw_model_label": {"en": "Use the model-based text search instead (experimental, weak)",
                       "fr": "Utiliser plutôt la recherche texte par modèle (expérimentale, faible)"},
    "region_accordion": {"en": "Search a region only (optional)",
                         "fr": "Rechercher une région seulement (facultatif)"},
    "region_picker": {"en": "Click two opposite corners of the region on this copy of the query",
                      "fr": "Cliquez deux coins opposés de la région sur cette copie de la requête"},
    "region_picker_alt": {"en": "Copy of your query image for choosing a region",
                          "fr": "Copie de votre image requête pour choisir une région"},
    "region_idle": {"en": "No region selected: the whole image is searched.",
                    "fr": "Aucune région sélectionnée : toute l'image est recherchée."},
    "region_first": {"en": "First corner set: click the opposite corner.",
                     "fr": "Premier coin placé : cliquez le coin opposé."},
    "region_selected": {
        "en": "Region selected (outlined; it snaps to a 7 x 7 grid: rows {r0}-{r1}, columns {c0}-{c1}). "
              "**Find similar exams** now compares this region only.",
        "fr": "Région sélectionnée (encadrée ; alignée sur une grille 7 x 7 : lignes {r0}-{r1}, colonnes {c0}-{c1}). "
              "**Trouver des examens similaires** compare maintenant cette région seulement."},
    "clear_region": {"en": "Clear region", "fr": "Effacer la région"},
    "filters": {"en": "**Filters** (optional, empty = everything)", "fr": "**Filtres** (facultatifs, vide = tout)"},
    "source_label": {"en": "Source / institution", "fr": "Source / établissement"},
    "finding_label": {"en": "Finding", "fr": "Anomalie"},
    "topk_label": {"en": "Top-k", "fr": "Résultats"},
    "diverse_label": {"en": "One result per patient (follow-ups and near-duplicates of a patient already shown are "
                            "left out)",
                      "fr": "Un résultat par patient (les examens de suivi et quasi-doublons d'un patient déjà affiché "
                            "sont écartés)"},
    "reports_first_label": {"en": "Exams with a report first (each keeps its similarity rank)",
                            "fr": "Examens avec compte rendu en premier (chacun garde son rang de similarité)"},
    "heat_label": {"en": "Show similarity heatmaps", "fr": "Afficher les cartes de similarité"},
    "heat_note": {
        "en": "Heatmaps show where hiding part of an image lowers the model's similarity score most (occlusion). They "
              "explain the model, not the patient: a highlighted region is not a finding.",
        "fr": "Les cartes montrent où masquer une partie de l'image fait le plus baisser le score de similarité du "
              "modèle (occlusion). Elles expliquent le modèle, pas le patient : une zone mise en évidence n'est pas "
              "une anomalie."},
    "heat_note_cpu": {
        "en": " On this free CPU demo they are computed for the first {n} cards only and take about {s} s.",
        "fr": " Sur cette démo gratuite sans GPU, elles sont calculées pour les {n} premières fiches seulement et "
              "prennent environ {s} s."},
    "dicom_accordion": {"en": "Use a DICOM file instead (anonymized on read)",
                        "fr": "Utiliser plutôt un fichier DICOM (anonymisé à la lecture)"},
    "dicom_label": {"en": "DICOM file", "fr": "Fichier DICOM"},
    "viewer_accordion": {"en": "Image viewer (select an image to enlarge)",
                         "fr": "Visionneuse (sélectionnez une image pour l'agrandir)"},
    "table_accordion": {"en": "Metadata table", "fr": "Tableau des métadonnées"},
    "about_accordion": {"en": "About this archive", "fr": "À propos de cette archive"},
    # ---------------------------------------------------------------- example captions
    "ex_frontal": {"en": "{name}, frontal", "fr": "{name}, de face"},
    "ex_lateral": {"en": "{name}, lateral", "fr": "{name}, de profil"},
    "ex_unsupported": {"en": "Unsupported image (guard demo)", "fr": "Image non prise en charge (démo du garde-fou)"},
    # ---------------------------------------------------------------- results summary
    "summary": {"en": "**Top-{n} {what}** · {label} {hi:.3f} to {lo:.3f}",
                "fr": "**{n} premiers {what}** · {label} de {hi:.3f} à {lo:.3f}"},
    "what_image": {"en": "most similar archived exams", "fr": "examens archivés les plus similaires"},
    "what_region": {"en": "archived exams with the most similar region",
                    "fr": "examens archivés dont la région est la plus similaire"},
    "what_text": {"en": "archived exams matching \u201c{q}\u201d", "fr": "examens archivés correspondant à « {q} »"},
    "what_combined": {"en": "archived exams most similar to the image and \u201c{q}\u201d",
                      "fr": "examens archivés les plus proches de l'image et de « {q} »"},
    "labels_line": {"en": "Labels of the retrieved exams (context for the reader, *not a diagnosis*): ",
                    "fr": "Étiquettes des examens retrouvés (contexte pour le lecteur, *pas un diagnostic*) : "},
    "reordered": {"en": "Exams with a report are listed first; #n is the rank by score.",
                  "fr": "Les examens avec compte rendu sont listés en premier ; #n est le rang selon le score."},
    "heat_not_region": {"en": "Heatmaps explain image-to-image similarity; in region search the matched region is "
                              "outlined instead.",
                        "fr": "Les cartes expliquent la similarité entre images ; en recherche par région, la région "
                              "retrouvée est encadrée à la place."},
    "heat_not_text": {"en": "Heatmaps explain image-to-image similarity; they are not shown for text searches.",
                      "fr": "Les cartes expliquent la similarité entre images ; elles ne sont pas affichées pour les "
                            "recherches texte."},
    "heat_limited": {"en": "Heatmaps are shown on the first {n} cards.",
                     "fr": "Les cartes de similarité sont affichées sur les {n} premières fiches."},
    "text_unused": {"en": "The text query is not used in region search.",
                    "fr": "La requête texte n'est pas utilisée en recherche par région."},
    # ---------------------------------------------------------------- score names
    "score_image": {"en": "similarity", "fr": "similarité"},
    "score_findings": {"en": "finding similarity", "fr": "similarité d'anomalies"},
    "what_findings": {"en": "archived exams with the most similar findings",
                      "fr": "examens archivés aux anomalies les plus similaires"},
    "rank_label": {"en": "Rank similar exams by", "fr": "Classer les examens similaires par"},
    "rank_findings": {"en": "Same findings (default)", "fr": "Mêmes anomalies (par défaut)"},
    "rank_appearance": {"en": "Same appearance", "fr": "Même aspect"},
    "rank_info": {
        "en": "Same findings: a chest X-ray model (RAD-DINO) with a projection trained for findings; it finds exams "
              "with the query's findings more often (precision@10 {old:.3f} to {new:.3f} on held-out queries). Same "
              "appearance: BiomedCLIP's visual similarity. The image check and similarity threshold use BiomedCLIP in "
              "both.",
        "fr": "Mêmes anomalies : un modèle de radiographie thoracique (RAD-DINO) avec une projection entraînée sur les "
              "anomalies ; il retrouve plus souvent des examens avec les anomalies de la requête (précision@10 de "
              "{old:.2f} à {new:.2f} sur des requêtes de test). Même aspect : la similarité visuelle de BiomedCLIP. La "
              "vérification du type d'image et le seuil de similarité utilisent BiomedCLIP dans les deux cas."},
    "rank_note": {
        "en": "Ranked by finding similarity (RAD-DINO, projected); the image check and the similarity threshold use "
              "BiomedCLIP.",
        "fr": "Classés par similarité d'anomalies (RAD-DINO, projeté) ; la vérification du type d'image et le seuil "
              "de similarité utilisent BiomedCLIP."},
    "heat_not_findings": {
        "en": "Heatmaps explain BiomedCLIP's visual similarity, not the finding ranking: choose \u201cSame "
              "appearance\u201d to see them.",
        "fr": "Les cartes expliquent la similarité visuelle de BiomedCLIP, pas le classement par anomalies : "
              "choisissez « Même aspect » pour les voir."},
    "score_region": {"en": "region similarity", "fr": "similarité de région"},
    "score_text": {"en": "text match", "fr": "correspondance texte"},
    "score_combined": {"en": "combined score", "fr": "score combiné"},
    # ---------------------------------------------------------------- cards
    "view_frontal": {"en": "frontal view", "fr": "vue de face"},
    "view_lateral": {"en": "lateral view", "fr": "vue de profil"},
    "study": {"en": "study {id}", "fr": "étude {id}"},
    "report_note": {"en": "Report of this archived exam (a different patient), not a report of your query.",
                    "fr": "Compte rendu de cet examen archivé (un autre patient), pas de votre requête. Texte original "
                          "en anglais."},
    "no_report": {"en": "No report in this source", "fr": "Pas de compte rendu dans cette source"},
    "sec_indication": {"en": "Indication", "fr": "Indication"},
    "sec_comparison": {"en": "Comparison", "fr": "Comparaison"},
    "sec_findings": {"en": "Findings", "fr": "Constatations"},
    "sec_impression": {"en": "Impression", "fr": "Conclusion"},
    "card_findings": {"en": "Findings: {f}", "fr": "Anomalies : {f}"},
    "this_exam": {"en": "This exam", "fr": "Cet examen"},
    "your_query": {"en": "Your query", "fr": "Votre requête"},
    "heat_caption": {"en": "Warm colours: hiding that region lowers the similarity most. This explains the model, "
                           "not a finding.",
                     "fr": "Couleurs chaudes : masquer cette zone fait le plus baisser la similarité. Cela explique le "
                           "modèle, pas une anomalie."},
    "result_aria": {"en": "Result {n}", "fr": "Résultat {n}"},
    "alt_exam": {"en": "Retrieved exam {n}, {view}chest X-ray, {ds}",
                 "fr": "Examen retrouvé {n}, radiographie thoracique{view}, {ds}"},
    "alt_view_frontal": {"en": "frontal ", "fr": " de face"},
    "alt_view_lateral": {"en": "lateral ", "fr": " de profil"},
    "alt_findings": {"en": ", findings: {f}", "fr": ", anomalies : {f}"},
    "alt_heat": {"en": ", with similarity heatmap", "fr": ", avec carte de similarité"},
    "alt_query_heat": {"en": "Query image with similarity heatmap for match {n}",
                       "fr": "Image requête avec carte de similarité pour le résultat {n}"},
    # ---------------------------------------------------------------- guard and notes
    "unsupported": {
        "en": "**Unsupported image type.** SimiRad's archive contains {types} images, and this image does not look "
              "like one: its mean similarity to the {k} closest archive images is {ts:.3f}, below the calibrated "
              "minimum of {thr:.3f}. No results are shown.",
        "fr": "**Type d'image non pris en charge.** L'archive de SimiRad contient des images de type {types}, et "
              "cette image n'y ressemble pas : sa similarité moyenne avec les {k} images les plus proches de l'archive "
              "est de {ts:.3f}, sous le minimum calibré de {thr:.3f}. Aucun résultat n'est affiché."},
    "no_match_filters": {"en": "**No similar exam found.** No archived exam matches these filters.",
                         "fr": "**Aucun examen similaire trouvé.** Aucun examen archivé ne correspond à ces filtres."},
    "no_match_threshold": {
        "en": "**No similar exam found.** The closest exam in the selected archive scores {s:.3f}, below the "
              "calibrated similarity threshold of {thr:.3f} for {ds}. No results are shown.",
        "fr": "**Aucun examen similaire trouvé.** L'examen le plus proche dans l'archive sélectionnée obtient "
              "{s:.3f}, sous le seuil de similarité calibré de {thr:.3f} pour {ds}. Aucun résultat n'est affiché."},
    "gated_one": {"en": "{s}: no exam there looks similar enough to your image (its closest exam is below the "
                        "archive's similarity threshold), so none is shown.",
                  "fr": "{s} : aucun examen n'y ressemble assez à votre image (le plus proche est sous le seuil de "
                        "similarité de l'archive), aucun n'est donc affiché."},
    "gated_many": {"en": "{s}: no exam there looks similar enough to your image (the closest is below each "
                         "archive's similarity threshold), so none is shown.",
                   "fr": "{s} : aucun examen n'y ressemble assez à votre image (le plus proche est sous le seuil de "
                         "similarité de chaque archive), aucun n'est donc affiché."},
    "hidden_one": {"en": "{h} of the {n} most similar images is below the similarity threshold of its archive and "
                         "hidden.",
                   "fr": "{h} des {n} images les plus similaires est sous le seuil de similarité de son archive et "
                         "masquée."},
    "hidden_many": {"en": "{h} of the {n} most similar images are below the similarity threshold of their archive "
                          "and hidden.",
                    "fr": "{h} des {n} images les plus similaires sont sous le seuil de similarité de leur archive et "
                          "masquées."},
    "left_out_one": {"en": "{m} of the {n} most similar images is another image of a patient already in the list (or "
                           "a near-duplicate) and was left out (one result per patient)",
                     "fr": "{m} des {n} images les plus similaires est une autre image d'un patient déjà dans la liste "
                           "(ou un quasi-doublon) et a été écartée (un résultat par patient)"},
    "left_out_many": {"en": "{m} of the {n} most similar images are other images of patients already in the list (or "
                            "near-duplicates) and were left out (one result per patient)",
                      "fr": "{m} des {n} images les plus similaires sont d'autres images de patients déjà dans la liste "
                            "(ou des quasi-doublons) et ont été écartées (un résultat par patient)"},
    "continues": {"en": "; the list continues with the next most similar exams.",
                  "fr": " ; la liste continue avec les examens suivants les plus similaires."},
    "region_note": {
        "en": "Region search: only the boxed region is compared, with the same region (shifted by up to one cell) of "
              "every archive image. Region scores are not calibrated, so no similarity threshold is applied; matched "
              "regions are outlined.",
        "fr": "Recherche par région : seule la région encadrée est comparée, avec la même région (décalée d'au plus "
              "une case) de chaque image de l'archive. Les scores de région ne sont pas calibrés : aucun seuil de "
              "similarité n'est appliqué ; les régions retrouvées sont encadrées."},
    "text_note": {"en": "Text and combined scores are not calibrated, so no similarity threshold is applied to them.",
                  "fr": "Les scores texte et combinés ne sont pas calibrés : aucun seuil de similarité ne leur est "
                        "appliqué."},
    "quality_missing": {"en": "Experimental: text search has not been evaluated for this archive (run "
                              "simirad-text-eval).",
                        "fr": "Expérimental : la recherche texte n'a pas été évaluée pour cette archive (lancez "
                              "simirad-text-eval)."},
    "verdict_weak": {"en": "weak: use it as a rough filter, not a finder",
                     "fr": "faible : à utiliser comme filtre grossier, pas pour trouver une anomalie"},
    "verdict_moderate": {"en": "moderate", "fr": "modéré"},
    "quality_long": {
        "en": "Experimental, {verdict}. On validation images, within one source, text search ranks the named finding "
              "above chance for {b} of {n} findings (mean AP {ap:.2f} vs {ch:.2f} by chance).",
        "fr": "Expérimental, {verdict}. Sur les images de validation, au sein d'une même source, la recherche texte "
              "classe l'anomalie nommée mieux que le hasard pour {b} anomalies sur {n} (AP moyenne {ap:.2f} contre "
              "{ch:.2f} au hasard). Le modèle ne comprend que l'anglais : tapez la requête en anglais."},
    "quality_short": {"en": "Text search is {verdict} on validation images (mean AP {ap:.2f} vs {ch:.2f} by chance).",
                      "fr": "La recherche texte est {verdict} sur les images de validation (AP moyenne {ap:.2f} "
                            "contre {ch:.2f} au hasard)."},
    "verdict_short_weak": {"en": "weak", "fr": "faible"},
    "verdict_short_moderate": {"en": "moderate", "fr": "modérée"},
    # ---------------------------------------------------------------- keyword search (keyword.py)
    "kw_summary": {"en": "**{n:,} archived images match {what}**: {d:,} definite, {p:,} possible.",
                   "fr": "**{n:,} images archivées correspondent à {what}** : {d:,} certaines, {p:,} possibles."},
    "kw_what_all": {"en": "all of {a}", "fr": "toutes ces anomalies : {a}"},
    "kw_what_any": {"en": "any of {a}", "fr": "au moins une de ces anomalies : {a}"},
    "kw_without": {"en": " without {a}", "fr": " sans {a}"},
    "kw_by_source": {"en": "By source: {s}.", "fr": "Par source : {s}."},
    "kw_source_split": {"en": "{name} {n:,} ({d:,} definite, {p:,} possible)",
                        "fr": "{name} {n:,} ({d:,} certaines, {p:,} possibles)"},
    "kw_order_image": {"en": "Shown: definite matches first, then possible ones; within each, by similarity to your "
                             "image (no similarity threshold applies).",
                       "fr": "Affichage : correspondances certaines d'abord, puis possibles ; dans chaque groupe, par "
                             "similarité avec votre image (aucun seuil de similarité n'est appliqué)."},
    "kw_order_plain": {"en": "Shown: definite matches first, then possible ones, alternating between sources.",
                       "fr": "Affichage : correspondances certaines d'abord, puis possibles, en alternant les sources."},
    "kw_order_any": {"en": "Exams matching more of the findings come first.",
                     "fr": "Les examens qui ont le plus de ces anomalies viennent d'abord."},
    "kw_definitions": {
        "en": "Definite: a label, a MeSH tag or a positive sentence of the report. Possible: only an uncertain "
              "(\u201cmay represent\u201d) or past (\u201chistory of\u201d) mention. Negated mentions (\u201cno "
              "pneumonia\u201d) never match.",
        "fr": "Certaine : une étiquette, un terme MeSH ou une phrase positive du compte rendu. Possible : seulement "
              "une mention incertaine (« may represent ») ou un antécédent (« history of »). Les mentions niées "
              "(« no pneumonia ») ne correspondent jamais."},
    "kw_unused": {"en": "Not used (no finding of the vocabulary): {w}.",
                  "fr": "Non utilisés (aucune anomalie du vocabulaire) : {w}."},
    "kw_no_report": {"en": "{s}: no reports in these sources, so their exams match on their labels only.",
                     "fr": "{s} : pas de comptes rendus dans ces sources, leurs examens correspondent donc par leurs "
                           "étiquettes seulement."},
    "kw_no_concept": {
        "en": "**No finding recognised in \u201c{q}\u201d.** Keyword search knows these findings (in English or French, "
              "with common synonyms): {vocab}.",
        "fr": "**Aucune anomalie reconnue dans « {q} ».** La recherche par mots-clés connaît ces anomalies (en "
              "français ou en anglais, avec les synonymes courants) : {vocab}."},
    "kw_try_model": {"en": "For other words, tick \u201c{label}\u201d under the search box (weak).",
                     "fr": "Pour d'autres mots, cochez « {label} » sous le champ de recherche (faible)."},
    "kw_only_exclude": {"en": "**Name a finding to look for:** \u201c{q}\u201d only says what to leave out.",
                        "fr": "**Nommez une anomalie à chercher :** « {q} » dit seulement quoi écarter."},
    "kw_no_match": {"en": "**No archived image matches {what}.**",
                    "fr": "**Aucune image archivée ne correspond à {what}.**"},
    "kw_no_match_filters": {"en": "**No archived image matches {what}** with the selected filters.",
                            "fr": "**Aucune image archivée ne correspond à {what}** avec les filtres choisis."},
    "kw_left_out_one": {"en": "{m} more image of a patient already shown was left out (one result per patient).",
                        "fr": "{m} autre image d'un patient déjà affiché a été écartée (un résultat par patient)."},
    "kw_left_out_many": {"en": "{m} more images of patients already shown were left out (one result per patient).",
                         "fr": "{m} autres images de patients déjà affichés ont été écartées (un résultat par "
                               "patient)."},
    "kw_reordered": {"en": "Within each group, exams with a report are listed first.",
                     "fr": "Dans chaque groupe, les examens avec un compte rendu sont listés d'abord."},
    "kw_definite": {"en": "definite", "fr": "certaine"},
    "kw_possible": {"en": "possible", "fr": "possible"},
    "kw_why": {"en": "Why it matched", "fr": "Pourquoi il correspond"},
    "kw_ev_label": {"en": "{src} label: \u201c{x}\u201d", "fr": "étiquette {src} : « {x} »"},
    "kw_ev_mesh": {"en": "MeSH tag: \u201c{x}\u201d", "fr": "terme MeSH : « {x} »"},
    "kw_ev_report": {"en": "report, {sec}: \u201c{x}\u201d", "fr": "compte rendu, {sec} : « {x} »"},
    "kw_sec_report": {"en": "clinical note", "fr": "note clinique"},
    "kw_status_uncertain": {"en": "uncertain wording", "fr": "formulation incertaine"},
    "kw_status_historical": {"en": "a past illness", "fr": "un antécédent"},
    "kw_borderline": {"en": "borderline", "fr": "limite"},
    # ---------------------------------------------------------------- about
    "about_archive": {"en": "**Archive.** {n} images from {s} sources, {r} with a report or clinical note.",
                      "fr": "**Archive.** {n} images de {s} sources, dont {r} avec un compte rendu ou une note "
                            "clinique."},
    "about_table": {"en": "| Source | Institution | Images |", "fr": "| Source | Établissement | Images |"},
    "about_guard_off": {"en": "**Guard disabled (--no-guard): irrelevant or unsupported results can be shown.**",
                        "fr": "**Garde-fou désactivé (--no-guard) : des résultats non pertinents ou non pris en charge "
                              "peuvent s'afficher.**"},
    "about_guard": {
        "en": "**Guard.** Only {types} images are accepted (image-type threshold {thr:.3f}: mean cosine to the {k} "
              "nearest archive images). Matches below their archive's similarity threshold are hidden ({sims}). "
              "Thresholds were calibrated on held-out validation images (alpha = {alpha}).",
        "fr": "**Garde-fou.** Seules les images de type {types} sont acceptées (seuil de type d'image {thr:.3f} : "
              "cosinus moyen avec les {k} images les plus proches de l'archive). Les correspondances sous le seuil "
              "de similarité de leur archive sont masquées ({sims}). Les seuils ont été calibrés sur des images de "
              "validation mises de côté (alpha = {alpha})."},
    "about_model": {
        "en": "**Model.** Encoder {name} ({dim}-d, L2-normalized embeddings), FAISS {itype} index, similarity = "
              "cosine. Research prototype: see README.md and DATA.md for evaluation, data sources and licences.",
        "fr": "**Modèle.** Encodeur {name} (plongements de dimension {dim}, normalisés L2), index FAISS {itype}, "
              "similarité = cosinus. Prototype de recherche : voir README.md et DATA.md pour l'évaluation, les "
              "sources de données et les licences."},
    "about_hosted": {
        "en": "**Online demo.** Images: IU X-Ray (Indiana University, Open-i / U.S. National Library of Medicine, CC "
              "BY-NC-ND 4.0), NIH ChestX-ray14 (NIH Clinical Center), Kermany et al. (CC BY 4.0), shown downscaled. "
              "The unsupported-image example is a DermaMNIST test image (MedMNIST v2, Yang et al. 2023, from "
              "HAM10000, Tschandl et al. 2018; CC BY-NC 4.0). "
              "The Montgomery and Shenzhen TB sets are not in the online demo: their terms do not allow sharing "
              "them outside a research group.",
        "fr": "**Démo en ligne.** Images : IU X-Ray (Indiana University, Open-i / U.S. National Library of Medicine, "
              "CC BY-NC-ND 4.0), NIH ChestX-ray14 (NIH Clinical Center), Kermany et al. (CC BY 4.0), affichées en "
              "taille réduite. L'exemple d'image non prise en charge est une image de test de DermaMNIST (MedMNIST "
              "v2, Yang et al. 2023, issue de HAM10000, Tschandl et al. 2018 ; CC BY-NC 4.0). "
              "Les jeux de tuberculose de Montgomery et Shenzhen ne sont pas dans la démo en ligne : "
              "leurs conditions interdisent de les partager hors d'un groupe de recherche."},
    "pf_line": {
        "en": "Model estimate of this X-ray's findings (not a diagnosis): {f}.",
        "fr": "Estimation du modèle pour les anomalies de cette radiographie (pas un diagnostic) : {f}."},
    "pf_match_label": {
        "en": "Match the predicted findings (model estimate)",
        "fr": "Faire correspondre les anomalies prédites (estimation du modèle)"},
    "pf_match_info": {
        "en": "Archived exams labelled with the findings the model predicts confidently for your X-ray, ranked by "
              "similarity to it; plain visual similarity when it is not confident. An estimate, not a diagnosis: "
              "see results/findings.md for how much it helps and for which findings.",
        "fr": "Les examens archivés étiquetés avec les anomalies que le modèle prédit avec confiance pour votre "
              "radiographie, classés par similarité avec elle ; la seule similarité visuelle quand il n'est pas "
              "confiant. Une estimation, pas un diagnostic : voir results/findings.md pour son apport, anomalie par "
              "anomalie."},
    "pf_matched": {
        "en": "Matched the findings the model predicts confidently for your X-ray: {f} (a model estimate, not a "
              "diagnosis).",
        "fr": "Correspondance avec les anomalies que le modèle prédit avec confiance pour votre radiographie : {f} "
              "(une estimation du modèle, pas un diagnostic)."},
    "pf_fallback": {
        "en": "The model predicts no finding with confidence for this X-ray, so the results are by visual "
              "similarity alone.",
        "fr": "Le modèle ne prédit aucune anomalie avec confiance pour cette radiographie : les résultats sont "
              "classés par similarité visuelle seule."},
}

DATASET_NAMES_FR = {"kermany": "Kermany pédiatrique"}
MODALITIES_FR = {"chest X-ray": "radiographie thoracique"}
FINDINGS_FR = {
    "no finding": "aucune anomalie", "atelectasis": "atélectasie", "cardiomegaly": "cardiomégalie",
    "consolidation": "condensation", "edema": "œdème", "effusion": "épanchement pleural", "emphysema": "emphysème",
    "fibrosis": "fibrose", "hernia": "hernie", "infiltration": "infiltrat", "mass": "masse", "nodule": "nodule",
    "pleural thickening": "épaississement pleural", "pneumonia": "pneumonie", "pneumothorax": "pneumothorax",
    "tuberculosis": "tuberculose", "opacity": "opacité", "granuloma": "granulome",
    "bacterial pneumonia": "pneumonie bactérienne", "viral pneumonia": "pneumonie virale",   # keyword search
}


def normalize(lang: str | None) -> str:
    lang = (lang or "en").strip().lower()[:2]
    return lang if lang in LANGS else "en"


class _Formatter(string.Formatter):
    """str.format with French number typography: {x:.3f} -> 0,912 and {n:,} -> 14 579 (narrow no-break space)."""

    def __init__(self, lang: str):
        super().__init__()
        self.lang = lang

    def format_field(self, value, format_spec):
        out = super().format_field(value, format_spec)
        if self.lang == "fr" and isinstance(value, (int, float)) and not isinstance(value, bool):
            if "," in format_spec:
                out = out.replace(",", "\u202f")
            if format_spec.endswith(("f", "%")):
                out = out.replace(".", ",")
        return out


def tr(key: str, lang: str | None = "en", **values) -> str:
    entry = STRINGS[key]
    lang = normalize(lang)
    text = entry.get(lang) or entry["en"]
    return _Formatter(lang).format(text, **values) if values else text


def dec(x: float, digits: int, lang: str | None) -> str:
    """A number with `digits` decimals, with a decimal comma in French."""
    out = f"{float(x):.{digits}f}"
    return out.replace(".", ",") if normalize(lang) == "fr" else out


def count(n: int, lang: str | None) -> str:
    """14,579 in English, 14 579 (narrow no-break space) in French."""
    out = f"{int(n):,}"
    return out.replace(",", "\u202f") if normalize(lang) == "fr" else out


def finding(name: str, lang: str | None) -> str:
    return FINDINGS_FR.get(name, name) if normalize(lang) == "fr" else name


def findings(joined: str, lang: str | None) -> str:
    """'effusion; mass' -> translated, same separator."""
    if normalize(lang) != "fr":
        return joined
    return "; ".join(finding(f.strip(), lang) for f in str(joined).split(";") if f.strip())


def modality(name: str, lang: str | None) -> str:
    return MODALITIES_FR.get(name, name) if normalize(lang) == "fr" else name


def gradio_i18n():
    """gr.I18n with every control label, for Gradio's client-side translation."""
    import gradio as gr

    keys = ["examples_label", "query_label", "search", "text_label", "text_placeholder", "text_info", "kw_mode_label",
            "kw_model_label", "region_accordion", "region_picker", "clear_region", "source_label", "finding_label",
            "topk_label", "diverse_label", "reports_first_label", "heat_label", "dicom_accordion", "dicom_label",
            "viewer_accordion", "table_accordion", "about_accordion"]
    return gr.I18n(**{lang: {k: STRINGS[k][lang] for k in keys} for lang in LANGS})
