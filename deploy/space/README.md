---
title: SimiRad
emoji: 🩻
colorFrom: gray
colorTo: indigo
sdk: gradio
sdk_version: 6.33.1
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Find similar past chest X-ray exams (research demo)
---

# SimiRad: find similar past chest X-ray exams

Give it a chest X-ray (or a short English description) and SimiRad returns the most similar exams from a public
archive of 14,579 chest X-rays from three institutions, each shown next to its report when the source has one.

**Research prototype, not a medical device.** It does not diagnose; retrieved reports describe other patients.
Do not upload identifiable patient data.

- Code, evaluation and data card: https://github.com/Lawl1et-1/simirad
- Project page: https://lawl1et-1.github.io/simirad/
- Interface language: add `?lang=fr` for French; `?__theme=dark` or `?__theme=light` for the theme.
- This free CPU Space computes similarity heatmaps for the first 3 result cards only (about 30 s).

Images: IU X-Ray (Indiana University, Open-i / NLM, CC BY-NC-ND 4.0), NIH ChestX-ray14 (NIH Clinical Center),
Kermany et al. (CC BY 4.0). The Montgomery and Shenzhen TB sets are not included: their terms do not allow
sharing them outside a research group.
