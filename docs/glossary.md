# Glossary — histology and pathology

Terms added as we go, stage by stage. Short, in my own words.

## Stage 0

**Lymph node** — a small (a few mm to 2 cm) organ of the lymphatic system through
which lymph flows from the tissues. It acts as a filter and an immune "checkpoint":
it is packed with lymphocytes. Cancer cells that break away from a tumour often
travel through the lymphatic vessels and get stuck precisely in the lymph nodes.

**Sentinel lymph node** — the first node (or few nodes) that lymph from the tumour
area drains into. If the cancer starts to spread, this is most likely where it
appears first. In breast cancer the surgeon locates it with a tracer (a radioisotope
and/or a blue dye) and removes it for examination. If the sentinel node is clear,
the patient can usually be spared removal of all axillary nodes (and the
complications that come with it, e.g. lymphoedema of the arm).

**Metastasis** — a focus of cancer at a site distant from the primary tumour, e.g.
breast cancer cells in a lymph node. The presence of nodal metastases is one of the
most important prognostic factors and affects treatment (the "N" category in the
TNM classification).

**Size of a nodal metastasis** — the pathologist measures the largest focus:
- *isolated tumour cells (ITC)* — ≤ 0.2 mm or ≤ 200 cells,
- *micrometastasis* — > 0.2 mm up to 2 mm,
- *macrometastasis* — > 2 mm.

Small foci are easy to miss among millions of lymphocytes — hence the idea of
assisting the pathologist with an algorithm (this was the core of the CAMELYON16
challenge).

**Histology slide / WSI (whole-slide image)** — a tissue sample cut into sections
~3–5 µm thick, placed on a glass slide and stained. A digital scanner turns it into
one gigantic image (a WSI, often > 1 gigapixel), stored as a resolution pyramid —
from a thumbnail to full magnification.

**CAMELYON16** — a public dataset of 400 WSIs of sentinel lymph nodes from breast
cancer patients (two hospitals in the Netherlands), with annotations of the
metastatic regions.

**PatchCamelyon (PCam)** — a dataset of 327,680 patches of 96×96 px cut from
CAMELYON16 slides (about 10× magnification). Label 1 = the central 32×32 px square
contains at least some tumour tissue. It turns the hard "whole slide" problem into
simple image classification.
