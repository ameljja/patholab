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

## Stage 1

**H&E (haematoxylin and eosin)** — the basic stain in pathology. Tissue on its own
is almost transparent; two dyes with opposite chemical properties make it possible
to tell nuclei apart from the rest of the cell.
Rule of thumb: **purple = nuclei, pink = everything in between**.

**Haematoxylin** — a basic dye (in practice used with an aluminium mordant) that
binds to acidic (*basophilic*) structures, above all DNA in the nucleus and RNA in
ribosomes. It stains them dark blue to purple.

**Eosin** — an acidic dye that binds to basic (*eosinophilic*) structures: cytoplasmic
proteins, collagen, red blood cells. It stains them pink to red; red blood cells are
bright red-orange.

**Cell nucleus / chromatin** — the nucleus contains DNA packed into chromatin.
Dense chromatin gives a dark, uniform nucleus (e.g. a lymphocyte); loose,
"vesicular" chromatin gives a paler, granular nucleus, often with a visible
**nucleolus** (where ribosomes are made, typical of actively growing cells such as
cancer cells).

**Cytoplasm** — the inside of the cell outside the nucleus. Pink in H&E. The ratio
of nuclear to cytoplasmic size (*N:C*) is an important feature: a lymphocyte is
almost all nucleus, while a cancer cell has a large nucleus but also more cytoplasm.

**Lymphocyte** — a small (~7 µm) round immune cell, the main "resident" of a lymph
node. In H&E: a dark, round nucleus with a thin rim of cytoplasm. At PCam
magnification it looks like a small dark dot (~7 px).

**Cancer cell (breast cancer in a lymph node)** — larger than a lymphocyte, with a
large, irregular nucleus (*pleomorphism*), paler chromatin and a nucleolus, and
more pink cytoplasm. It grows in compact nests and sheets, sometimes forming
structures that resemble glandular ducts.

**Adipose tissue** — surrounds the node. Fat dissolves during slide preparation, so
fat cells look like empty white "bubbles" with thin pink septa.

**Mitosis (mitotic figure)** — a cell in the middle of dividing; the chromosomes are
visible as a dark, compact band or star. Many mitoses are a feature of a
fast-growing tumour.

**Stain variability** — the same tissue type looks different depending on the lab,
the dye batch, the section thickness and the scanner (from blue-purple to
pink-brown). This is a trap for a model: it may learn the hospital's colour instead
of the morphology. Remedies: colour augmentation (Stage 2) and stain normalisation
(Stage 4).

## Stage 2

**True / false positive and negative (TP, FP, TN, FN)** — the four cells of the
confusion matrix. In detecting metastases the errors are not equivalent:
a **false negative** (a missed metastasis) can mean the patient is undertreated,
while a **false positive** usually ends with extra verification by a pathologist
(e.g. immunohistochemical staining). That is why an assistive system is tuned to be
more "sensitive", accepting more false alarms.

**Sensitivity (recall)** — the share of true metastases the test detected:
TP / (TP + FN). High sensitivity = few misses.

**Specificity** — the share of normal cases the test correctly classified as normal:
TN / (TN + FP). High specificity = few false alarms.
Sensitivity and specificity "pull in opposite directions" — moving the decision
threshold gains one at the cost of the other.

**ROC curve and AUC** — the ROC curve shows sensitivity vs. (1 − specificity) for all
possible thresholds. AUC (area under the curve) is a single, threshold-independent
number: the probability that a random patch with tumour gets a higher score than a
random patch without tumour. 0.5 = a coin toss, 1.0 = perfect separation. In
CAMELYON16, AUC was the main measure for comparing algorithms with pathologists.

**Immunohistochemistry (IHC)** — staining with antibodies that "light up" a specific
protein. In breast cancer sentinel nodes, for example, staining for cytokeratins is
used (proteins of epithelial cells, which are normally absent from a lymph node).
It helps find single cancer cells missed in H&E; in CAMELYON16 it was used to verify
the annotations.

## Stage 3

**Foundation model in pathology** — a large network (usually a Vision Transformer)
trained on tens of millions of tiles from thousands of slides **without labels**.
It learns a general "language" of tissue: what nuclei, glands, stroma and
inflammation look like. Its features are then reused for many tasks (detecting
metastases, cancer subtyping, predicting mutations) with only a small number of
labelled examples. Examples: Phikon (Owkin), UNI (Mahmood Lab), Virchow (Paige),
H-optimus (Bioptimus).

**Self-supervised learning** — training without a pathologist's labels: the model is
given a task made up from the images themselves, e.g. "recognise that two
differently cropped and recoloured views come from the same tile" or "reconstruct
the masked parts of the image" (Phikon uses iBOT, which combines both ideas).
Labels in pathology are expensive (hours of a specialist's time), while unlabelled
slides number in the millions — which is why this approach works so well here.

**TCGA (The Cancer Genome Atlas)** — a public US dataset of about 11,000 patients
with 33 cancer types: H&E slides (WSIs) plus genetic and clinical data. The most
common data source for pretraining pathology foundation models (Phikon: about
40 million tiles from TCGA).

**Magnification vs. µm/px** — "20×" and "40×" are names from the optical
microscope; in digital pathology the resolution in micrometres per pixel is more
precise: 40× ≈ 0.25 µm/px, 20× ≈ 0.5 µm/px, 10× ≈ 1 µm/px. The model only sees
pixels, so it matters that its input shows tissue at the scale it was trained on —
otherwise a cell nucleus has the "wrong size" for it. That is why PCam patches (10×)
are upscaled from 96 to 224 px before being fed to Phikon (trained at 20×).

**Linear probe** — a way to assess the quality of features: the foundation model is
frozen and only the simplest classifier (logistic regression) is trained on its
output. If that is enough to tell tumour from normal tissue well, the features
already "know" about morphology. Advantages: fast (seconds instead of hours), needs
little data, hard to overfit.

## Stage 4

**How a pathologist reads a slide** — always from low to high magnification. First a
glance at the whole section at low power (2–4×) to see its architecture: where the node
capsule, the cortex and the fat are, and whether anything looks out of place. Then
suspicious areas are examined at medium power (10×) and only then single cells at high
power (20–40×). A WSI viewer copies this workflow, and so does our code: tissue is found
on a low-resolution overview, and pixels at full detail are read only where needed.

**Resolution pyramid (pyramid levels)** — a WSI file stores the scan several times:
level 0 is the full resolution (~0.25 µm/px, "40×"), and each further level is a
downsampled copy (usually 2× or 4× smaller per step), down to a thumbnail. Reading a
region "at 10×" means reading it from the level closest to 1 µm/px instead of shrinking
the gigapixel original. Coordinates in OpenSlide are always given in level-0 pixels.

**Tissue mask** — a binary map of where tissue is on the slide. Typically 70–90% of a
slide is empty glass; skipping it saves most of the computation and avoids asking a
model about patches it has never seen (glass, dust, pen marks).

**Otsu's threshold / triangle threshold** — two automatic ways to pick a cut in a
histogram. Otsu chooses the cut for which the two groups are as different from each other
as possible (maximal between-class variance); it works best for two balanced peaks. The
triangle method finds the "foot" of one dominant peak by drawing a line from the peak to
the end of the histogram's tail and taking the point farthest below it. On a slide's
saturation histogram, glass is one tall narrow peak and tissue a long tail from pale fat
to dense lymphoid tissue: Otsu then separates pale from dense tissue and loses the pale
part, while the triangle method separates glass from all tissue. Notebook 02 compares both.

**Tiling** — cutting the tissue into small, fixed-size squares that a model can process
one at a time. Tiles are defined in physical units (here 96 px at ~0.97 µm/px ≈ 93 µm,
the same as a PCam patch), so they cover the same piece of tissue regardless of the
scanner's exact resolution.

**Optical density (OD)** — a measure of how much light the stained tissue absorbs:
OD = −log(I / I₀), where I is the transmitted light and I₀ the light through empty
glass. By the Beer–Lambert law OD grows linearly with the amount of dye, which makes it
possible to "unmix" a colour into the contributions of haematoxylin and eosin.

**Stain normalisation (Macenko method)** — a way to reduce stain variability
(see Stage 1). For each image it estimates the two colour vectors of haematoxylin and
eosin in OD space, computes how much of each dye every pixel contains, and re-colours
the image with the vectors of a reference image. The morphology stays the same; only
the "shade" of the lab changes. It is one of the standard preprocessing steps when
slides come from more than one hospital.

## Stage 5

**Tumour probability heatmap** — a map of a slide in which every tile is coloured by the
model's estimated probability that it contains tumour. It is not a diagnosis but a guide for
the eye: it shows a pathologist where to zoom in first, which is how such tools are meant to
be used (as a "second reader" that speeds up the search for small metastases).

**Ground-truth annotation (pathologist's outline)** — in CAMELYON16, pathologists outlined
every metastasis as a polygon, checked with immunohistochemistry (cytokeratin staining, which
makes epithelial cancer cells stand out in a lymph node). The outlines are the "truth" used
for scoring, but they are drawn by hand at a limited zoom, so their edges are approximate and
very small groups of cells may be outlined loosely or not at all.

**Subcapsular sinus** — the space just under the capsule of a lymph node, into which lymph
from the afferent vessels flows first. Cancer cells carried by the lymph usually settle here
first, so small metastases are typically found at the edge of the node; the micrometastasis
in test_065 lies at the node's edge too. Pathologists screen this rim carefully.

**Dice coefficient and IoU (intersection over union)** — two measures of how well a
predicted region overlaps the true one. IoU = overlap / union; Dice = 2·overlap / (size of
prediction + size of truth). Both are 1 for a perfect match and 0 for no overlap; Dice is
always a bit higher than IoU. Unlike AUC they depend on the chosen threshold, and they punish
false alarms heavily when the true region is small.

**Prevalence and the decision threshold** — prevalence is how common the positive class is.
A model trained on balanced data (PCam: 50% tumour) learns probabilities that fit that 50%
world. On a slide where 0.1% of the tissue is tumour, the same 1–2% false-alarm rate yields
far more false tiles than true ones. This is the same reason screening tests in medicine
produce many false positives when a disease is rare: the threshold must be chosen for the
setting where the test is used, on data that are not the test set.

**False positives in a lymph node** — normal structures can resemble tumour at the scale of
one tile: germinal centres (clusters of large, pale, actively dividing B cells), clusters of
histiocytes (large macrophages with abundant cytoplasm) in the sinuses, and crushed or
poorly fixed tissue at the edge of a section. On the heatmaps, false alarms appear as
scattered single tiles inside the lymphoid tissue and along the edges of tissue fragments;
which of these they are needs a look at high magnification (Stage 6 viewer).

## Stage 6

**Annotation boundary effect** — zooming into the "false alarms" with the highest probability
shows that many of them are real tumour cells just outside the pathologists' outline: the
outline was drawn by hand at low magnification and follows the edge of a metastasis only
roughly. Part of what the metrics call false positives is therefore an imprecise reference,
not a model error. That is why medical AI papers report how the ground truth was made, and
why scoring at tile level (rather than pixel level) is the fairer choice here.

**Tumour mimics in a lymph node** — on the tumour-free slide (test_062), the strongest false
alarms lie inside lymphoid tissue where a few larger cells with pale, open nuclei sit among
the small dark lymphocytes; these are most likely histiocytes or activated cells of a
germinal centre. At 10x, a model sees "large pale nuclei in a cluster" and leans towards
tumour; a pathologist also uses the context (the cells' arrangement, the surrounding follicle)
and, when unsure, an immunohistochemical stain (cytokeratin is positive in breast-cancer cells,
negative in histiocytes and lymphocytes).

**Low-power and high-power view** — pathologists' terms for scanning a slide at low
magnification (to see architecture: where the follicles, sinuses and fat are) and confirming
at high magnification (to see the cells: nuclear size, shape, nucleoli, mitoses). The viewer
mirrors this: the heatmap is the low-power view, the neighbourhood and the 40x tile are the
high-power view.

**Adipose tissue as a false alarm** — some false alarms on test_001 sit in fat at the edge of a
lymph node: large empty fat cells with thin membranes and a few cells squeezed between them.
At 10x such a tile holds little stained tissue and an unusual texture; the model is unsure
(P ≈ 0.6) rather than confident. It is a reminder that a model only knows the kinds of tissue
it was trained on, and PCam patches were sampled mostly from cell-rich regions.
