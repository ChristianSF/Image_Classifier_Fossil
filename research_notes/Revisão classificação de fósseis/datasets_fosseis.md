# Public fossil image datasets and benchmarks, and aggregator sources of museum fossil images (2015-2026)

Context: positioning of the MNHN Paris fossil collection on GBIF (dataset b275a4c1-9859-4f3c-8ead-d86dde820fbc, 138,792 occurrences with images, CC BY 4.0; download DOI 10.15468/dl.j9hbhr).
Research date: 2026-11-29. GBIF numbers were queried live from the GBIF API on that date.

## 1. What public fossil image datasets exist?

### Takeaway
There are only a few large, openly labelled fossil image datasets. The largest general-purpose one, FID (Liu et al. 2023, 415,339 images in 50 clades), was crawled from the web, labelled only at clade level, and is released as image URLs rather than image files. Most other public datasets cover microfossils (foraminifera, radiolaria, ichthyoliths, pollen) imaged under microscopes. Wilf et al. 2021 (fossil leaves at family level) is the main macrofossil exception. No public dataset gives museum-curated, species- or genus-level labels across many macrofossil groups at a scale near 10^5 specimens. That is the gap the MNHN dataset can fill.

### Cited Findings

Inventory table (all items verified unless marked UNVERIFIED):

| Dataset | Reference | Size | Taxa / labels | Image type | License / access |
|---|---|---|---|---|---|
| Fossil Image Dataset (FID) | Liu, X. et al. (2023). Automatic taxonomic identification based on the Fossil Image Dataset (>415,000 images) and deep convolutional neural networks. *Paleobiology* 49(1). DOI 10.1017/pab.2022.14 | 415,339 images | 50 clades in 5 superclades (e.g., ammonoids, belemnites, bivalves, brachiopods, corals, crinoids, trilobites, microfossils, vertebrates, plants, trace fossils); clade-level labels | Mixed web images (museum, field, literature); conodonts, forams and trace fossils supplemented from literature | Image URLs on Zenodo (10.5281/zenodo.6333970); tables on Dryad (10.5061/dryad.51c59zwb0); model at ai-fossil.com. Image copyright belongs to the original websites |
| Wilf et al. leaf dataset | Wilf, P., Wing, S.L., Meyer, H.W., Rose, J.A., Saha, R., Serre, T., Cúneo, N.R. et al. (2021). An image dataset of cleared, x-rayed, and fossil leaves vetted to plant family for human and machine learning. *PhytoKeys* 187: 93-128. DOI 10.3897/phytokeys.187.72350 | 30,252 images: 26,176 cleared/x-rayed extant leaves (354 families) plus 4,076 fossil leaves (48 families) | Family level | Museum specimen photographs (fossils mostly Late Cretaceous to Eocene, many from Florissant) | Figshare Plus (article 14980698); the listing says some files have download restrictions |
| Endless Forams | Hsiang, A.Y. et al. (2019). Endless Forams: >34,000 modern planktonic foraminiferal images for taxonomic training and automated species recognition using convolutional neural networks. *Paleoceanography and Paleoclimatology* 34: 1157-1177. DOI 10.1029/2019PA003612 | 34,640 images | Modern (core-top/sediment) planktonic forams, species level (~35 species); CNN reached 87.4% top-1 | Reflected-light microscope images | endlessforams.org portal and Zooniverse; article CC BY-NC-ND |
| Atlantic planktonic forams (AutoMorph) | Elder, L.E., Hsiang, A.Y. et al. (2018). Sixty-one thousand recent planktonic foraminifera from the Atlantic Ocean. *Scientific Data* 5: 180109. DOI 10.1038/sdata.2018.109 | >124,000 objects; 61,849 planktonic forams with images and 2D/3D shape | 34 sediment samples; general classification for about 4/5 of objects; 24,846 identities withheld as a test set | Microscope images plus extracted 2D/3D morphometrics | Zenodo |
| Marchant et al. foram training sets | Marchant, R., Tetard, M., Pratiwi, A., Adebayo, M., de Garidel-Thoron, T. (2020). Automated analysis of foraminifera fossil records by image classification using a convolutional neural network. *Journal of Micropalaeontology* 39(2): 183-202. DOI 10.5194/jm-39-183-2020 | Several sets (Endless Forams, MD022508, MD9712138) | Planktonic and benthic forams, late Pleistocene cores | Microscope (MISO system) | CC BY 4.0; data on Zenodo 10.5281/zenodo.3996436; code 10.5281/zenodo.3996358 |
| Radiolarian (closely related species) | Zenodo record 1475908 (2018), supplementary material for a neural-net microfossil species classification paper | ~2.6 GB zipped images plus code | Radiolaria | Microscope | Zenodo |
| Middle Eocene radiolarians, ODP Leg 207 | Dataset DOI 10.57745/E9YXW6 (Recherche Data Gouv, 2023); used in "Convolutional neural network application on a new middle Eocene radiolarian dataset" (ResNet50, ~86.6% accuracy) | not captured | Radiolarian species | Microscope | Recherche Data Gouv |
| Ichthyoliths (fish-teeth microfossils) | "Datasets for training and validating a deep learning-based system to detect microfossil fish teeth from slide images" (Data in Brief, PMC9945703) | 17,400 tooth images plus 15,036 noise images (one of three sets) | Detection (tooth vs. noise) | Slide microscope | Open (Data in Brief) |
| TPPOL23 | Pollen-YOLO paper, *Quaternary* (MDPI), DOI 10.3390/quat9010006 | 25,796 annotated images | 23 Quaternary fossil pollen taxa | Microscope | Check the paper's data statement (not verified) |
| Lac Bélanger fossil pollen | "Pollen identification through convolutional neural networks: First application on a full fossil pollen sequence", *PLOS ONE* (2024), DOI 10.1371/journal.pone.0302424 | ~196,000 unlabelled fossil pollen images | Application test set | Slide scanner | PLOS ONE (CC BY) |
| Geo Fossils-I | Heriot-Watt; Zenodo 7510741 (2023) | 1,200 images (200 per class) | 6 classes: ammonite, belemnite, coral, crinoid, leaf, trilobite | SYNTHETIC (generated) images | Zenodo |
| Roboflow projects (e.g., "fossil v2", "Fossils Detector") | Roboflow Universe, user-uploaded | small | 3-7 classes (ammonite, trilobite, brachiopod, belemnite, coral, crinoid, plant) | Mixed photos; detection | No paper and no description; quality unknown |

Supporting sources for the table and related papers:
- FID: 415,339 images in 50 clades, collected by web crawling and manually checked. Microfossils (0.95) and vertebrates (0.90) were the most accurate; sponges, bryozoans and trace fossils fell below 0.80. Inception-ResNet-v2 averaged 0.90 accuracy, [Cambridge/Paleobiology](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD); [Dryad](https://datadryad.org/stash/dataset/doi:10.5061/dryad.51c59zwb0); [ADS](https://ui.adsabs.harvard.edu/abs/2023Pbio...49....1L/abstract)
- Wilf et al. 2021: 30,252 images; 4,076 fossil leaves in 48 families; some files have download restrictions, [Penn State Pure](https://pure.psu.edu/en/publications/an-image-dataset-of-cleared-x-rayed-and-fossil-leaves-vetted-to-p/); [Figshare Plus](https://plus.figshare.com/articles/dataset/Image_collection_and_supporting_data_for_An_image_dataset_of_cleared_x-rayed_and_fossil_leaves_vetted_to_plant_family_for_human_and_machine_learning/14980698)
- Endless Forams: 34,640 images, 87.4% validation accuracy. One source says the training set had more than 24,000 images and another says ~27,000, [USGS](https://www.usgs.gov/publications/endless-forams-34000-modern-planktonic-foraminiferal-images-taxonomic-training-and); [White Rose eprint](https://eprints.whiterose.ac.uk/151609/)
- Elder et al. 2018, [PMC6111889](https://pmc.ncbi.nlm.nih.gov/articles/PMC6111889)
- Marchant et al. 2020, [Journal of Micropalaeontology](https://jm.copernicus.org/articles/39/183/2020/)
- Radiolaria, [Zenodo 1475908](https://zenodo.org/record/1475908); [B2FIND ODP 207](https://b2find.eudat.eu/dataset/323c6b15-a337-5ae8-b676-6475ce2a2e2b); automated radiolarian collection and classification system, [PMC7713231](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7713231/)
- Ichthyoliths, [PMC9945703](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9945703/)
- Pollen, [Pollen-YOLO / TPPOL23](https://doi.org/10.3390/quat9010006); [PLOS ONE fossil pollen sequence](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0302424)
- Diatoms (extant freshwater, not fossil): UDE DIATOMS in the Wild 2024, 83,570 images of 611 taxa, *GigaScience*, DOI 10.1093/gigascience/giae087, [PMC11604061](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11604061/)
- Geo Fossils-I (synthetic), [Heriot-Watt](https://researchportal.hw.ac.uk/en/publications/geo-fossils-i-a-synthetic-dataset-of-2d-fossil-images-for-compute/); [Zenodo 7510741](https://zenodo.org/records/7510741)
- Roboflow, [fossil v2](https://universe.roboflow.com/deeplearning-0clt2/fossil-v2); [Fossils Detector](https://universe.roboflow.com/nattapong-wakve/fossils-detector)
- Other fossil ML papers that use their own datasets:
  - Hou et al., "Fossil Image Identification using Deep Learning Ensembles of Data Augmented Multiviews" (arXiv 2302.08062), which uses a fusulinid dataset, [arXiv](https://arxiv.org/abs/2302.08062v3)
  - "Automatic identification and morphological comparison of bivalve and brachiopod fossils based on deep learning", [PeerJ 16200](https://peerj.com/articles/16200)
  - Carbonate microfacies fossil/grain identification (images taken from the literature), [arXiv 2009.11429](https://arxiv.org/pdf/2009.11429)
  - A review that names the shortage of diverse, high-quality image sets as the main bottleneck, [Springer AI Review s10462-024-11080-y](https://link.springer.com/article/10.1007/s10462-024-11080-y)
- Hugging Face: the Serre lab hosts a fossil demo Space (Serrelab/fossil_app), likely tied to the Wilf leaf work, [HF Space](https://www.huggingface.co/spaces/Serrelab/fossil_app/commit/0c61c42c66c113d54475a5e29acc1a0eca55f678)

### Inferences
- Compared with the existing datasets, the MNHN GBIF set is (a) curated by museum staff rather than crawled from the web, (b) labelled with a full Linnaean taxonomy down to species, so it supports hierarchical labels, (c) dominated by macrofossil museum photos, and (d) openly licensed as CC BY 4.0 with a citable DOI. FID is larger but has clade-only labels and unclear image rights.
- Microfossil benchmarks (forams, radiolaria, pollen) differ in image type (microscope) and are therefore complementary rather than competing benchmarks.

### Gaps
- I could not verify these items in this session. The paper should cite them only after checking:
  - Mitra et al. (2019, *Marine Micropaleontology*), planktonic foram CNN
  - Wilf et al. (2016, *PNAS*), "Computer vision cracks the leaf code" (DOI 10.1073/pnas.1524473113)
  - coccolith, conodont, ostracod, trilobite or ammonite datasets with a paper and a public release (none were found)
  - vertebrate fossil tooth datasets beyond the rodent-molar preprint (Section 3)
- No Kaggle fossil dataset backed by a paper was found.
- Exact sizes for the ODP 207 radiolarian set and the Zenodo 1475908 set were not captured.

## 2. Fossil specimen records with images on GBIF and iDigBio; top institutions; access

### Takeaway
GBIF holds 10,263,153 FOSSIL_SPECIMEN occurrences. Of these, 1,375,681 (about 13%) carry at least one StillImage media item. Seven publishers provide about 80% of that image-bearing total: NHM London (362,240), Yale Peabody (319,726 across divisions), MNHN Paris (138,792), Smithsonian NMNH (109,992), CU Boulder UCM (56,743), Naturalis (74,910), and TalTech/Estonia (66,156). The MNHN dataset is therefore the 3rd-largest single fossil image dataset on GBIF and the largest outside the Anglo-American institutions. The legacy iDigBio search API has been retired, and iDigBio data is now served through GBIF.

### Cited Findings
Source for all counts: live GBIF API queries on 2026-11-29 (`https://api.gbif.org/v1/occurrence/search?basisOfRecord=FOSSIL_SPECIMEN&mediaType=StillImage&limit=0&facet=...`).

- **All fossil specimen records on GBIF:** 10,263,153, [GBIF API](https://api.gbif.org/v1/occurrence/search?basisOfRecord=FOSSIL_SPECIMEN&limit=0)
- **Fossil specimen records with images:** 1,375,681, [GBIF API](https://api.gbif.org/v1/occurrence/search?basisOfRecord=FOSSIL_SPECIMEN&mediaType=StillImage&limit=0)
- **Top datasets** (fossil records with images), [GBIF API datasetKey facet](https://api.gbif.org/v1/occurrence/search?basisOfRecord=FOSSIL_SPECIMEN&mediaType=StillImage&limit=0&facet=datasetKey&datasetKey.facetLimit=25); titles and licenses from `api.gbif.org/v1/dataset/{key}`:

  | Dataset (key) | Records | License |
  |---|---|---|
  | Natural History Museum (London) Collection Specimens (7e380070) | 362,240 | CC0 |
  | Invertebrate Paleontology Division, Yale Peabody Museum (854bc2fc) | 281,835 | CC0 |
  | MNHN Paris fossils (b275a4c1) | 138,792 | CC BY 4.0 |
  | NMNH Paleobiology Specimen Records, USNM (c8681cc2) | 109,992 | CC0 |
  | UCM Invertebrate Paleontology, CU Boulder (bec73359) | 56,743 | CC BY 4.0 |
  | Naturalis Paleontology (ea233ece) | 53,210 | CC0 |
  | TalTech fossil collections (8130e5c6) | 42,174 | CC BY 4.0 |
  | University of California Museum of Paleontology (58d0f326) | 36,612 | CC BY 4.0 |
  | Field Museum Geology Fossil Invertebrates (6595e04b) | 26,520 | CC0 |
  | Jackson School Museum of Earth History, UT Austin, Non-vertebrate Paleontology (1f2cfb6f) | 25,868 | CC0 |
  | Tartu University fossil collections (81321482) | 21,836 | CC BY 4.0 |
  | Naturalis Cainozoic Mollusca (a57e6526) | 21,700 | CC0 |
  | Yale Peabody Vertebrate Paleontology (9643f840) | 19,167 | CC0 |
  | Yale Peabody Paleobotany (9642d0e6) | 18,724 | CC0 |
  | Luxembourg MNHNL palaeontology (2814930a) | 17,534 | not recorded |
  | Harvard MCZ (4bfac3ea) | 17,297 | not recorded |

- **By institutionCode:** nhmuk 362,240; ypm 319,726; mnhn 138,792; usnm 109,992; ucm 56,743; TalTech 42,174; fmnh 40,810; ucmp 36,612; mcz 17,297; pri 13,969; ku 8,343; lacm 6,891. Florida Museum ("UF") has only 437 image-bearing fossil records on GBIF, [GBIF API institutionCode facet](https://api.gbif.org/v1/occurrence/search?basisOfRecord=FOSSIL_SPECIMEN&mediaType=StillImage&limit=0&facet=institutionCode)
- **By publishing country:** US 671,207; GB 366,327; FR 138,792; NL 92,443; EE 66,156; LU 17,534; DE 9,263, [GBIF API](https://api.gbif.org/v1/occurrence/search?basisOfRecord=FOSSIL_SPECIMEN&mediaType=StillImage&limit=0&facet=publishingOrg&facet=publishingCountry)
- **Licenses of image-bearing fossil records:** CC0 1,014,415; CC BY 4.0 213,414; CC BY-NC 4.0 147,852, [GBIF API license facet](https://api.gbif.org/v1/occurrence/search?basisOfRecord=FOSSIL_SPECIMEN&mediaType=StillImage&limit=0&facet=license). Note: this is the license of the occurrence record. Each media item carries its own license and rightsHolder, which can be stricter.
- **iDigBio:** calls to `search.idigbio.org/v2/summary/count/...` (run 2026-11-29) return: "The legacy iDigBio API has been retired. Data remains available through https://idigbio.gbif.us and the GBIF API." So separate iDigBio fossil-image statistics could not be retrieved this way. [Source: iDigBio API response](https://search.idigbio.org/v2/summary/count/records/)
- **iDigBio overall:** a 2025 review reports about 150 million specimen records and 66 million media files on iDigBio, with 45.6% of records and 81% of media coming from plants. Fossils are therefore a small share, [PMC review on herbarium AI](https://pmc.ncbi.nlm.nih.gov/articles/PMC13796669/)
- **Florida Museum myFOSSIL:** mirrored on iDigBio and GBIF; an image-metadata spreadsheet for 1,058 specimens is offered, [Florida Museum Fossil Specimens](https://www.floridamuseum.ufl.edu/fossilproject/fossil-specimens/)

### Inferences
- The `mediaType=StillImage` filter only shows that an image link exists. Whether each image can actually be downloaded depends on the publisher's media server: links can break or be rate-limited, and some are thumbnails. The GBIF media cache can serve some images (inference from GBIF's architecture, not verified here).
- Under the CC0 + CC BY + CC BY-NC split, an ML corpus pooling every GBIF fossil image would have mixed licenses. The MNHN set alone has a single, uniform CC BY 4.0 license.
- With NHM London (CC0) and Yale Peabody (CC0), the MNHN set could form part of a combined multi-museum benchmark of more than 800k specimens.

### Gaps
- A fresh fossil-plus-image count specific to iDigBio is not available because the legacy API has been retired. The idigbio.gbif.us portal was not queried.
- The share of media URLs that actually resolve to images was not measured for any institution.

## 3. Have GBIF/iDigBio museum fossil photos been used at scale for ML? Has the MNHN fossil collection been used?

### Takeaway
I found no paper that trains a classifier on GBIF/iDigBio museum fossil photographs at the scale of 10^5 images. Existing uses are small or taxon-specific, such as fusulinids partly from iDigBio, or bivalve images mixing GBIF, iDigBio and dealer images. I also found no ML paper using the MNHN fossil collection's GBIF images. The only MNHN-affiliated fossil deep-learning work found uses rodent molars (a separate morphometric image set). This supports a novelty claim, with the caveat that the search was not exhaustive.

### Cited Findings
- Fusulinid transfer learning (MobileNet V2, Inception V3) on labelled images from the Sam Noble Museum (Univ. Oklahoma) and the iDigBio portal, [The Sedimentary Record](https://thesedimentaryrecord.scholasticahq.com/article/31354.pdf)
- Bivalve phylogeny via deep learning: images from GBIF, iDigBio, museums and shell dealers, including fossils, labelled at family level for fossil taxa, [bioRxiv 2021.04.08.438943](https://www.biorxiv.org/content/10.1101/2021.04.08.438943v1.full)
- A reusable deep-learning pipeline for iDigBio specimen images (applied to herbarium sheets, not fossils), [ResearchGate](https://www.researchgate.net/publication/326168240_A_Pipeline_for_Deep_Learning_with_Specimen_Images_in_iDigBio_-_Applying_and_Generalizing_an_Examination_of_Mercury_Use_in_Preparing_Herbarium_Specimens)
- Applications of deep CNNs to digitized natural history collections (general, not fossils), [PMC5680669](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5680669/)
- Miele, V., Dussert, G., Cucchi, T., Renaud, S. (2020 preprint). "Deep learning for species identification of modern and fossil rodent molars." bioRxiv 10.1101/2020.08.20.259176 (MNHN-affiliated authors; not GBIF images), [bioRxiv](https://biorxiv.org/content/10.1101/2020.08.20.259176v1.full.pdf)
- Naturalis reports AI-assisted fossil identification, an institutional project, [Naturalis](https://www.naturalis.nl/en/node/20946)
- FID was explicitly built by web crawling, not from GBIF/iDigBio, [ADS](https://ui.adsabs.harvard.edu/abs/2023Pbio...49....1L/abstract)

### Inferences
- The claim that this is the first large-scale ML benchmark built directly from a single museum's GBIF fossil image dataset appears defensible, but it should be worded carefully, for example: "to our knowledge".

### Gaps
- A systematic search of Google Scholar for the dataset DOI (10.15468/...) and GBIF's literature tracker was not done. GBIF tracks citing papers per dataset on the dataset page, and the "Citations" tab of dataset b275a4c1 should be checked to confirm no prior ML use.

## 4. Biodiversity-wide image datasets: do they include fossils or museum specimens?

### Takeaway
The large biodiversity foundation-model datasets focus on extant organisms. TreeOfLife-200M includes museum specimen images (about 39.7M herbarium sheets plus zoological specimens from GBIF), but no documentation mentions fossils. BioTrove/Arboretum is iNaturalist-only, and the Herbarium FGVC datasets are vascular plant sheets. Fossils are effectively out of distribution for BioCLIP-type models, which makes an MNHN fossil benchmark a useful out-of-domain test.

### Cited Findings
- TreeOfLife-200M: ~214M images of 952,257 taxa. Its highlighted categories are museum specimens, camera traps and citizen science, including "Museum Specimen: Plant" with 39.7M images. Fossils are not mentioned. The dataset trains BioCLIP 2 (NeurIPS 2025), [HF dataset card](https://huggingface.co/datasets/imageomics/TreeOfLife-200M/blob/refs%2Fpr%2F9/README.md); [BioCLIP 2 arXiv 2505.23883](https://arxiv.org/abs/2505.23883v2); [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/94da80cbfe870c1db958c88a8a27018c-Abstract-Conference.html)
- BioTrove (Yang et al., NeurIPS 2024 Datasets & Benchmarks), formerly Arboretum: 161.9M research-grade iNaturalist images of 372,966 species (v1 Arboretum: 134.6M images of ~326.9K species); BioTrove-Train is ~40M images, [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/b92854f80ba4feefb973959b259dbc2c-Abstract.html); [arXiv 2406.17720](https://arxiv.org/abs/2406.17720)
- Herbarium 2022 (FGVC9): 1.05M images of 15,501 North American vascular plants (FGVC9 page says 15,500); 7-100 images per taxon; ran on Kaggle in 2022, [FGVC9](https://sites.google.com/view/fgvc9/competitions/herbariumchallenge2022); [PapersWithCode](https://physics.paperswithcode.com/dataset/herbarium-2022)
- Herbarium 2021 Half-Earth challenge dataset, [PMC8846375](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8846375/)

### Inferences
- Because no fossil content was found in TreeOfLife/BioTrove/iNat, evaluating BioCLIP / BioCLIP 2 zero-shot on MNHN fossils would be a new out-of-domain experiment.

### Gaps
- TreeOfLife-10M (BioCLIP; Stevens et al., CVPR 2024; sources iNat21, EOL, BIOSCAN-1M) was not re-verified in this session. EOL pages can include fossil images, so a small fossil fraction cannot be ruled out without querying its catalog.
- Herbarium 2019/2020/2021 sizes were not re-verified here.
- Whether TreeOfLife-200M's GBIF pull excluded basisOfRecord=FOSSIL_SPECIMEN was not confirmed. Its catalog.parquet or the TreeOfLife-toolbox filtering code should be checked, [TreeOfLife data page](https://imageomics.github.io/bioclip-ecosystem/pages/data.html)
