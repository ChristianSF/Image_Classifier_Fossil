# Estudos de deep learning / machine learning para classificação de imagens de fósseis (2015-2026)

Notas para a revisão de literatura do artigo de mestrado (classificação de fotos de espécimes fósseis do MNHN Paris via GBIF em nível de filo, Arthropoda, Bryozoa, Mollusca, e de classe dentro de Mollusca; comparação CNN do zero vs. transfer learning vs. embeddings de foundation models vs. VLMs com metadados textuais).

Convenção: "[verificado]" = artigo encontrado e lido (texto completo ou página/abstract do editor) nesta pesquisa. "[secundário]" = conhecido apenas por citação em revisão verificada (Yu et al. 2024) ou snippet de busca; conferir antes de citar. Referências com DOI completo ao final de cada item quando disponível.

---

## 1. Macrofósseis: quais trabalhos, métodos, dados e acurácias? Existe classificação em rank alto (filo/classe) com fotos de coleções?

### Takeaway
O trabalho mais próximo do projeto é Liu et al. (2023, *Paleobiology*, não *Earth-Science Reviews*): Fossil Image Dataset (FID) com 415.339 imagens coletadas por web crawler em 50 "clados" de ranks heterogêneos (de classe a grupos informais), Inception-ResNet-v2 com transfer learning, acurácia top-1 de 0,90, com briozoários entre os piores grupos (recall 0,63). Os demais estudos de macrofósseis são de rank baixo (gênero/espécie) em um único grupo (graptólitos, bivalves/braquiópodes, fusulinídeos, dentes, pegadas). Não encontrei nenhum trabalho que classifique fotos de coleção de museu (MNHN ou outro) em nível de filo/classe com splits por espécime, isso é uma lacuna que o projeto pode ocupar.

### Cited Findings

**Liu, X., Jiang, S., Wu, R., Shu, W., Hou, J., Sun, Y., Sun, J., Chu, D., Wu, Y., Song, H. (2023). Automatic taxonomic identification based on the Fossil Image Dataset (>415,000 images) and deep convolutional neural networks. *Paleobiology* 49(1): 1-22. https://doi.org/10.1017/pab.2022.14 [verificado, PDF completo]**
- Dados: 415.339 imagens, 50 clados, coletados da internet por web crawlers (Google/Bing etc.), checagem manual de rótulos e recorte manual de fundo; conodontes, foraminíferos e icnofósseis suplementados com pranchas da literatura. Lista de URLs no Zenodo (https://doi.org/10.5281/zenodo.6333970); código/dados em github.com/XiaokangLiuCUG/Fossil_Image_Dataset, [Liu et al. 2023](https://doi.org/10.1017/pab.2022.14)
- Os 50 "clados" misturam ranks: invertebrados (ammonoides, belemnites, bivalves, blastoides, braquiópodes, briozoários, quelicerados, corais, crinoides, crustáceos, equinoides, gastrópodes, graptólitos, insetos, miriápodes, nautiloides, ofiuroides, esponjas, estrelas-do-mar, estromatólitos, trilobitas), vertebrados (incl. "bone fragments", "mammalian teeth", "shark teeth", terópodes...), plantas (angiospermas, gimnospermas, madeira petrificada, pteridófitas), microfósseis (conodontes, foraminíferos, ostracodes, radiolários, esporos/pólen) e icnofósseis, [Liu et al. 2023](https://doi.org/10.1017/pab.2022.14)
- Modelos: Inception-v4, Inception-ResNet-v2, PNASNet-5-large (pré-treinados em ImageNet). Melhor: Inception-ResNet-v2 com top-1 = 0,90 e top-3 = 0,97 no teste; recall/precisão/F1 macro (não ponderados) ~0,88/0,89/0,88, [Liu et al. 2023](https://doi.org/10.1017/pab.2022.14)
- Do zero vs. pré-treinado: "transfer learning outperforms random parameter initialization"; congelar a metade rasa da rede e ajustar só a metade profunda foi ~7% melhor que fine-tuning de todas as camadas (o fine-tuning completo sobreajustou), [Liu et al. 2023](https://doi.org/10.1017/pab.2022.14)
- Por clado: maior recall em conodontes (0,99), radiolários (0,97), dentes de tubarão (0,96), trilobitas (0,96), esporos/pólen (0,96); piores: fragmentos de osso (0,80), icnofósseis (0,78), agnatos (0,77), **briozoários (0,63)** e esponjas (0,52). Microfósseis vão bem porque vêm de pranchas de publicação com pouco fundo/ruído; briozoários/esponjas sofrem com preservação ruim, poucas amostras e alta variação morfológica intra-classe, [Liu et al. 2023](https://doi.org/10.1017/pab.2022.14)
- Avaliação: split aleatório em treino/validação/teste (sem menção a split por espécime ou deduplicação de imagens da web). Desbalanceamento: testaram undersampling das classes majoritárias (piorou) e oversampling aleatório (apenas para cobras, até 1.200 imagens; "efetivo até certo ponto"). Com FID reduzido (1.200 imagens/classe) a acurácia caiu para 0,83; correlação 0,73 entre volume de treino e acurácia por classe, [Liu et al. 2023](https://doi.org/10.1017/pab.2022.14)
- Interpretabilidade: Grad-CAM e t-SNE; mapas destacam umbílico/costelas/volta interna em amonoides e diferenças bivalve vs. braquiópode. Limitação reconhecida: imagens coloridas não mostram caracteres diagnósticos internos (suturas de cefalópodes, estruturas internas de braquiópodes, parede de foraminíferos). Modelo público em www.ai-fossil.com, [Liu et al. 2023](https://doi.org/10.1017/pab.2022.14)

**Sun, J., Liu, X., Huang, Y., Wang, F., Sun, Y., Chen, J., Chu, D., Song, H. (2023). Automatic identification and morphological comparison of bivalve and brachiopod fossils based on deep learning. *PeerJ* 11: e16200. https://doi.org/10.7717/peerj.16200 [verificado via página PeerJ/PMC/snippets]**
- 16.596 imagens rotuladas de bivalves e braquiópodes, 870 gêneros e 2.033 espécies; melhor modelo EfficientNetV2-S: ~80% em 22 gêneros e ~64% em 343 espécies; escalas taxonômicas mais amplas (Scale D/E) entre 51% e 59%, [PeerJ](https://peerj.com/articles/16200/); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10576495/)
- Um revisor apontou que a alegação ">80%" na discussão pode ser seletiva frente ao abstract, [PeerJ review history](https://peerj.com/articles/16200/reviews/)

**Niu, Z., Jia, S., Xu, H. (2024). Automated graptolite identification at high taxonomic resolution using residual networks. *iScience* 27(1): 108549. https://doi.org/10.1016/j.isci.2023.108549 [verificado, PMC]**
- 1.565 espécimes de 154 seções na China (acervo NIGPAS), 113 espécies/subespécies, 41 gêneros, 16 famílias; ~34.620 imagens válidas (o texto também cita 37.588, inconsistência interna); fotos com câmera Nikon D800E e microscópio Leica, máscaras por pixel, [Niu et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10783601/)
- 12 modelos comparados (VGG16_bn, ResNet50, Inception-v3, SE-ResNet50, ViT-Base, EfficientNet-b5, Swin Transformer, modelos fine-grained B-CNN/NTS/DFL/PC/MC-loss); escolhido SE-ResNet50. Validação cruzada 3-fold com **separação por espécime** (todas as imagens de um espécime fora do treino). CV: 81,8% gênero / 70,5% espécie; teste "golden standard" (100 imagens, 35 espécies): 86% gênero / 81% espécie vs. 21 taxonomistas humanos com 59,5% / 45,2%, [Niu et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10783601/)
- Limitações declaradas: dados de uma só região, espécimes fragmentados, desbalanceamento por espécies raras, teste pequeno. Versão preprint "AI-based graptolite identification improves shale gas exploration" no bioRxiv, [bioRxiv](https://www.biorxiv.org/content/10.1101/2022.01.17.476477v1.full)

**Hou, C., Lin, X., Huang, H., Xu, S., Fan, J., Shi, Y., Lv, H. (2023). Fossil image identification using deep learning ensembles of data augmented multiviews. *Methods in Ecology and Evolution* 14: 3020-3034. arXiv:2302.08062 [verificado, arXiv]**
- Fusulinídeos (foraminíferos grandes do Paleozoico), 2.400 imagens ("maior dataset de fusulinídeos"); ensemble de três vistas (Original, Gray, Skeleton - OGS) com soft voting; supera modelos de vista única e a vantagem cresce quando há menos dados de treino; motivação explícita: escassez de imagens rotuladas e anotação especialista cara/inconsistente, [arXiv 2302.08062](https://arxiv.org/abs/2302.08062)
- Yu et al. (2024) descrevem o dataset base (Huang et al. 2023) como 16 gêneros x 150 imagens, [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)

**Outros macrofósseis**
- Lallensack et al. (2022): VGG-16 discrimina pegadas de ornitísquios vs. terópodes em >1.000 silhuetas; superou especialistas humanos no teste, mas com viés amostral e perda de informação 3D->2D [secundário], [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Wills et al. (2023): 1.702 dentes de terópodes, vários métodos de ML; dentes isolados permitem classificação até família [secundário], [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- da Conceição et al. (2023) PaleoWood: 62 gêneros de lenhos de gimnospermas paleozoicas, 16 caracteres, LR/LDA/k-NN (não é imagem/DL) [secundário], [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- "Fossil brachiopod identification using a new deep convolutional neural network", *Gondwana Research* (2021), título e periódico encontrados; autores/métricas não verificados, [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1342937X21002665)
- "Construction of GAN-RES and Its Application to Small Sample Fusulinid Fossil Recognition", usa GAN para aumentar dados em poucos exemplos; autores/ano não verificados, [PMC12318636](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12318636/)
- "Machine Learning Classification of Fossilized *Pectinodon bakkeri* Teeth Images" (c. 2025), apenas registro no ResearchGate; não verificado, [ResearchGate](https://www.researchgate.net/publication/391960870_Machine_Learning_Classification_of_Fossilized_Pectinodon_bakkeri_Teeth_Images_Insights_into_Troodontid_Theropod_Dinosaur_Morphology)
- Lâminas delgadas de carbonatos (microfácies): Inception-ResNet-v2 com transfer learning, 95% top-1 / 99% top-3; transfer learning permite DCNNs complexas em datasets relativamente pequenos, [arXiv 2009.11429](https://arxiv.org/pdf/2009.11429) (autoria provavelmente Koeshidayatullah et al. 2020, citado assim por Liu et al. 2023, conferir)
- Liu & Song (2020): 30.815 imagens de lâminas delgadas, 18 grupos fósseis + 4 minerais/estruturas, pré-treino ImageNet, >90% [secundário], [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- "Hierarchical multi-label taxonomic classification of carbonate skeletal grains with deep learning", *Sedimentary Geology* (2022/23), relevante para classificação hierárquica (rank alto -> baixo); detalhes não verificados, [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0037073822002196)

### Inferences
- O projeto (MNHN/GBIF, filo + classe de Mollusca) se diferencia de Liu et al. (2023) por: (i) fotos padronizadas de coleção com proveniência rastreável (vs. imagens da web com possíveis duplicatas e vazamento treino/teste); (ii) rótulos em ranks Linnaeanos consistentes (filo/classe) em vez de "clados" de ranks mistos; (iii) possibilidade de split por espécime/ocorrência. Briozoários foram a 2a pior classe em Liu et al., previsão útil de dificuldade para a classe Bryozoa.
- Split por espécime é praticado em Niu et al. (2024), mas não em Liu et al. (2023): mostra que a prática existe mas não é padrão.

### Gaps
- Não encontrei nenhum estudo de DL com imagens das coleções do MNHN (nem de outro museu via GBIF) para classificação de fósseis.
- Não encontrei trabalhos específicos de DL para amonites, trilobitas isolados ou folhas fósseis com fonte primária verificada nesta pesquisa (aparecem apenas como classes do FID).

---

## 2. Microfósseis e pólen/esporos fósseis

### Takeaway
Microfósseis concentram a maior parte dos trabalhos e os datasets abertos (Endless Forams). Acurácias típicas de 80-92% em nível de espécie com 6-35 classes, quase sempre com CNNs pré-treinadas na ImageNet (VGG-16, ResNet, Inception). Pólen fóssil: Romero et al. (2020, PNAS) treinam em pólen moderno e aplicam a fósseis (83-90%).

### Cited Findings

**Foraminíferos**
- **Hsiang, A. Y., Brombacher, A., Rillo, M. C., Mleneck-Vautravers, M. J., Conn, S., Lordsmith, S., Jentzen, A., Henehan, M. J., Metcalfe, B., Fenton, I. S., Wade, B. S., Fox, L., Meilland, J., Davis, C. V., Baranowski, U., Groeneveld, J., Edgar, K. M., Movellan, A., Aze, T., Dowsett, H. J., Miller, C. G., Rios, N., Hull, P. M. (2019). Endless Forams: >34,000 modern planktonic foraminiferal images for taxonomic training and automated species recognition using convolutional neural networks. *Paleoceanography and Paleoclimatology* 34: 1157-1177. https://doi.org/10.1029/2019PA003612** [verificado via repositórios; lista de autores conforme meu conhecimento, conferir]: 34.640 imagens identificadas em nível de espécie por especialistas, 35 espécies; melhor CNN acerta 87,4% (top-1) na validação; VGG-16 (a mais rasa) superou Inception-v3 e DenseNet-121, [USGS](https://www.usgs.gov/publications/endless-forams-34000-modern-planktonic-foraminiferal-images-taxonomic-training-and); [Southampton PDF](https://eprints.soton.ac.uk/433625/1/Hsiang_et_al_2019_Paleoceanography_and_Paleoclimatology.pdf); [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- **Mitra, R., Marchitto, T. M., Ge, Q., Zhong, B., Kanakiya, B., Cook, M. S., Fehrenbacher, J. S., Ortiz, J. D., Tripati, A., Lobaton, E. (2019). Automated species-level identification of planktic foraminifera using convolutional neural networks, with comparison to human performance. *Marine Micropaleontology* 147: 16-24. https://doi.org/10.1016/j.marmicro.2019.01.005** [verificado título/DOI; autores conforme meu conhecimento]: 6 espécies; ~80% (comunicado NC State) / 87% validação (citado por artigo de 2026); especialistas ~63%, novatos 53%, [OSTI](https://www.osti.gov/pages/biblio/1611377-automated-species-level-identification-planktic-foraminifera-using-convolutional-neural-networks-comparison-human-performance); [NCSU news](https://news.ncsu.edu/2019/02/artificial-intelligence-can-identify-microscopic-marine-organisms/). Yu et al. notam que Zhong et al. (2017) e Mitra et al. (2019) se veem como "provas de conceito", [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- **Marchant, R., Tetard, M., Pratiwi, A., Adebayo, M., de Garidel-Thoron, T. (2020). Automated analysis of foraminifera fossil records by image classification using a convolutional neural network. *Journal of Micropalaeontology* 39(2): 183-202. https://doi.org/10.5194/jm-39-183-2020** [verificado; autores conforme meu conhecimento]: CNNs próprias (Base-Cyclic, ResNet-Cyclic); ~90% no Endless Forams; contagens automáticas em testemunhos sedimentares concordam com contagem manual, [JM](https://jm.copernicus.org/articles/39/183/2020/)
- Karaderi et al. (2021), deep metric learning no Endless Forams, 92% (melhor que benchmarks anteriores), [ResearchGate](https://www.researchgate.net/publication/357171650_Visual_Microfossil_Identificationvia_Deep_Metric_Learning); [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Zhong et al. (2017): primeiro uso de redes clássicas pré-treinadas (ResNet-50, VGG-16, Inception-v3) em foraminíferos [secundário], [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- ForamViT-GAN (2023), ViT + GAN para imagens micropaleontológicas, [arXiv 2304.04291](https://arxiv.org/pdf/2304.04291); ForamDeepSlice (2025), espécies de foraminíferos a partir de fatias 2D de micro-CT, [arXiv 2512.00912](https://arxiv.org/pdf/2512.00912) [apenas encontrados; métricas não verificadas]

**Radiolários, conodontes, outros**
- Keçeli et al. (2017, 2018): radiolários; 2018 comparou CNN do zero vs. VGG-16 pré-treinado, o pré-treinado foi muito melhor, mas não se separa efeito de profundidade vs. pré-treino [secundário], [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- "Innovative microfossil (radiolarian) analysis using a system for automated image collection and AI-based classification of species", *Scientific Reports* (2020), sistema de aquisição + classificação automáticas, [Nature Sci Rep](https://www.nature.com/articles/s41598-020-77812-6) (autores não conferidos)
- Carlsson et al. (2023): CNN em radiolários com alta acurácia [secundário, não localizado], [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Conodontes: Duan (2023), gênero *Hindeodus*, Bilinear-VGG16/ResNet, CBAM-ResNet50, SE-ResNet50 [secundário, via survey Yaqoob et al.], [Yaqoob et al. 2025](https://link.springer.com/article/10.1007/s10462-024-11080-y)
- Cocólitos: SYRACO (Dollfus & Beaufort 1996) é o primeiro uso de redes neurais em paleontologia; SYRACO2 atingiu 86% vs. 49% do SYRACO1 [secundário], [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Xu et al. (2020): SIFT + K-means + SVM superou CNNs clássicas em microfósseis com imagens de rocha abiótica e poucos dados [secundário], [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)

**Pólen/esporos fósseis**
- **Romero, I. C., Kong, S., Fowlkes, C. C., Jaramillo, C., Urban, M. A., Oboh-Ikuenobe, F., D'Apolito, C., Punyasena, S. W. (2020). Improving the taxonomy of fossil pollen using convolutional neural networks and superresolution microscopy. *PNAS* 117(45): 28496-28505. https://doi.org/10.1073/pnas.2007324117** [verificado]: três CNNs, 83-90% em gêneros atuais; treina em táxons modernos e aplica a fósseis distorcidos; CNN propõe 1-2 classificações por fóssil vs. até 5 por NMDS, [PNAS](https://www.pnas.org/doi/10.1073/pnas.2007324117)
- Adaïmé, Kong & Punyasena (2023, bioRxiv): features profundas para posicionamento filogenético de morfotipos extintos de pólen, [bioRxiv](https://www.biorxiv.org/content/10.1101/2023.07.09.545296v2)
- Poaceae fóssil (2024 bioRxiv): CNN semi-supervisionada com 60 espécies de gramíneas + pólen fóssil não rotulado, [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.09.23.612957v2.full); publicação posterior em PNAS: "Deep learning of fossil pollen morphology reveals 25,000 y of ecological change in eastern African grasslands", [PNAS](https://www.pnas.org/doi/10.1073/pnas.2607372123) (conteúdo não lido)
- Kong et al. (2016) sparse coding + SVM, 3 espécies, 86,13%; Bourel et al. (2020) CNN + árvores de decisão, 1.698 grãos (97 fósseis) de 3 famílias [secundário], [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)

### Inferences
- A estratégia "treinar no moderno/limpo, aplicar no fóssil" (Romero et al. 2020) e o uso de imagens de pranchas (Liu et al. 2023) indicam que a qualidade/padronização da imagem é um fator de primeira ordem, argumento a favor das fotos padronizadas do MNHN.

### Gaps
- MiSo, Forabot: não encontrei fonte primária nesta pesquisa (não verificados, não citar sem checar).
- Ostracodes: apenas como classe em datasets mais amplos; não verifiquei estudo dedicado. Diatomáceas fósseis: não pesquisado com sucesso.

---

## 3. Transfer learning, self-supervised e foundation models (DINOv2, CLIP, BioCLIP, ViT) aplicados a fósseis

### Takeaway
Transfer learning da ImageNet é praticamente o padrão desde 2017 e, quando comparado, supera o treino do zero (Liu et al. 2023; Keçeli et al. 2018). O único trabalho encontrado que usa foundation model auto-supervisionado em fósseis é um preprint de nov/2025 com DINOv3 congelado + classificador linear. Não encontrei nenhum estudo publicado com CLIP, BioCLIP ou VLMs fine-tuned em fósseis, lacuna direta para o projeto.

### Cited Findings
- Liu et al. (2023): ImageNet transfer learning > inicialização aleatória; congelar metade das camadas foi ~7% melhor que fine-tuning total, [Liu et al. 2023](https://doi.org/10.1017/pab.2022.14)
- Keçeli et al. (2018): VGG-16 pré-treinado muito melhor que CNN do zero em radiolários (confundindo profundidade e pré-treino) [secundário], [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Niu et al. (2024): ViT-Base, Swin Transformer e EfficientNet-b5 testados em graptólitos, mas SE-ResNet50 escolhido, [Niu et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10783601/)
- Yu et al. (2024): modelos de novo em paleontologia raramente passam de 5 camadas, "provavelmente um gap de 10 anos" no design de modelos, [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- **"Complexity Begets Simplicity: Self-Supervised Learning for Palaeontological Images with Few or No Labels" (bioRxiv, 13/11/2025). https://doi.org/10.1101/2025.11.13.688022** [preprint, não revisado; autores não confirmados, página bloqueada (403)]: DINOv3 congelado + classificador linear, com menos dados, atinge resultados comparáveis aos benchmarks de CNN em pegadas fósseis, pólen, radiolários, foraminíferos e um conjunto diverso de imagens fósseis; features também usadas para few-shot, clustering não supervisionado e quantificação de disparidade, [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.11.13.688022v1); [Sciety](https://sciety.org/articles/activity/10.1101/2025.11.13.688022)
- Contexto fora de fósseis: BioCLIP 2 supera CLIP, SigLIP, DINOv2 e BioCLIP em benchmarks biológicos, [arXiv 2505.23883](https://arxiv.org/abs/2505.23883); BioCLIP original, [CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Stevens_BioCLIP_A_Vision_Foundation_Model_for_the_Tree_of_Life_CVPR_2024_paper.pdf); DINOv3, [arXiv 2508.10104](https://arxiv.org/abs/2508.10104)
- Yu et al. (2024) citam modelos visão-linguagem apenas como perspectiva; processamento de texto é tarefa "intocada" na paleontologia, [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)

### Inferences
- A comparação CNN do zero vs. EfficientNet/ConvNeXt vs. DINOv2/CLIP/BioCLIP vs. VLM com metadados em fotos de museu parece inédita para fósseis. O preprint DINOv3 é o comparador mais próximo e deve ser citado como evidência de que features auto-supervisionadas congeladas competem com CNNs.
- BioCLIP é treinado majoritariamente em organismos atuais; seu desempenho em fósseis (cor/textura de rocha, preservação) é uma hipótese aberta testável.

### Gaps
- Nenhum estudo verificado usando CLIP, BioCLIP, DINOv2 ou VLMs (ex.: LLaVA, Qwen-VL) em fósseis; nenhum uso de metadados textuais (localidade, estratigrafia) junto com imagem.

---

## 4. Revisões/surveys sobre IA em paleontologia e problemas em aberto

### Takeaway
Duas revisões principais: Yu et al. (2024, *Earth-Science Reviews*) e Yaqoob et al. (2025, *Artificial Intelligence Review*). Problemas em aberto: datasets pequenos e enviesados, poucos estudos de macrofósseis, modelos defasados, ausência de benchmarks, desbalanceamento, interpretabilidade, perda de informação 3D->2D.

### Cited Findings
- **Yu, C., Qin, F., Watanabe, A., Yao, W., Li, Y., Qin, Z., Liu, Y., Wang, H., Jiangzuo, Q., Hsiang, A. Y., Ma, C., Rayfield, E., Benton, M. J., Xu, X. (2024). Artificial intelligence in paleontology. *Earth-Science Reviews* 252: 104765. https://doi.org/10.1016/j.earscirev.2024.104765** [verificado, PDF completo]: revisa >70 estudos desde os anos 1980, [PDF](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf); preprint [bioRxiv 2023.08.07.552217](https://www.biorxiv.org/content/10.1101/2023.08.07.552217v1.full)
  - ~2/3 das tarefas são classificação multiclasse; ~80% dos estudos usam imagens; CNN é o único modelo em mais da metade dos estudos, [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
  - Macrofósseis: "apenas poucos exemplos" de classificação, por incompletude, deformação, necessidade de caracteres diagnósticos e alto volume de dados (3D); muitos trabalhos usam CT ou lâminas, pouco relacionados à morfologia externa, [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
  - Escala: alguns datasets chegam a 10^4-10^5 imagens, mas muitos estudos recentes ainda usam <10^3; datasets fósseis são 2-3 ordens de grandeza menores que ImageNet; atraso de ~20 anos em escala, [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
  - Dados de crawling/crowdsourcing podem introduzir viés enganoso; crowdsourcing é limitado porque exige conhecimento especializado, [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
  - CNNs exigem dados grandes e balanceados e têm interpretabilidade frágil; dados paleontológicos são esparsos e fragmentários, então métodos mais simples podem vencer; muitos modelos são "proof-of-concept", [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
  - Falta de benchmarks claros para avaliar coleta de dados e desempenho das técnicas (abstract), [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- **Yaqoob, M., Ishaq, M., Ansari, M. Y., Qaiser, Y., Hussain, R., Rabbani, H. S., Garwood, R. J., Seers, T. D. (2025). Advancing paleontology: a survey on deep learning methodologies in fossil image analysis. *Artificial Intelligence Review* 58(3): 83. https://doi.org/10.1007/s10462-024-11080-y** [verificado metadados; texto completo não lido, redirecionamento de login]: survey de DL em imagens fósseis; afirma que a aplicação mais difundida de DL em micropaleontologia é classificação de foraminíferos, [HBKU](https://elmi.hbku.edu.qa/en/publications/advancing-paleontology-a-survey-on-deep-learning-methodologies-in/); [Springer](https://link.springer.com/article/10.1007/s10462-024-11080-y)
- Liu, ... (2025?) "Artificial Intelligence in Paleobotany and Palynology", *Geological Journal*, https://doi.org/10.1002/gj.70007 [encontrado, não lido], [Wiley](https://onlinelibrary.wiley.com/doi/abs/10.1002/gj.70007)

### Inferences
- As revisões convergem: macrofósseis em fotos externas são sub-representados; o projeto contribui exatamente aí, com dados de museu e modelos modernos (foundation models), respondendo ao "gap de 10 anos" em modelos apontado por Yu et al.

### Gaps
- Não li o texto completo de Yaqoob et al. (tabelas de métricas não extraídas).

---

## 5. Acurácias típicas, número de classes e práticas de avaliação

### Takeaway
Acurácias reportadas: 80-92% (espécie, 6-35 classes de foraminíferos), 90% (50 clados heterogêneos), 81-86% (graptólitos espécie/gênero), 64-80% (bivalves/braquiópodes espécie/gênero). Split aleatório por imagem predomina; split por espécime é raro (Niu et al. 2024). Desbalanceamento tratado com oversampling e métricas macro; muitos estudos não reportam.

### Cited Findings
| Estudo | Grupo | Classes / rank | Nº imagens | Melhor modelo | Métrica |
|---|---|---|---|---|---|
| Liu et al. 2023 | 50 clados (todos) | 50, ranks mistos | 415.339 | Inception-ResNet-v2 (ImageNet) | top-1 0,90; top-3 0,97; F1 macro 0,88 |
| Sun et al. 2023 | Bivalves + braquiópodes | 22 gêneros / 343 espécies | 16.596 | EfficientNetV2-S | ~80% / ~64% |
| Niu et al. 2024 | Graptólitos | 41 gêneros / 113 espécies | ~34.620 | SE-ResNet50 | CV 81,8% / 70,5%; teste 86% / 81% |
| Hsiang et al. 2019 | Foraminíferos planctônicos | 35 espécies | 34.640 | VGG-16 (ImageNet) | 87,4% |
| Marchant et al. 2020 | Foraminíferos | Endless Forams | 34.640 | Base-Cyclic/ResNet-Cyclic | ~90% |
| Karaderi et al. 2021 | Foraminíferos | Endless Forams | - | deep metric learning | 92% |
| Mitra et al. 2019 | Foraminíferos planctônicos | 6 espécies | - | CNN | ~80-87% (humanos 63%) |
| Romero et al. 2020 | Pólen | gêneros | - | 3 CNNs | 83-90% |
| Hou et al. 2023 | Fusulinídeos | 16 gêneros | 2.400 | ensemble OGS | sem número no abstract |

Fontes: [Liu et al. 2023](https://doi.org/10.1017/pab.2022.14); [Sun et al. 2023](https://peerj.com/articles/16200/); [Niu et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10783601/); [USGS/Hsiang](https://www.usgs.gov/publications/endless-forams-34000-modern-planktonic-foraminiferal-images-taxonomic-training-and); [Marchant et al. 2020](https://jm.copernicus.org/articles/39/183/2020/); [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf); [OSTI/Mitra](https://www.osti.gov/pages/biblio/1611377-automated-species-level-identification-planktic-foraminifera-using-convolutional-neural-networks-comparison-human-performance); [Romero et al. 2020](https://www.pnas.org/doi/10.1073/pnas.2007324117); [arXiv/Hou](https://arxiv.org/abs/2302.08062)

- Split por espécime documentado em Niu et al. (2024) (todas as imagens de um espécime fora do treino na validação), [Niu et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10783601/)
- Split aleatório em Liu et al. (2023), com dados da web (sem menção a deduplicação), [Liu et al. 2023](https://doi.org/10.1017/pab.2022.14)
- Desbalanceamento: undersampling piorou, oversampling ajudou parcialmente; métricas macro reportadas (Liu et al. 2023), [Liu et al. 2023](https://doi.org/10.1017/pab.2022.14)
- Overfitting em datasets minúsculos: 97,1% com perceptron em ~200 imagens (Marmo et al. 2006) considerado provável overfitting por Yu et al., [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Comparação com especialistas humanos é prática recorrente (Mitra 2019; Niu 2024; Lallensack 2022), fontes acima.

### Inferences
- Para o projeto: reportar acurácia balanceada/F1 macro (Bryozoa provavelmente minoritário), split por ocorrência/espécime GBIF (várias fotos por espécime), e checar duplicatas, práticas que superam a maioria da literatura.
- Classes em rank alto (filo) tendem a ser mais fáceis que espécie, mas Liu et al. mostram que alta variação intra-classe (ex.: icnofósseis, briozoários) reduz acurácia mesmo em ranks altos.

### Gaps
- Poucos trabalhos reportam intervalos de confiança ou múltiplas sementes; não consegui quantificar a fração de estudos com split por espécime.
