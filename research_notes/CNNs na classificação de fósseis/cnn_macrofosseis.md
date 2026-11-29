# CNNs na classificação e identificação de imagens de macrofósseis (2015-2026)

Notas de pesquisa complementares à revisão anterior (que já cobria Liu et al. 2023 Paleobiology/FID, Sun et al. 2023 PeerJ, Niu et al. 2024 iScience e Hou et al. 2023 MEE). Convenção de etiquetas: [verificado] = página primária (artigo, resumo oficial, PMC ou arXiv) consultada nesta sessão; [verificado parcialmente] = metadados confirmados, mas detalhes metodológicos vindos de citação secundária ou de resumo; [a verificar] = só fonte secundária ou snippet de busca. Campos marcados "n.i." não foram encontrados na fonte consultada (não significa que o artigo não os informe).

## Invertebrados: ammonites/cefalópodes, trilobitas, braquiópodes, bivalves, gastrópodes, briozoários, corais, equinodermos, esponjas, graptólitos, fusulinídeos

### Takeaway
Fora dos quatro trabalhos já cobertos, a literatura de CNN dedicada a grupos individuais de macroinvertebrados é muito escassa: o único artigo revisado por pares encontrado com foco em um grupo isolado é Wang et al. (Gondwana Research, 2022; online 2021) sobre braquiópodes com poucas centenas de imagens. Para amonites, trilobitas, gastrópodes, briozoários, corais, equinodermos e esponjas não encontrei estudo revisado por pares com CNN dedicado; esses grupos aparecem apenas como classes dentro de conjuntos multiclado (FID) ou de microfácies em lâmina delgada, onde briozoários e esponjas têm desempenho pior (<0,80).

### Cited Findings

**1. Wang et al. 2022, braquiópodes (o artigo S1342937X21002665 da Gondwana Research)** [verificado parcialmente]
- Referência: Haizhou Wang, Chufan Li, Zhifei Zhang, Stephen Kershaw, Lars E. Holmer et al. (2022). "Fossil brachiopod identification using a new deep convolutional neural network". Gondwana Research, 105, 290-298. DOI 10.1016/j.gr.2021.09.011 (publicado online em setembro de 2021)., [Brunel repositório](https://bura.brunel.ac.uk/handle/2438/23886); [napstic](https://search.napstic.cn/literature/periodical/336f7a5d4ce45e6ce26d9837fb9ecbf1); [Bohrium](https://www.bohrium.com/paper-details/fossil-brachiopod-identification-using-a-new-deep-convolutional-neural-network/811781234676989953-10)
- Grupo/tarefa: braquiópodes, classificação de espécies. Arquitetura: "Transpose Convolutional Neural Network" (TCNN), uma CNN à qual se adiciona uma camada de convolução transposta ("upsampling") para atingir alta acurácia com conjuntos de treino pequenos; os autores afirmam que uma CNN tradicional não basta para identificar espécies de braquiópodes automaticamente e que, para a maioria das espécies, é quase impossível reunir milhares de amostras., [Bohrium](https://www.bohrium.com/paper-details/fossil-brachiopod-identification-using-a-new-deep-convolutional-neural-network/811781234676989953-10)
- Resultados (via citação em Sun et al. 2023): 98%, 98% e 97% de acurácia com conjuntos de treino de 400 imagens/3 espécies, 484 imagens/4 espécies e 630 imagens/5 espécies., [Sun et al. 2023, PeerJ (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10576495)
- Fonte das imagens, transfer learning vs. do zero, aumento de dados, estratégia de divisão e limitações: n.i. (o PDF do repositório Brunel recusou conexão nesta sessão).
- Correspondência PII S1342937X21002665 com DOI 10.1016/j.gr.2021.09.011: [a verificar] (o padrão de PII é compatível com Gondwana Research 2021, mas não abri a página da ScienceDirect).

**2. Liu & Song 2020, microfácies carbonáticas (lâminas delgadas, inclui grupos de macroinvertebrados)** [a verificar quanto ao periódico]
- Referência: Xiaokang Liu & Haijun Song (2020). "Automatic identification of fossils and abiotic grains during carbonate microfacies analysis using deep convolutional neural networks". arXiv:2009.11429 (versão publicada em Sedimentary Geology, 2020, [a verificar])., [arXiv](https://arxiv.org/pdf/2009.11429)
- 30.815 imagens de 18 grupos fósseis mais 4 minerais/estruturas sedimentares (22 classes), incluindo briozoários, corais, gastrópodes, equinodermos e cefalópodes vistos em lâmina; quatro arquiteturas CNN; cerca de 95% de acurácia., [arXiv](https://arxiv.org/pdf/2009.11429); [Sun et al. 2023 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10576495)
- Relevância: é a principal classificação "de alto nível" (grupo/filo aproximado) com CNN que cobre os mesmos filos do projeto MNHN, mas em seções delgadas, não em fotos de espécimes.

**3. Amonites da Colômbia (Cenomaniano a Coniaciano), ResNet-18** [a verificar]
- Preprint/working paper (preprints.org, 2025, ID 202507.0838) propõe uma CNN ResNet-18 com transfer learning, treinada com imagens rotuladas por especialistas e enriquecidas com metadados estratigráficos; descrito como proposta, sem números finais de acurácia visíveis., [Preprints.org](https://www.preprints.org/manuscript/202507.0838)

**4. Amonoides com aprendizado de máquina clássico (não CNN)** [a verificar]
- Foxon (2021), recomendado pela PCI Paleontology: abordagem de prova de conceito para classificação de amonoides com algoritmos supervisionados (por exemplo Naive Bayes, >=70% de acurácia em espécies). Útil como contraste, mas não é CNN., [PCI Paleo](https://paleo.peercommunityin.org/PCIPaleo/download/t_recommendations.recommender_file.bdc4afcc910d5f48.416d6d6f6e6f6964205461786f6e6f6d7920766961204d616368696e65204c6561726e696e6720436c617373696669636174696f6e20416c676f726974686d735f4b44422e706466.pdf); [Sun et al. 2023 (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10576495)

**5. Trilobitas** [a verificar]
- Único indício: artigo em IJRASET (periódico de baixa qualidade editorial) que menciona um estudo comparativo de 2021 entre arquiteturas CNN para trilobitas; não identifiquei o trabalho original., [IJRASET](https://www.ijraset.com/best-journal/fossil-classification-using-ml-740)

**6. Desempenho por grupo no FID (já coberto, mas relevante para o projeto)** [verificado]
- No FID (415.339 imagens, 50 clados, coletadas da web), Inception-ResNet-v2 com transfer learning atingiu 0,90 de acurácia média; esponjas, briozoários e icnofósseis (morfologia variada ou poucas amostras) ficaram abaixo de 0,80; microfósseis 0,95 e vertebrados 0,90. Modelo disponibilizado publicamente em www.ai-fossil.com., [Liu et al., Paleobiology (Cambridge)](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD)

**7. Revisão geral** [a verificar quanto ao conteúdo integral]
- Artificial Intelligence Review (2024), DOI 10.1007/s10462-024-11080-y: revisão de métodos de deep learning aplicados a fósseis, agrupando estudos por tipo de fóssil e tarefa; aponta a escassez de conjuntos de imagens diversos e de alta qualidade como obstáculo principal. Autores e tabela de estudos não acessados (redirecionamento de login)., [Springer](https://link.springer.com/article/10.1007/s10462-024-11080-y)

### Inferences
- Braquiópodes são o único grupo de macroinvertebrado com estudo CNN dedicado e revisado por pares além de bivalves (Sun), graptólitos (Niu) e fusulinídeos (Hou). Isso reforça que classificar Mollusca em classes (Gastropoda, Bivalvia, Cephalopoda, Polyplacophora, Scaphopoda) e Bryozoa a partir de fotos de museu é praticamente inédito.
- O fraco desempenho de briozoários e esponjas no FID sugere que, no projeto MNHN, Bryozoa tende a ser a classe mais difícil no nível de filo, e que métricas por classe (recall, F1 macro) são essenciais.
- O trabalho de Wang et al. com 400 a 630 imagens indica que arquiteturas leves treinadas com poucas centenas de imagens por classe podem funcionar para poucas classes, o que dá respaldo à baseline "CNN do zero".

### Gaps
- Não encontrei estudos CNN revisados por pares dedicados a amonites, trilobitas, gastrópodes, briozoários, corais, equinodermos (equinoides, crinoides) ou esponjas como macrofósseis fotografados. Pode haver trabalhos em chinês (por exemplo em Acta Palaeontologica Sinica) não indexados nas buscas em inglês.
- Detalhes metodológicos de Wang et al. 2022 (fonte das imagens, pré-treino, divisão por espécime) não puderam ser confirmados no texto completo.
- Não verifiquei se há estudos de Polyplacophora ou Scaphopoda fósseis com CNN; nenhuma ocorrência apareceu.

## Vertebrados e outros: pegadas de dinossauros, dentes de terópodes, dentes de tubarão, ossos, molares de roedores, folhas fósseis, madeira petrificada, icnofósseis, âmbar

### Takeaway
Entre vertebrados, há estudos CNN bem documentados para pegadas de dinossauros (Lallensack et al. 2022, CNN do zero sobre silhuetas), dentes de tubarão (Barucci et al. 2024; MacFadden et al. 2026, com EfficientNetV2 e análise explícita de tamanho amostral) e molares de roedores (Miele et al., preprint 2020). Wills et al. 2023 (dentes de terópodes) e Wilf et al. 2016 (folhas) NÃO são CNNs: usam ML clássico sobre medidas e sparse coding + SVM, respectivamente. Para madeira petrificada e âmbar não encontrei estudo CNN.

### Cited Findings

**1. Lallensack, Romilio & Falkingham 2022, pegadas de dinossauros** [verificado]
- Referência: Jens N. Lallensack, Anthony Romilio, Peter L. Falkingham (2022). "A machine learning approach for the discrimination of theropod and ornithischian dinosaur tracks". Journal of the Royal Society Interface, 19. DOI 10.1098/rsif.2022.0588., [PMC9653224](https://pmc.ncbi.nlm.nih.gov/articles/PMC9653224); [LJMU](https://researchonline.ljmu.ac.uk/id/eprint/18087/)
- Tarefa: classificação binária (terópode vs. ornitísquio). Dados: 1.372 silhuetas de contorno em preto e branco (originalmente 677 ornitísquios e 959 terópodes), majoritariamente compiladas da literatura e desenhadas a partir de modelos 3D; entrada 100 x 100 px, rotacionada em relação ao dígito III., [PMC9653224](https://pmc.ncbi.nlm.nih.gov/articles/PMC9653224)
- Arquitetura: VGG16 modificada, 4 camadas convolucionais (32, 64, 128, 128 filtros), pooling, densa de 256, dropout 0,2; sem menção a pesos pré-treinados (do zero); Adam, batch 30, early stopping, 74 épocas, TensorFlow 2.9/Keras., [PMC9653224](https://pmc.ncbi.nlm.nih.gov/articles/PMC9653224)
- Aumento: espelhamento horizontal, rotação de -30 a +30 graus, pequenos deslocamentos, aplicados online. Desbalanceamento: subamostragem aleatória de terópodes até igualar as classes, porque o modelo desbalanceado tendia a terópode em pegadas pequenas ambíguas., [PMC9653224](https://pmc.ncbi.nlm.nih.gov/articles/PMC9653224)
- Divisão: conjuntos de teste separados aleatoriamente durante a seleção de modelo (não especifica se por pegada, pista ou sítio); validação final em 36 pegadas independentes. Métricas: rede 86% correta (ou 67% correta, 22% ambígua, 11% errada com faixa 0,4 a 0,6 como ambígua) vs. média de cinco especialistas 57% corretas, 24% ambíguas, 20% erradas., [PMC9653224](https://pmc.ncbi.nlm.nih.gov/articles/PMC9653224)
- Limitações declaradas: só forma (sem tamanho, estratigrafia ou pista), rótulos de treino dependem de identificações prévias possivelmente erradas, contornos são subjetivos e simplificam a morfologia 3D; sugerem treinar com modelos 3D. Aplicação: Lark Quarry (Austrália), quase todas as pegadas classificadas como ornitópode., [PMC9653224](https://pmc.ncbi.nlm.nih.gov/articles/PMC9653224); [Royal Society blog](https://royalsociety.org/blog/2022/11/in-the-footsteps-of-dinosaurs-using-artificial-intelligence-to-analyse-fossil-tracks/)

**2. Wills, Underwood & Barrett 2023, dentes de terópodes (NÃO é CNN)** [verificado parcialmente]
- Referência: Simon Wills, Charlie J. Underwood, Paul M. Barrett (2023). "Machine learning confirms new records of maniraptoran theropods in Middle Jurassic UK microvertebrate faunas". Papers in Palaeontology. DOI 10.1002/spp2.1487., [PalAss](https://palass.org/node/5873)
- Usa modelos de ML sobre medidas morfométricas de dentes isolados (descrito em trabalho posterior como MDA, random forest e C5.0 em ensemble), não imagens; identifica pelo menos três morfotipos de dromeossaurídeos, um terizinossauro e um troodontídeo., [PalAss](https://palass.org/node/5873); [phys.org](https://phys.org/news/2023-04-machine-british-fossil-therizinosaur-dinosaur.html); [Marques et al. 2025, PeerJ](https://peerj.com/articles/19116)
- Trabalho correlato: Marques et al. (2025), "Enhancing the classification of isolated theropod teeth using machine learning: a comparative study", PeerJ 19116 (comparação de métodos de ML, também sobre medidas)., [PeerJ](https://peerj.com/articles/19116)

**3. Barucci et al. 2024, dentes de tubarão fósseis** [verificado parcialmente]
- Referência: Andrea Barucci, Giulia Ciacci, Pietro Liò, Tiago Azevedo, Andrea Di Cencio, Marco Merella, Giovanni Bianucci, Giulia Bosio, Simone Casati, Alberto Collareta (2024). "Artificial Intelligence-powered fossil shark tooth identification: Unleashing the potential of Convolutional Neural Networks". arXiv:2405.04189; publicado em Bollettino della Società Paleontologica Italiana, 63(3) [número a verificar]., [arXiv](https://arxiv.org/abs/2405.04189); [IRIS CNR PDF](https://iris.cnr.it/bitstream/20.500.14243/531381/1/01_Barucci_et_al_2024_BSPI_633.pdf)
- Dados: mais de mil imagens, 10 gêneros (Carcharhinus, Carcharias, Carcharocles, Chlamydoselachus, Cosmopolitodus, Galeocerdo, Hemipristis, Notorynchus, Prionace, Squatina), de bases online e material próprio (Mioceno do Peru, Plioceno da Itália). Validação cruzada em 5 folds; acurácia média 0,85 para imagens com um único dente., [arXiv](https://arxiv.org/abs/2405.04189)
- Arquiteturas: SharkNet-X (CNN própria, treinada do zero) comparada a VGG16 com transfer learning; mapas SHAP indicam foco nas margens e regiões internas do dente; também avalia plataformas no-code (Roboflow, Teachable Machine)., [UNIPI ARPI](https://arpi.unipi.it/handle/11568/1333487); [arXiv PDF](https://arxiv.org/pdf/2405.04189.pdf)

**4. MacFadden et al. 2026, efeito do tamanho amostral (dentes de tubarão)** [verificado]
- Referência: Bruce J. MacFadden, Cristobal A. Barberis, Maria C. Vallejo-Pareja, Samantha P. Zbinden, Victor J. Perez, Stephanie R. Killingsworth, Kenneth W. Marks, Dévi Hall, Arthur Porto (2026). "AI and paleontology: effects of vertebrate fossil sample size on machine learning image classification". Paleobiology, 52(3), 315-331. DOI 10.1017/pab.2025.10084. Dados no Dryad: doi:10.5061/dryad.zpc866tpq., [Cambridge](https://www.cambridge.org/core/product/BC7746C52F1965B9AB2C132F2EF73DC6/core-reader); [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.zpc866tpq)
- Dados: 3.150 dentes (525 por classe), 6 táxons neógenos (Otodus megalodon, Carcharodon carcharias, C. hastalis, Galeocerdo cuvier, Hemipristis serra, Carcharhinus spp.), fotografados pelos autores com protocolo padronizado, apenas vista lingual; cerca de 85% de coleções de museu., [Cambridge](https://www.cambridge.org/core/product/BC7746C52F1965B9AB2C132F2EF73DC6/core-reader)
- Arquitetura e transfer learning: EfficientNetV2 pré-treinada em ImageNet-21K e ajustada em ImageNet-1K; v1 congela o backbone e treina só a cabeça; v2 faz fine-tuning de toda a rede (melhor). Aumento testado: grayscale aleatório, flip horizontal e ambos; não melhorou significativamente a acurácia, mas aumentou a confiança com amostras pequenas., [Cambridge](https://www.cambridge.org/core/product/BC7746C52F1965B9AB2C132F2EF73DC6/core-reader)
- Divisão: 400 treino, 100 validação, 25 teste por classe; teste externo fixo; tamanho amostral variado de 50 a 500 por classe com 10 réplicas. Métricas: v2 com cerca de 96,7% de acurácia em 50 por classe e cerca de 99% a partir de 200 por classe; o resumo cita 93,4% em n=50, valor que corresponde ao v1. Conclusão: 50 a 500 espécimes por classe bastam para um modelo preciso., [Cambridge](https://www.cambridge.org/core/product/BC7746C52F1965B9AB2C132F2EF73DC6/core-reader)
- Limitações observáveis: só vista lingual, teste pequeno (25 por classe), protocolo único de imagem; erros concentrados em C. carcharias (sobreposição morfológica e desgaste tafonômico)., [Cambridge](https://www.cambridge.org/core/product/BC7746C52F1965B9AB2C132F2EF73DC6/core-reader)

**5. Miele, Dussert, Cucchi & Renaud, molares de roedores** [verificado parcialmente]
- Referência: Vincent Miele, Gaspard Dussert, Thomas Cucchi, Sabrina Renaud (2020). "Deep learning for species identification of modern and fossil rodent molars". bioRxiv 10.1101/2020.08.20.259176 (HAL hal-03024134); publicação em periódico [a verificar]., [bioRxiv](https://www.biorxiv.org/content/10.1101/2020.08.20.259176.full.pdf); [HAL](https://hal.archives-ouvertes.fr/hal-03024134)
- Fotos da fileira dentária de 3 espécies de roedores; uma rede recorta o primeiro molar superior (detecção) e outra prediz a espécie; desempenho equivalente à morfometria geométrica e, com referência que inclua dentes fósseis, identifica dentes de contexto arqueológico., [HAL](https://hal.archives-ouvertes.fr/hal-03024134)

**6. Wilf et al. 2016 e sucessores, folhas fósseis** [verificado parcialmente]
- Wilf, P., Zhang, S., Chikkerur, S., Little, S. A., Wing, S. L., Serre, T. (2016). "Computer vision cracks the leaf code". PNAS 113(12), 3305-3310. DOI 10.1073/pnas.1524473113. Método: sparse coding + SVM (não CNN), 7.597 imagens de folhas diafanizadas de 2.001 gêneros, 72% de acurácia em famílias (acaso 5,6%); mapas de calor revelam caracteres não descritos., [Smithsonian Repository](https://repository.si.edu/items/7304c9ff-626f-4380-a4e6-b075a1105c9d); [Crossref](https://api.crossref.org/works/10.1073%2FPNAS.1524473113)
- Wilf et al. (2021). "An image dataset of cleared, x-rayed, and fossil leaves vetted to plant family for human and machine learning". PhytoKeys 187. Inclui 4.076 imagens de folhas fósseis de 48 famílias., [Smithsonian](https://research.si.edu/publication-details/?id=165675); [DOAJ](https://doaj.org/article/0fb4df8833a14610a3b1938dd1027ad1)
- Spagnuolo, Wilf & Serre (2022), American Journal of Botany: uso dos mapas de calor para identificar caracteres de família em folhas modernas e fósseis., [Penn State News](https://www.psu.edu/news/research/story/decoding-leaf-scientists-search-features-id-modern-fossil-leaves)
- Fossil Leaf Lens (Rodriguez, Fel, Serre, Wilf et al.): deep learning que sintetiza imagens fotorrealistas de "fósseis" a partir de folhas atuais para aumentar o treino; manuscrito "em breve" na página [a verificar]., [Fossil Leaf Lens](https://serre-lab.github.io/FossilLeafLens/)

**7. Icnofósseis / bioturbação** [verificado parcialmente]
- Ayranci et al. (2021), Applied Sciences: 1.303 imagens rotuladas com índice de bioturbação 0 a 6, DCNN com alta acurácia; descrito como trabalho pioneiro. Patente US 12,142,024 B2 (KFUPM): DCNN com transfer learning, entradas RGB 224 x 224 de testemunhos/afloramentos., [DOAJ](https://doaj.org/article/655014b35f454904bc68832c8a6b0ee6); [USPTO](https://patentsgazette.uspto.gov/week46/OG/html/1528-2/US12142024-20241112.html)
- Resumo PyCHNO (AAPG 2019): ausência de biblioteca rotulada de icnofósseis; estimativa de dezenas de milhares de imagens necessárias., [Search and Discovery](https://www.searchanddiscovery.com/abstracts/html/2019/ace2019/abstracts/363.html)

### Inferences
- MacFadden et al. 2026 é a referência mais útil para o projeto: usa EfficientNet (mesma família da baseline), compara congelar o backbone vs. fine-tuning completo, majoritariamente fotos de museu, teste externo fixo e curva de tamanho amostral; justifica a meta de pelo menos 50 a 200 imagens por classe e o fine-tuning completo.
- Barucci et al. 2024 replica exatamente o desenho "CNN do zero vs. transfer learning" do projeto MNHN e pode ser citado como precedente metodológico.
- Lallensack et al. 2022 é um exemplo explícito de tratamento de desbalanceamento (subamostragem) e de comparação com especialistas humanos.
- Ao citar Wills et al. 2023 e Wilf et al. 2016, deixar claro que não são CNNs.

### Gaps
- Nenhum estudo CNN encontrado para madeira petrificada, inclusões em âmbar ou ossos isolados de macrovertebrados (fora de segmentação por CT).
- Divisão por espécime vs. por imagem não é informada de forma explícita em Barucci et al.; em MacFadden et al. cada imagem é um dente (logo, divisão por espécime implícita), a confirmar.
- Publicação final do trabalho de Miele et al. e de Fossil Leaf Lens não confirmada.

## Detecção e segmentação com CNNs (campo, CT, drone)

### Takeaway
Segmentação de fósseis em CT/micro-CT com U-Net e DeepLab é a aplicação de detecção/segmentação mais madura (Yu et al. 2022; Hou et al. 2021; Knutsen & Konovalov 2024). Detecção de macrofósseis em fotos de campo ou drone com CNN praticamente não existe na literatura revisada por pares; a única ocorrência é um projeto escolar.

### Cited Findings
- Yu et al. (2022). "CT Segmentation of Dinosaur Fossils by Deep Learning". Frontiers in Earth Science 9:805271. DOI 10.3389/feart.2021.805271. U-Net e DeepLab v3+ modificada em CT de protoceratopsídeos; segmentação eficiente, mas a generalização a outros vertebrados, mesmo de localidades semelhantes, é pouco testada. [verificado parcialmente], [Frontiers](https://www.frontiersin.org/articles/10.3389/feart.2021.805271/full)
- Hou et al. (2021). Journal of Micropalaeontology 40(2), 163. U-Net com encoder ResNet34 para segmentação semântica de quatro tipos de microfósseis de peixes em micro-CT, rótulos de reconstrutores humanos. [verificado parcialmente], [J. Micropalaeontology](https://jm.copernicus.org/articles/40/163/2021/)
- Knutsen & Konovalov (2024), Scientific Reports: fluxo automático de deep learning para extrair fósseis da matriz em CT, treinado com menos de 2% do conjunto. [verificado parcialmente], [DOAJ](https://doaj.org/article/21b2526cca2c43898b8a68a003b02e87); [JCU](https://researchonline.jcu.edu.au/84063/)
- Yazdani et al. (arXiv 2104.10705): rede esparsa regularizada para segmentação multiclasse de micro-CT de material osteológico e fóssil, com vantagem sobre U-Net quando há poucos rótulos. [verificado parcialmente], [arXiv](https://arxiv.org/pdf/2104.10705)
- Detecção de campo: projeto escolar (Society for Science) com TensorFlow Object Detection API e aumento 3D por Blender simulando vista de drone, 95% de classificação e 91% de localização em imagens desobstruídas; não revisado por pares. Kaye & Pittman propõem VANT que detecta fósseis por fluorescência (não deep learning). [a verificar], [Society for Science](https://abstracts.societyforscience.org/Home/PrintPdf/21203); [DOAJ Earth and Space Science 2024](https://doaj.org/article/7afa4c309f3140648a9b2d13d300ec17)
- Detecção YOLO aparece para microfósseis (ictiólitos com YOLOv7; cistos de dinoflagelados com YOLOv10); conjunto de dados de Mimura & Nakamura (2023) com EfficientNet-V2 para dentes de peixe microscópicos. [verificado parcialmente], [PMC9945703](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9945703/)

### Inferences
- Para o projeto MNHN, detecção/segmentação é secundária, mas recorte automático do espécime (como Miele et al. fazem com o molar) pode reduzir o viés de fundo e etiquetas das fotos de museu.

### Gaps
- Não encontrei Mask R-CNN aplicado a macrofósseis em fotos de coleção, nem detecção de fósseis em imagens de drone revisada por pares.

## Plataformas chinesas e classificação de alto nível (filo/classe) ou fotos de coleções de museu

### Takeaway
A plataforma pública baseada em CNN mais citada é www.ai-fossil.com, do grupo da China University of Geosciences (Wuhan), que hospeda o modelo do FID (50 clados). Não encontrei nenhum estudo CNN que classifique fotos de coleções de museu em nível de filo e classe através de vários filos; os análogos mais próximos são o FID (clados mistos, imagens da web) e Liu & Song 2020 (grupos em lâmina delgada).

### Cited Findings
- Liu et al. implantaram o modelo do FID em servidor público (www.ai-fossil.com). [verificado], [Cambridge](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD)
- Sun et al. (2023) construíram o BBFID (>16.000 pares imagem-rótulo, 870 gêneros, 2.033 espécies) e notam lacuna de estudos com centenas de táxons. [verificado], [PeerJ](https://peerj.com/articles/16200)
- MacFadden et al. (2026) é um dos poucos estudos baseados principalmente em fotos de espécimes de museu (cerca de 85% de 3.150 dentes), mas em nível de gênero/espécie. [verificado], [Cambridge](https://www.cambridge.org/core/product/BC7746C52F1965B9AB2C132F2EF73DC6/core-reader)

### Inferences
- A classificação filo/classe sobre fotos padronizadas de museu (MNHN via GBIF) é uma lacuna real que o trabalho de mestrado pode ocupar; vale enfatizar o risco de atalhos (fundo, escala, etiqueta) próprio de fotos de coleção e a necessidade de divisão por espécime (várias vistas do mesmo espécime não podem cair em treino e teste).

### Gaps
- Status atual e funcionalidades do ai-fossil.com não verificados; não encontrei apps chineses adicionais (por exemplo em WeChat) com documentação revisada por pares.
- Não acessei a tabela de estudos da revisão de 2024 na Artificial Intelligence Review, que pode listar trabalhos adicionais não encontrados aqui.
