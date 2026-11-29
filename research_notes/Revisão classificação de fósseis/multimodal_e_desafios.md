# Classificação multimodal (imagem + metadados) e desafios metodológicos em imagens de espécimes de história natural

Convenção de verificação: **[V]** = existência/dados conferidos nesta sessão via busca/fetch; **[M]** = referência canônica citada de memória (título, venue e DOI/arXiv muito provavelmente corretos, mas não reabertos nesta sessão; conferir antes de citar números). Números só são reportados quando confirmados [V], salvo indicação explícita.

Contexto do projeto (para o redator): MNHN Paris, fósseis via GBIF; 138.792 espécimes com imagem; desbalanceamento forte (filo: Mollusca 25.552 vs Bryozoa 2.303; em Mollusca: Gastropoda 13.291 vs Scaphopoda 78); ~63% sem filo; múltiplas fotos por espécime; plano de fine-tuning de VLMs com metadados textuais (taxonomia, era geológica, localidade).

---

## Q1. Classificação multimodal imagem + metadados (priors geográficos/temporais, texto de etiqueta, idade geológica) e ganhos típicos

### Takeaway
Adicionar contexto não visual (localização, data, ambiente) a classificadores de espécies dá ganhos grandes e consistentes em dados de ciência cidadã: ~+9 pontos de top-1 no iNaturalist (Chu et al. 2019). Modelos contrastivos imagem-texto com nomes taxonômicos (BioCLIP) dão +17 a 20 pontos absolutos em tarefas biológicas de granularidade fina. Para fósseis, quase não há trabalhos que usem idade estratigráfica como prior. Encontrei apenas um preprint não revisado (amonitas da Colômbia), então essa é uma lacuna real que o projeto pode ocupar.

### Cited Findings

**Priors geográficos/espaço-temporais**
- [V] Mac Aodha, O., Cole, E., Perona, P. (2019). "Presence-Only Geographical Priors for Fine-Grained Image Classification". ICCV 2019. arXiv:1906.05272.
  - Aprende um prior espaço-temporal p(classe | local, tempo) apenas com dados de presença (sem ausências). Esse prior é combinado (multiplicado) com a saída de um classificador de imagem já treinado.
  - Os autores relatam "large improvement in final classification performance" em vários datasets de granularidade fina (iNat2017, iNat2018, BirdSnap, YFCC).
  - Os números por dataset não puderam ser extraídos nesta sessão, porque a tabela do site é imagem e o PDF veio binário. Conferir a Tabela de resultados do paper.
  - Fontes: [arXiv](https://arxiv.org/abs/1906.05272); [CVF](https://openaccess.thecvf.com/content_ICCV_2019/html/Aodha_Presence-Only_Geographical_Priors_for_Fine-Grained_Image_Classification_ICCV_2019_paper.html); [projeto](https://homepages.inf.ed.ac.uk/omacaod/projects/geopriors/index.html)
- [V] Chu, G., Potetz, B., Wang, W., Howard, A., Song, Y., Brucher, F., Leung, T., Adam, H. (2019). "Geo-Aware Networks for Fine-Grained Recognition". ICCV Workshops (CVWC) 2019. arXiv:1906.01737.
  - O melhor modelo geo-aware dá +8,9 pontos de top-1 no iNaturalist (70,1% para 79,0%) e +5,9 no YFCC100M, comparado a modelos só de imagem.
  - Com MobileNetV2, a modulação de features leva de 59,6% para 72,2%.
  - Compara pós-processamento (prior multiplicativo) com fusão de features: para o modelo grande, o pós-processamento venceu.
  - Fontes: [CVF](https://openaccess.thecvf.com/content_ICCVW_2019/html/CVWC/Chu_Geo-Aware_Networks_for_Fine-Grained_Recognition_ICCVW_2019_paper.html); [arXiv](https://arxiv.org/abs/1906.01737)
- [V] Cole, E., Van Horn, G., Lange, C., Shepard, A., Leary, P., Perona, P., Loarie, S., Mac Aodha, O. (2023). "Spatial Implicit Neural Representations for Global-Scale Species Mapping" (SINR). ICML 2023, PMLR 202:6320-6342.
  - Estima a distribuição de 47 mil espécies conjuntamente, a partir de presença ruidosa.
  - Inclui benchmarks que vão do mapeamento de espécies até a classificação de imagem de granularidade fina (uso do mapa de distribuição como prior).
  - Os autores alertam que os modelos foram treinados em dados enviesados e não foram calibrados.
  - Fontes: [PMLR](https://proceedings.mlr.press/v202/cole23a.html); [arXiv](https://arxiv.org/abs/2306.02564); [código](https://github.com/elijahcole/sinr)
- [V] Vivanco Cepeda, V., Nayak, G. K., Shah, M. (2023). "GeoCLIP: Clip-Inspired Alignment between Locations and Images for Effective Worldwide Geo-localization". NeurIPS 2023. arXiv:2309.16020.
  - Alinhamento contrastivo entre imagem (encoder CLIP) e GPS (codificador com random Fourier features).
  - Relevante como receita de "location encoder" para fundir coordenadas.
  - Os números do Im2GPS3k vieram de agregador e não foram verificados.
  - Fontes: [arXiv](https://arxiv.org/abs/2309.16020); [NeurIPS](https://neurips.cc/virtual/2023/poster/72144)
- [V] Sastry, S., Khanal, S., Dhakal, A., Ahmad, A., Jacobs, N. (2025). "TaxaBind: A Unified Embedding Space for Ecological Applications". WACV 2025, pp. 1765-1774. arXiv:2411.00683.
  - Seis modalidades: imagem da espécie, localização, imagem de satélite, texto, áudio e variáveis ambientais. A imagem da espécie é a modalidade de ligação.
  - Usa "multimodal patching" para destilar conhecimento das outras modalidades.
  - Lança o benchmark TaxaBench-8k, com seis modalidades pareadas.
  - Relata ganhos em classificação zero-shot e em recuperação cross-modal.
  - Fontes: [CVF](https://openaccess.thecvf.com/content/WACV2025/html/Sastry_TaxaBind_A_Unified_Embedding_Space_for_Ecological_Applications_WACV_2025_paper.html); [arXiv](https://arxiv.org/abs/2411.00683)
- [M] Terry, J. C. D., Roy, H. E., August, T. A. (2020). "Thinking like a naturalist: Multimodal classification of species using metadata (local, date, observer expertise)". Methods in Ecology and Evolution 11(2):303-315. DOI 10.1111/2041-210X.13335.
  - Funde imagem com local, data e experiência do observador para joaninhas no Reino Unido. Os metadados melhoram a acurácia.
  - Exemplo de MEE diretamente análogo ao projeto. Conferir números no paper.
  - Fonte: [DOI](https://doi.org/10.1111/2041-210X.13335)
- [M] Tang, K., Paluri, M., Fei-Fei, L., Fergus, R., Bourdev, L. (2015). "Improving Image Classification with Location Context". ICCV 2015. É o precursor clássico (anterior a 2018). [arXiv](https://arxiv.org/abs/1505.03873)

**Texto + imagem / modelos fundacionais biológicos**
- [V] Stevens, S., Wu, J., Thompson, M. J., et al. (2024). "BioCLIP: A Vision Foundation Model for the Tree of Life". CVPR 2024 (Oral). arXiv:2311.18803.
  - Dados de treino: TreeOfLife-10M, com mais de 10 milhões de imagens e ~454 mil táxons (o card no HuggingFace cita 394 mil, então a contagem varia por versão). As fontes são iNat21, BIOSCAN-1M e EOL.
  - Treino contrastivo com o nome taxonômico completo (reino até espécie) como texto. Na ablação, isso supera outros tipos de legenda.
  - Supera as baselines em 17 a 20 pontos absolutos em classificação biológica de granularidade fina.
  - A representação aprendida segue aproximadamente a árvore da vida.
  - Ponto crítico para o projeto: é o melhor ponto de partida para "taxonomia como texto". Mas, se a taxonomia for entrada no teste, há vazamento (ver Q2).
  - Fontes: [CVF PDF](https://openaccess.thecvf.com/content/CVPR2024/papers/Stevens_BioCLIP_A_Vision_Foundation_Model_for_the_Tree_of_Life_CVPR_2024_paper.pdf); [arXiv](https://arxiv.org/abs/2311.18803); [modelo](https://huggingface.co/imageomics/bioclip)
- [M] Trabalhos correlatos a citar após conferência:
  - BioCLIP 2 (Gu et al., 2025, arXiv).
  - Arboretum (Yang et al., NeurIPS 2024 Datasets & Benchmarks).
  - VLM4Bio (Maruf et al., NeurIPS 2024 D&B). Mostra que VLMs genéricos vão mal em identificação de espécies de peixes, aves e borboletas sem fine-tuning.
  - Não verificados nesta sessão.

**Herbário/museu: etiqueta + imagem**
- [V] Uma busca agregada encontrou várias linhas de trabalho. Nenhuma foi aberta nesta sessão, e nenhum número foi verificado.
  - Uma revisão de 2025 (Artificial Intelligence Review) sobre IA para imagens de herbário, que vai de CNNs/ViTs a frameworks multimodais e LLMs para texto de etiqueta.
  - O pipeline Hespi: detecção de componentes da exsicata, OCR/HTR e LLM multimodal, com checagem contra listas de nomes.
  - Uma tese de diploma (TU Wien, 2025) com aprendizado contrastivo sobre imagens do herbário do NHM Viena, incluindo texto da etiqueta e metadados.
  - Uso de CLIP em espécimes do herbário do MNHN Paris (documento IRD).
  - Fontes: [Hespi arXiv 2410.08740](https://arxiv.org/abs/2410.08740); [tese TU Wien](https://repositum.tuwien.at/bitstream/20.500.12708/209510/1/Kadic%20Marko%20-%202025%20-%20Automated%20Analysis%20of%20the%20Vienna%20Naturhistorisches%20Museum...pdf); [IRD/MNHN](https://horizon.documentation.ird.fr/exl-doc/pleins_textes/2024-08/010091411.pdf); [fusão tardia imagem+texto+tabela em acervos culturais, arXiv 2406.00423](https://arxiv.org/html/2406.00423v1)
- [M] Carranza-Rojas, J., Goeau, H., Bonnet, P., Mata-Montero, E., Joly, A. (2017). "Going deeper in the automated identification of Herbarium specimens". BMC Evolutionary Biology 17:181. DOI 10.1186/s12862-017-1014-z.
  - Marco do deep learning em espécimes de herbário. É anterior a 2018, mas serve como contexto.
  - [DOI](https://doi.org/10.1186/s12862-017-1014-z)

**Fósseis (imagem; uso de estratigrafia)**
- [V] Liu, X., Jiang, S., Wu, R., et al. (2023). "Automatic taxonomic identification based on the Fossil Image Dataset (>415,000 images) and deep convolutional neural networks". Paleobiology 49(1). DOI 10.1017/pab.2022.14.
  - 415.339 imagens coletadas por crawler, em 50 clados.
  - Inception-ResNet-v2 com transfer learning chega a acurácia média de teste de 0,90.
  - Microfósseis (0,95) e vertebrados (0,90) são os melhores.
  - Esponjas, **briozoários** e icnofósseis ficaram abaixo de 0,80, por morfologia variável ou poucas amostras. Isso é diretamente relevante para o Bryozoa minoritário do MNHN.
  - Fontes: [Cambridge](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD); [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.51c59zwb0)
- [V] Hou, C., Lin, X., Huang, H., Xu, S., Fan, J., Shi, Y., Lv, H. (2023). "Fossil image identification using deep learning ensembles of data augmented multiviews". Methods in Ecology and Evolution 14:3020-3034. DOI 10.1111/2041-210X.14229.
  - Usa 2.400 imagens de fusulinídeos e um ensemble de múltiplas vistas aumentadas.
  - O abstract não traz números. Também não discute desbalanceamento nem vazamento.
  - [arXiv 2302.08062](https://arxiv.org/abs/2302.08062)
- [V] Preprint (2025). "Artificial Intelligence for Non-Destructive Taxonomic Identification of Cenomanian-Coniacian Ammonites in Colombia: A Deep Learning Approach". Preprints.org, DOI 10.20944/preprints202507.0838.v1. **NÃO revisado por pares.**
  - CNN (ResNet-18 com transfer learning) treinada em imagens rotuladas por especialistas, "enriquecidas com metadados estratigráficos".
  - Autores e ganhos não foram verificados.
  - É o único trabalho encontrado que associa explicitamente metadados estratigráficos à classificação de imagens de fósseis.
  - [Preprints.org](https://www.preprints.org/manuscript/202507.0838)
- [V] Uma revisão de 2024 (Artificial Intelligence Review) sobre deep learning para segmentação e classificação de imagens de fósseis aponta a escassez de datasets grandes, diversos e de qualidade como principal obstáculo. [Springer s10462-024-11080-y](https://link.springer.com/article/10.1007/s10462-024-11080-y)
- [M] Outros trabalhos de fósseis a conferir:
  - Hsiang, A. Y. et al. (2019). "Endless Forams: >34,000 modern planktonic foraminiferal images for taxonomic training and automated species recognition using convolutional neural networks". Paleoceanography and Paleoclimatology 34. DOI 10.1029/2019PA003612.
  - Pires de Lima, R. et al. (2020). "Convolutional neural networks as an aid to biostratigraphy and micropaleontology". Palaios 35(9). DOI 10.2110/palo.2019.102.

### Inferences
- Faixa típica de ganho com contexto geográfico em espécies atuais: +5 a +13 pontos de top-1 (Chu et al.). O ganho vem do fato de a distribuição de espécies ser fortemente estruturada no espaço.
- Para fósseis, "era geológica" tem papel análogo ao de local/data: vários clados têm amplitudes estratigráficas restritas (por exemplo, trilobitas no Paleozoico e amonitas no Mesozoico). Logo, é plausível esperar um prior forte.
- Mas a idade costuma ser inferida a partir dos próprios fósseis-guia, o que cria **circularidade**: o táxon define a idade, e a idade "prediz" o táxon. Ver Q2.
- Arquiteturas a comparar, todas documentadas na literatura acima:
  - (a) prior multiplicativo pós-hoc, à la Mac Aodha e Chu;
  - (b) fusão de features (concatenação ou FiLM);
  - (c) metadados em texto no prompt de um VLM, à la BioCLIP e TaxaBind.
- A opção (a) tem a vantagem de permitir medir separadamente a contribuição de imagem e metadados.

### Gaps
- Não foram obtidos os números de Mac Aodha et al. 2019 por dataset (PDF ilegível no fetch).
- Não há estudos revisados por pares, encontrados nesta busca, que quantifiquem o ganho de usar idade geológica/estratigrafia como prior na classificação de imagens de fósseis.
- Não foram encontrados trabalhos que façam fine-tuning de VLMs com metadados de coleção paleontológica (taxonomia + era + localidade). Parece ser uma contribuição nova do projeto, mas a busca foi limitada.

---

## Q2. Vazamento de rótulo e atalhos quando metadados correlacionam com o rótulo; boas práticas

### Takeaway
Vazamento é uma falha generalizada em ciência baseada em ML: pelo menos 294 artigos em 17 áreas foram afetados (Kapoor e Narayanan 2023). Em imagem + texto, o risco mais óbvio é incluir no texto campos derivados do alvo, como taxonomia superior, nome científico ou fósseis-guia que definem a idade. A prática recomendada é:
- definir explicitamente quais campos estarão disponíveis no momento da predição;
- reportar baselines só-imagem e só-metadados;
- fazer ablações por campo.

### Cited Findings
- [V] Kapoor, S., Narayanan, A. (2023). "Leakage and the reproducibility crisis in machine-learning-based science". Patterns 4(9):100804. DOI 10.1016/j.patter.2023.100804.
  - Encontra vazamento em pelo menos 294 artigos de 17 disciplinas. O número é um limite inferior.
  - Num estudo de caso, os modelos complexos deixam de superar a regressão logística depois que o vazamento é corrigido.
  - Propõe "model info sheets" para documentar a separação treino/teste e as features usadas.
  - Fontes: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856); [site](https://reproducible.cs.princeton.edu/)
- [M] Kapoor, S., Cantrell, E. M., Peng, K., et al. (2024). "REFORMS: Consensus-based recommendations for machine-learning-based science". Science Advances 10(18):eadk3452. DOI 10.1126/sciadv.adk3452.
  - Checklist de 32 itens que inclui vazamento e divisão de dados. Conferir o número de itens.
  - [DOI](https://doi.org/10.1126/sciadv.adk3452)
- [M] Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., Wichmann, F. A. (2020). "Shortcut learning in deep neural networks". Nature Machine Intelligence 2:665-673. DOI 10.1038/s42256-020-00257-z.
  - Referência conceitual para "atalhos": regras de decisão que funcionam no teste i.i.d. mas falham fora da distribuição.
  - [DOI](https://doi.org/10.1038/s42256-020-00257-z)
- [V] Em herbários, já em 2018 se cortavam etiquetas e barras de cor "para não deixar a rede aprender a reconhecer os caracteres das notas". É um exemplo explícito de atalho textual dentro da própria imagem. [arXiv 1803.07892 (Taxon and trait recognition from digitized herbarium specimens)](https://arxiv.org/pdf/1803.07892)

### Inferences
Inferências aplicadas ao MNHN/GBIF, derivadas dos princípios acima:

1. **Campos proibidos como entrada quando o alvo é filo/classe.** São eles:
   - `kingdom`, `phylum`, `class`, `order`, `family`, `genus`, `scientificName`, `acceptedScientificName`, `taxonKey`, `higherClassification`, `verbatimScientificName`, `typeStatus` (que contém o nome);
   - `identifiedBy`, possivelmente (especialistas por grupo);
   - qualquer texto livre de etiqueta que contenha nomes.
   - "Taxonomia" como entrada do VLM só faz sentido se o alvo for um nível **inferior** ao fornecido (por exemplo, dado o filo, prever a classe), e isso deve ser declarado como tarefa condicional.
2. **Era geológica.** É legítima como prior, mas pode carregar informação circular: em bioestratigrafia, a idade é atribuída por fósseis-guia. Recomenda-se reportar:
   - (i) só imagem;
   - (ii) só metadados, por exemplo regressão logística ou árvore sobre era + localidade, que mede quanto o rótulo é previsível sem olhar a imagem;
   - (iii) imagem + metadados.
   - Se (ii) já for alto, o ganho de (iii) deve ser interpretado com cautela.
3. **Campos de coleção/catálogo.** Prefixos de `catalogNumber`, `collectionCode`, `datasetKey`, `recordedBy`, `institutionCode` e `eventDate` podem codificar a subcoleção ou o curador por grupo taxonômico, o que os torna proxies do rótulo. É preciso testar a importância desses campos ou excluí-los.
4. **Rótulos faltantes (~63% sem filo).** Os registros sem rótulo não devem ser usados para avaliação. Se forem usados em semi-supervisão ou pseudo-rotulagem, nenhum espécime de teste pode entrar no conjunto pseudo-rotulado.
5. **Pré-treino.** VLMs/BioCLIP pré-treinados em EOL/GBIF/iNat podem já ter visto imagens do próprio MNHN (contaminação de pré-treino). Isso deve ser mencionado como limitação. Se possível, checar duplicatas por hash perceptual contra TreeOfLife-10M, cujos metadados de origem estão disponíveis.

### Gaps
- Não foi encontrado trabalho específico que quantifique vazamento por metadados taxonômicos/estratigráficos em classificação de fósseis. As recomendações acima são inferências a partir de literatura geral.

---

## Q3. Desbalanceamento de classes / cauda longa em biodiversidade, e métricas

### Takeaway
Os métodos padrão são:
- reponderação por número efetivo (class-balanced loss);
- focal loss;
- margens dependentes da classe (LDAM);
- ajuste de logits pelo prior de classe;
- desacoplamento representação/classificador.

Os dois últimos são simples, baratos e fortes como baseline. Para avaliação, a prática dos desafios de biodiversidade (Herbarium/FGVC no Kaggle) é usar **macro-F1**, complementado por balanced accuracy (= recall médio por classe) e métricas por classe. A acurácia global sozinha é enganosa com proporções de 170:1, como Gastropoda vs Scaphopoda.

### Cited Findings
- [M] Van Horn, G., Mac Aodha, O., Song, Y., Cui, Y., Sun, C., Shepard, A., Adam, H., Perona, P., Belongie, S. (2018). "The iNaturalist Species Classification and Detection Dataset". CVPR 2018. arXiv:1707.06642.
  - Mostra a cauda longa natural em biodiversidade e o desempenho muito pior nas classes raras. [arXiv](https://arxiv.org/abs/1707.06642)
- [M] Lin, T.-Y., Goyal, P., Girshick, R., He, K., Dollár, P. (2017). "Focal Loss for Dense Object Detection". ICCV 2017. arXiv:1708.02002. [arXiv](https://arxiv.org/abs/1708.02002)
- [M] Cui, Y., Jia, M., Lin, T.-Y., Song, Y., Belongie, S. (2019). "Class-Balanced Loss Based on Effective Number of Samples". CVPR 2019. arXiv:1901.05555.
  - Peso por classe ∝ (1-β)/(1-β^n), com experimentos em iNaturalist 2017/2018. [arXiv](https://arxiv.org/abs/1901.05555)
- [M] Cao, K., Wei, C., Gaidon, A., Arechiga, N., Ma, T. (2019). "Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss" (LDAM-DRW). NeurIPS 2019. arXiv:1906.07413. [arXiv](https://arxiv.org/abs/1906.07413)
- [M] Kang, B., Xie, S., Rohrbach, M., Yan, Z., Gordo, A., Feng, J., Kalantidis, Y. (2020). "Decoupling Representation and Classifier for Long-Tailed Recognition". ICLR 2020. arXiv:1910.09217.
  - Treinar a representação com amostragem por instância e depois re-treinar só o classificador com amostragem balanceada (cRT) ou normalizar os pesos (τ-norm).
  - Avaliado em ImageNet-LT, Places-LT e iNaturalist 2018. [arXiv](https://arxiv.org/abs/1910.09217)
- [M] Menon, A. K., Jayasumana, S., Rawat, A. S., Jain, H., Veit, A., Kumar, S. (2021). "Long-tail learning via logit adjustment". ICLR 2021. arXiv:2007.07314.
  - Subtrai τ·log π_y dos logits, pós-hoc ou dentro da loss, o que é consistente para o erro balanceado.
  - É o baseline mais barato para o projeto. [arXiv](https://arxiv.org/abs/2007.07314)
- [M] Os desafios Herbarium do FGVC/Kaggle (2019-2022) usaram macro-F1 como métrica oficial, justamente pela cauda longa. Ver de Lutio, R. et al. (2022) e Park, D. S. et al. (2024), "The Herbarium 2021 Half-Earth Challenge dataset and machine learning competition", Frontiers in Plant Science, DOI 10.3389/fpls.2021.787127. Autoria e ano a conferir. [DOI](https://doi.org/10.3389/fpls.2021.787127)
- [V] Em Liu et al. (2023), os clados com poucas amostras ou morfologia variável (incluindo Bryozoa) tiveram acurácia abaixo de 0,80, contra média de 0,90. É evidência direta de que a média global mascara classes minoritárias em fósseis. [Cambridge](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD)

### Inferences
- **Métricas recomendadas para o projeto:**
  - macro-F1 (principal);
  - balanced accuracy, que é o macro-recall;
  - acurácia top-1 global, apenas como referência;
  - F1 e recall por classe, numa tabela;
  - matriz de confusão normalizada por linha;
  - opcionalmente, AUC-PR por classe (one-vs-rest), mais informativa que ROC-AUC sob desbalanceamento extremo.
- Reportar média ± desvio em várias sementes ou folds, porque classes com ~78 espécimes (Scaphopoda) terão poucos exemplos de teste. Considerar intervalos por bootstrap no nível do espécime.
- Ordem sugerida de baselines: CE simples → CE + logit adjustment pós-hoc → class-balanced/focal → cRT (decoupling). Todos rodam sobre o mesmo backbone/VLM.

### Gaps
- Não foi encontrado estudo comparativo dessas perdas especificamente em imagens de fósseis.

---

## Q4. Classificação hierárquica / perdas sensíveis à taxonomia

### Takeaway
"Making Better Mistakes" (Bertinetto et al. 2020) formalizou duas coisas: a severidade do erro, medida pela altura do ancestral comum mais baixo (LCA), e as perdas hierárquicas (hierarchical cross-entropy e soft labels). Trabalhos posteriores mostraram que boa parte do ganho pode ser obtida no teste, sem custo de treino. Para filo → classe, a hierarquia é rasa (2 níveis), então o mais útil é:
- uma cabeça multi-nível ou condicional;
- consistência hierárquica nas predições;
- a métrica de severidade de erro, além da acurácia por nível.

### Cited Findings
- [M] Bertinetto, L., Mueller, R., Tertikas, K., Samangooei, S., Lord, N. A. (2020). "Making Better Mistakes: Leveraging Class Hierarchies with Deep Networks". CVPR 2020. arXiv:1912.09393.
  - Propõe a hierarchical cross-entropy (HXE) e soft labels, além das métricas "mistake severity" e "average hierarchical distance @k".
  - Testado em tieredImageNet-H e iNaturalist'19-H. [arXiv](https://arxiv.org/abs/1912.09393)
- [M] Karthik, S., Prabhu, A., Dokania, P. K., Gandhi, V. (2021). "No Cost Likelihood Manipulation at Test Time for Making Better Mistakes in Deep Networks". ICLR 2021. arXiv:2104.00795.
  - Usa a regra de decisão de risco Bayesiano mínimo sobre um classificador comum e reduz a severidade dos erros sem retreino. [arXiv](https://arxiv.org/abs/2104.00795)
- [M] Chang, D., Pang, K., Zheng, Y., Ma, Z., Song, Y.-Z., Guo, J. (2021). "Your 'Flamingo' is My 'Bird': Fine-Grained, or Not". CVPR 2021. arXiv:2011.09040.
  - Classificação multi-granularidade com cabeças por nível. [arXiv](https://arxiv.org/abs/2011.09040)
- [M] Valmadre, J. (2022). "Hierarchical classification at multiple operating points". NeurIPS 2022. arXiv:2210.10929. [arXiv](https://arxiv.org/abs/2210.10929)
- [M] Redmon, J., Farhadi, A. (2017). "YOLO9000: Better, Faster, Stronger". CVPR 2017. Introduz a softmax hierárquica e condicional sobre a WordTree (anterior a 2018). [arXiv](https://arxiv.org/abs/1612.08242)
- [M] Elhamod, M., Diamond, K. M., Maga, A. M., et al. (2022). "Hierarchy-guided neural network for species classification". Methods in Ecology and Evolution 13(3):642-652. DOI 10.1111/2041-210X.13768.
  - Aplicação em peixes. Conferir números. [DOI](https://doi.org/10.1111/2041-210X.13768)
- [V] Em BioCLIP, o texto com a taxonomia completa gerou embeddings que respeitam a árvore da vida. É evidência de que supervisão hierárquica via texto funciona em VLMs. [arXiv](https://arxiv.org/abs/2311.18803)

### Inferences
- Para filo → classe no MNHN, há três desenhos possíveis:
  - (a) duas cabeças (filo e classe) com perda somada, e predição de classe mascarada pelo filo predito (consistência);
  - (b) um classificador condicional por filo, em que cada filo tem a sua cabeça de classes. Isso lida bem com Mollusca → Gastropoda/Bivalvia/Cephalopoda/Scaphopoda...;
  - (c) HXE ou soft labels sobre a árvore filo-classe.
- O desenho (b) permite usar os registros que só têm filo (a parte rotulada dos 37%) para treinar a cabeça de filo.
- Reportar: acurácia e macro-F1 por nível, taxa de inconsistência hierárquica, e severidade do erro. Por exemplo, a fração de erros de classe que caem dentro do filo correto.

### Gaps
- Não foram verificadas nesta sessão as magnitudes de ganho de HXE e soft labels. Os papers sugerem que a acurácia top-1 tende a cair ligeiramente enquanto a severidade melhora, mas isso precisa ser conferido.

---

## Q5. Vazamento por divisão de dados, duplicatas, viés de coleção/fundo e atalhos em imagens de museu

### Takeaway
Três pontos sustentam a recomendação de divisão no nível do espécime, e também por grupo (localidade, lote de digitalização) quando possível:
- Imagens múltiplas do mesmo espécime e quase-duplicatas inflam a acurácia quando ficam em lados diferentes da divisão.
- Modelos de visão aprendem o contexto (fundo, câmera, local) em vez do objeto.
- Imagens de museu contêm elementos não biológicos (etiquetas, escalas, cartas de cor) que funcionam como atalhos.

### Cited Findings
- [M] Beery, S., Van Horn, G., Perona, P. (2018). "Recognition in Terra Incognita". ECCV 2018. arXiv:1807.04975.
  - Em armadilhas fotográficas, o desempenho cai fortemente em locais não vistos no treino. Os modelos exploram o fundo e o contexto do local.
  - Recomenda avaliação em "cis" (locais vistos) vs "trans" (locais novos). [arXiv](https://arxiv.org/abs/1807.04975)
- [M] Barz, B., Denzler, J. (2020). "Do We Train on Test Data? Purging CIFAR of Near-Duplicates". Journal of Imaging 6(6):41. DOI 10.3390/jimaging6060041.
  - Cerca de 3,3% (CIFAR-10) e 10% (CIFAR-100) das imagens de teste têm quase-duplicatas no treino, e removê-las reduz a acurácia reportada. Conferir os percentuais. [DOI](https://doi.org/10.3390/jimaging6060041)
- [M] Roberts, D. R., Bahn, V., Ciuti, S., et al. (2017). "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure". Ecography 40(8):913-929. DOI 10.1111/ecog.02881.
  - Referência ecológica padrão para validação cruzada em blocos e grupos. [DOI](https://doi.org/10.1111/ecog.02881)
- [V] Herbários e atalhos:
  - Um trabalho em Applications in Plant Sciences (recebido em 2024, publicado em 2025) afirma que etiquetas, barras de escala, paletas de cor e notas são "ruído visual" que pode induzir *shortcut learning*. Também relata que o papel de montagem escurece com o tempo até se parecer com o próprio espécime.
  - Trabalhos relacionados detectam esses elementos (YOLOv7 com atenção, ~99%; YOLOv5 de Thompson et al. 2023) ou segmentam o primeiro plano (SAM2 + YOLOv10).
  - Fontes: [IRD 2025](https://horizon.documentation.ird.fr/exl-doc/pleins_textes/2025-03/010092750.pdf); [IRD 2026](https://horizon.documentation.ird.fr/exl-doc/pleins_textes/2026-01/010095889.pdf)
- [V] Um estudo de 2018 cortou etiquetas e barras de cor para impedir que a rede aprendesse pelos caracteres das notas. [arXiv 1803.07892](https://arxiv.org/pdf/1803.07892)
- [V] Carranza-Rojas e colegas (2020) usaram máscaras por pixel para separar tecido vegetal de etiquetas e barras de cor. [PMC7328659](https://pmc.ncbi.nlm.nih.gov/articles/PMC7328659)
- [V] Há detecção de cartas de cor para normalização de cor em exsicatas. [PMC7073326](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7073326/)
- [V] Uma revisão sistemática de visão computacional em herbário (2021) lista os componentes adicionados na digitalização (código de barras, carta de cor, escala, etiquetas, envelope). [arXiv 2104.08732](https://arxiv.org/pdf/2104.08732)
- [M] Schuettpelz, E. et al. (2017). "Applications of deep convolutional neural networks to digitized natural history collections". Biodiversity Data Journal 5:e21139. DOI 10.3897/BDJ.5.e21139.
  - O classificador detectava amostras tratadas com mercúrio, um artefato de preparação, com ~90% de acurácia. Bom exemplo de sinal "não morfológico". Conferir o número.
  - [PMC5680669](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5680669/)
- [M] Geirhos et al. (2020): referência conceitual para atalhos. [DOI](https://doi.org/10.1038/s42256-020-00257-z)

### Inferences
Inferências aplicadas a fotos de fósseis do MNHN:

1. **Divisão por espécime (GroupKFold / StratifiedGroupKFold com grupo = `occurrenceID`/`catalogNumber`).** Todas as fotos de um espécime vão para o mesmo fold. Estratificar pelo rótulo para garantir que Scaphopoda (78) apareça no teste. A predição por espécime deve agregar as fotos (média de logits) e ser reportada no nível do espécime.
2. **Quase-duplicatas entre espécimes.** Lotes do mesmo tipo, fotos repetidas sob catálogos diferentes, ou moldes e réplicas podem existir. Fazer deduplicação por hash perceptual (pHash/dHash) ou por similaridade de embedding (CLIP/DINOv2) com limiar, e agrupar duplicatas antes de dividir.
3. **Atalhos específicos de fotos de museu.** São eles: régua/escala, etiqueta com número de catálogo ou nome escrito, cor do fundo, iluminação, câmera ou sessão fotográfica (EXIF) e moldura. Se a sessão de digitalização correlacionar com a subcoleção (por exemplo, todos os briozoários fotografados num mesmo lote e fundo), a rede aprende o fundo.
   - Mitigações: (i) recortar ou segmentar o espécime, com detecção de etiqueta/escala ou SAM; (ii) testes de sanidade com mapas de saliência (Grad-CAM) e com o espécime mascarado (só fundo), onde acurácia acima do acaso indica atalho; (iii) divisão por grupo de lote/data de digitalização ou por localidade, à la "Terra Incognita", como avaliação OOD complementar.
4. **Divisão por instituição.** Como o conjunto vem de uma única instituição (MNHN), a generalização para outros museus não é testável internamente. Deve ser declarada como limitação, ou testada num conjunto externo pequeno, como fósseis de outra instituição no GBIF.

### Gaps
- Não foi encontrado estudo que quantifique atalhos de fundo, escala ou etiqueta especificamente em fotos de fósseis de museu.
- Não foi verificada a acurácia exata do experimento de mercúrio de Schuettpelz et al.

---

## Q6. Reprodutibilidade e padrões de reporte para ML com dados de biodiversidade (DOI de download GBIF, data papers)

### Takeaway
A norma do GBIF é citar o DOI do download de ocorrências (formato `GBIF.org (data) GBIF Occurrence Download https://doi.org/10.15468/dl.xxxxxx`). Quando os dados são filtrados ou compostos depois do download, registra-se um "derived dataset" com DOI próprio. Para ML, combinam-se checklists de vazamento e reporte (REFORMS, model info sheets) com documentação de dataset (datasheets) e de modelo (model cards).

### Cited Findings
- [V parcial] A página oficial de citação do GBIF (https://www.gbif.org/citation-guidelines) retornou HTTP 403 no fetch, então o conteúdo não foi verificado nesta sessão.
- [M] Pelo conhecimento prévio da página oficial:
  - (i) cada download gera um DOI (prefixo 10.15468/dl.), que deve ser citado;
  - (ii) dados filtrados ou recombinados (por exemplo, subconjunto com imagens, deduplicado) podem receber DOI via o serviço de "derived datasets" do GBIF;
  - (iii) é preciso respeitar as licenças CC0, CC BY e CC BY-NC por registro, e as imagens de mídia podem ter licença própria, distinta da do registro.
  - Fonte a conferir: [GBIF citation guidelines](https://www.gbif.org/citation-guidelines); [derived datasets](https://www.gbif.org/derived-dataset/about)
- [V] Kapoor e Narayanan (2023), Patterns: "model info sheets" para documentar divisão e features. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)
- [M] Kapoor et al. (2024), REFORMS, Science Advances. [DOI](https://doi.org/10.1126/sciadv.adk3452)
- [M] Gebru, T. et al. (2021). "Datasheets for Datasets". Communications of the ACM 64(12):86-92. DOI 10.1145/3458723. [DOI](https://doi.org/10.1145/3458723)
- [M] Mitchell, M. et al. (2019). "Model Cards for Model Reporting". FAT* 2019. DOI 10.1145/3287560.3287596. [DOI](https://doi.org/10.1145/3287560.3287596)
- [M] Wieczorek, J. et al. (2012). "Darwin Core: An Evolving Community-Developed Biodiversity Data Standard". PLoS ONE 7(1):e29715. DOI 10.1371/journal.pone.0029715.
  - Padrão dos campos usados como metadados. [DOI](https://doi.org/10.1371/journal.pone.0029715)
- [M] Pichler, M., Hartig, F. (2023). "Machine learning and deep learning, A review for ecologists". Methods in Ecology and Evolution 14(4):994-1016. DOI 10.1111/2041-210X.14061.
  - Discute validação e boas práticas em ecologia. [DOI](https://doi.org/10.1111/2041-210X.14061)
- [V] Bons exemplos de disponibilização em fósseis:
  - Liu et al. (2023) arquivou as URLs das imagens no Zenodo (DOI 10.5281/zenodo.6333970) e as tabelas no Dryad (DOI 10.5061/dryad.51c59zwb0). [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.51c59zwb0)
  - SINR disponibiliza código para recriar os resultados. [GitHub](https://github.com/elijahcole/sinr)

### Inferences
Checklist sugerido para o artigo do projeto:
- DOI do download GBIF, com a data, os filtros (o predicado da API de download) e a taxonomia de referência. O commit recente declara Catalogue of Life como taxonomia do download, e isso deve aparecer no texto, porque a classificação superior (filo/classe) depende do backbone taxonômico usado.
- DOI de derived dataset para o subconjunto final, com imagens e deduplicado.
- Arquivo de divisões (IDs de espécime por fold) publicado junto com o código.
- Hash/versão do modelo pré-treinado (BioCLIP/VLM) e prompts exatos.
- Lista explícita de campos de metadados usados como entrada e dos excluídos (anti-vazamento).
- Licenças das mídias.
- Seeds e intervalos de confiança.

### Gaps
- Não foi possível ler a página oficial de citação do GBIF (403). Conferir o texto e o formato exatos antes de citar.
- Não foi encontrado padrão de reporte específico para "ML sobre dados GBIF" além das diretrizes gerais de citação.
