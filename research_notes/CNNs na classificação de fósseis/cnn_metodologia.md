# Práticas metodológicas de CNNs em paleontologia e em imagens de espécimes de história natural (2015-2026)

Convenção: [verificado] = conteúdo lido no texto completo ou na página do artigo durante esta pesquisa; [a verificar] = obtido apenas de snippet de busca, resumo secundário ou memória, conferir antes de citar números.

Referências principais usadas (lista consolidada):
- Liu, X., Jiang, S., Wu, R., Shu, W., Hou, J., Sun, Y., Sun, J., Chu, D., Wu, Y., Song, H. (2023, online 2022). Automatic taxonomic identification based on the Fossil Image Dataset (>415,000 images) and deep convolutional neural networks. Paleobiology 49(1): 1-22. https://doi.org/10.1017/pab.2022.14 [verificado]
- Yu, C., Qin, F., Watanabe, A., Yao, W., Li, Y., Qin, Z., Liu, Y., Wang, H., Jiangzuo, Q., Hsiang, A. Y., Ma, C., Rayfield, E., Benton, M. J., Xu, X. (2024). Artificial intelligence in paleontology. Earth-Science Reviews 252: 104765. https://doi.org/10.1016/j.earscirev.2024.104765 (PDF: https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf) [verificado]
- Marchant, R., Tetard, M., Pratiwi, A., Adebayo, M., de Garidel-Thoron, T. (2020). Automated analysis of foraminifera fossil records by image classification using a convolutional neural network. Journal of Micropalaeontology 39: 183-202. https://doi.org/10.5194/jm-39-183-2020 [verificado]
- Hou, C., Lin, X., Huang, H., Xu, S., Fan, J., Shi, Y., Lv, H. (2023). Fossil image identification using deep learning ensembles of data augmented multiviews. Methods in Ecology and Evolution 14: 3020-3034. arXiv: https://arxiv.org/abs/2302.08062 [verificado para autores, venue e método; números a verificar]
- Liu, X., Song, H. (2020). Automatic identification of fossils and abiotic grains during carbonate microfacies analysis using deep convolutional neural networks. Sedimentary Geology (aceito). arXiv: https://arxiv.org/abs/2009.11429 [verificado no arXiv; volume/DOI do periódico a verificar]
- Hsiang, A. Y., et al. (2019). Endless Forams: >34,000 modern planktonic foraminiferal images for taxonomic training and automated species recognition using convolutional neural networks. Paleoceanography and Paleoclimatology 34: 1157-1177. https://doi.org/10.1029/2019PA003612 [verificado para referência; números parcialmente a verificar]
- Carranza-Rojas, J., Goëau, H., Bonnet, P., Mata-Montero, E., Joly, A. (2017). Going deeper in the automated identification of Herbarium specimens. BMC Evolutionary Biology 17: 181. https://doi.org/10.1186/s12862-017-1014-z [verificado]
- Schuettpelz, E., Frandsen, P. B., Dikow, R. B., et al. (2017). Applications of deep convolutional neural networks to digitized natural history collections. Biodiversity Data Journal 5: e21139. https://doi.org/10.3897/BDJ.5.e21139 [a verificar; nota: é Biodiversity Data Journal, não Applications in Plant Sciences]
- Valan, M., Makonyi, K., Maki, A., Vondráček, D., Ronquist, F. (2019). Automated taxonomic identification of insects with expert-level accuracy using effective feature transfer from convolutional networks. Systematic Biology 68(6): 876-895. https://doi.org/10.1093/sysbio/syz014 [verificado via resumo PMC/PubMed]
- Hussein, B. R., Malik, O. A., Ong, W.-H., Slik, J. W. F. (2022). Applications of computer vision and machine learning techniques for digitized herbarium specimens: A systematic literature review. Ecological Informatics 69: 101641. https://doi.org/10.1016/j.ecoinf.2022.101641 (preprint: https://arxiv.org/abs/2104.08732) [a verificar: DOI e conteúdo detalhado não lidos]
- Buda, M., Maki, A., Mazurowski, M. A. (2018). A systematic study of the class imbalance problem in convolutional neural networks. Neural Networks 106: 249-259. https://doi.org/10.1016/j.neunet.2018.07.011 (arXiv: https://arxiv.org/abs/1710.05381) [a verificar: conteúdo visto só em snippet]

## 1. Treino do zero vs transfer learning (ImageNet), fine-tuning parcial vs total, extração de features + SVM

### Takeaway
Em quase todos os estudos com fósseis e espécimes, a inicialização ImageNet supera o treino do zero quando a rede é grande e o fine-tuning é feito (ganhos de cerca de 7 a 13 pontos de top-1 em herbário; congelar a metade rasa foi cerca de 7% melhor que fine-tuning total no FID). Porém há um contraexemplo importante e diretamente relevante ao projeto: em foraminíferos, uma CNN compacta treinada do zero (com augmentation) superou ResNet50 ImageNet usado como extrator congelado, o que mostra que "transfer vs scratch" depende de como o transfer é feito (congelado vs fine-tuned) e do domínio visual.

### Cited Findings
- Liu et al. (2023, FID, 415.339 imagens, 50 clados): pesos pré-treinados no ImageNet superaram inicialização aleatória; a melhor configuração congelou a metade rasa da rede e treinou a metade profunda, cerca de 7% mais eficaz que fine-tuning de toda a rede; fine-tuning total usou learning rate pequena; arquiteturas Inception-v4, Inception-ResNet-v2 e PNASNet-5-large; 14 ensaios de hiperparâmetros; Adam, BN e dropout 0,8; 40 épocas, 40 a 100 h conforme o número de camadas treinadas [verificado] | Fonte: [Liu et al. 2023, Paleobiology](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD)
- Liu et al. (2023): melhor modelo Inception-ResNet-v2 com 0,90 top-1 e 0,97 top-3; Inception-v4 0,89/0,96; PNASNet 0,88/0,96 (diferenças pequenas entre arquiteturas) [verificado] | Fonte: [Liu et al. 2023](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD)
- Efeito do tamanho do dataset no FID: subconjunto reduzido (1.200 imagens de treino por classe) caiu de 0,90 para 0,83 de top-1 [verificado] | Fonte: [Liu et al. 2023](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD)
- Yu et al. (2024) resumem que, no FID, modelos pré-treinados no ImageNet tiveram bom desempenho apesar da grande diferença entre ImageNet e fósseis [verificado] | Fonte: [Yu et al. 2024, Earth-Science Reviews](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Marchant et al. (2020), Endless Forams (35 espécies): ResNet50 ImageNet como extrator congelado + cauda densa treinável obteve 81,8% (cor, 224x224); melhor transfer com camadas cíclicas 87,2% (416x416); melhor rede treinada integralmente foi uma CNN compacta própria (Base-Cyclic, 16 filtros, 128x128 em tons de cinza) com 90,3%, cerca de 3 pontos acima dos 87,4% de Hsiang et al. (2019, VGG transfer) [verificado] | Fonte: [Marchant et al. 2020, J. Micropalaeontology](https://jm.copernicus.org/articles/39/183/2020/)
- Marchant et al. (2020): o artigo não declara explicitamente a inicialização das redes "full" (ResNet18, Base-Cyclic); o transfer foi usado sem augmentation, enquanto as redes completas tiveram augmentation, o que confunde a comparação [verificado] | Fonte: [Marchant et al. 2020](https://jm.copernicus.org/articles/39/183/2020/)
- Carranza-Rojas et al. (2017), herbário, GoogLeNet modificada (BN + PReLU): H255 (255 espécies, 11.071 imagens) aleatório 0,585 top-1 vs ImageNet 0,703 (+11,8 pontos); H1K (1.204 espécies, 253.733 imagens) aleatório 0,726 vs ImageNet 0,796 (+7,0 pontos). O ganho do transfer diminui com dataset maior [verificado] | Fonte: [Carranza-Rojas et al. 2017, BMC Evol Biol](https://pmc.ncbi.nlm.nih.gov/articles/PMC5553807)
- Carranza-Rojas et al. (2017): ImageNet + pré-treino em herbário de outra região (H1K) melhorou H255 em +4,1 pontos top-1 sobre ImageNet sozinho (0,745 vs 0,703); pré-treino só em H1K igualou ImageNet; pré-treino em herbário prejudicou transferência para fotos de campo (PlantCLEF: -6,1 pontos top-1). ImageNet foi a melhor inicialização em todos os experimentos [verificado] | Fonte: [Carranza-Rojas et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5553807)
- Valan et al. (2019): features intermediárias e de alto nível do VGG16 (ImageNet) + SVM linear: >92% em 884 imagens de face de Diptera (11 famílias), >96% em 2.936 imagens de Coleoptera (14 famílias); 97% em Oxythyrea (339 imagens, 3 espécies), superando um especialista; 98,6% em larvas de Plecoptera (3.845 imagens, 9 espécies); nível de especialista com cerca de 100 imagens ou menos por classe [verificado via resumo] | Fonte: [Valan et al. 2019, Systematic Biology](https://pmc.ncbi.nlm.nih.gov/articles/PMC6802574)
- Wang et al. (Biology, 2022/2023, microfósseis): ResNet34 pré-treinada no ImageNet com camadas baixas congeladas e camadas altas retreinadas; alegam alta acurácia com poucas imagens [a verificar] | Fonte: [MDPI Biology 12(1):16](https://mdpi.com/2079-7737/12/1/16)
- Liu et al. (2020, conodontes, Frontiers in Earth Science?): transfer learning mais favorável que treino do zero; redes mais profundas não melhoraram necessariamente a acurácia [a verificar; referência exata não confirmada] | Fonte: [Frontiers in Earth Science 10.3389/feart.2022.1046327](https://frontiersin.org/journals/earth-science/articles/10.3389/feart.2022.1046327/full)
- Yu et al. (2024): Xu et al. (2020) compararam SIFT + K-means + SVM com CNNs clássicas em microfósseis e os métodos tradicionais foram "esmagadoramente" melhores, em parte pela presença de imagens de rochas abióticas; Yu et al. argumentam que datasets pequenos não bastam para otimizar milhões de parâmetros e que CNNs podem ser superadas por métodos mais simples em dados esparsos e fragmentários [verificado] | Fonte: [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Liu & Song (2020), microfácies carbonáticas (30.815 imagens, 22 grupos de fósseis e grãos abióticos): transfer ImageNet, Inception-ResNet-v2 até 95% top-1 e 99% top-3; precisão menor (0,88) para grupos morfologicamente parecidos (bivalves, braquiópodes, ostracodes) [verificado no arXiv] | Fonte: [Liu & Song 2020](https://arxiv.org/abs/2009.11429)

### Inferences
- Para o projeto MNHN, a hipótese a priori é que EfficientNet/ConvNeXt com fine-tuning superem a CNN de 3 blocos, com margem provavelmente maior nas classes raras e em Mollusca; mas Marchant et al. mostram que uma CNN pequena e bem aumentada pode competir com transfer congelado. Vale reportar ambos os modos de transfer (feature extraction congelada e fine-tuning parcial/total) para tornar a comparação justa.
- O resultado de Carranza-Rojas sugere que o ganho do transfer encolhe com o aumento de dados; com datasets na ordem de milhares de imagens (como o MNHN), espera-se ganho na faixa de vários pontos percentuais, não marginal.
- O baseline "features ImageNet + SVM/regressão logística" (Valan et al.) é barato e serve como terceiro ponto de comparação.

### Gaps
- Não encontrei estudo com fósseis macro (conchas, moluscos) que compare sistematicamente CNN do zero vs transfer em vários tamanhos de dataset (curva de aprendizado).
- Não confirmei o ensaio exato de congelamento em Liu et al. (quais blocos, valores absolutos) além do "cerca de 7%".
- Nenhum estudo fóssil encontrado usa EfficientNet ou ConvNeXt com comparação controlada contra CNNs simples.

## 2. Resolução de entrada, augmentation, remoção de fundo/recorte, fusão multi-view ou multi-imagem, TTA

### Takeaway
As resoluções usadas vão de 64-128 px (microfósseis em cinza) a 299-416 px (macro e transfer); augmentation geométrica e fotométrica é padrão; recorte de fundo é comum mas raramente testado em ablação; fusão de vistas (original, cinza, esqueleto) melhora mais quando há poucos dados. Não encontrei estudos fósseis com fusão de múltiplas fotos do mesmo espécime nem TTA avaliado.

### Cited Findings
- Liu et al. (2023): entrada 299x299 (Inception) e 331x331 (PNASNet); imagens armazenadas com no máximo 512 px; augmentation com ruído aleatório, contraste, cor, brilho, recorte aleatório cobrindo 0,4 a 1 da imagem (0,65 a 1 em um experimento), rotação e redimensionamento; fundos extensos recortados manualmente [verificado] | Fonte: [Liu et al. 2023](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD)
- Marchant et al. (2020): transfer em 224x224 cinza, testado até 416x416 em cor (maior resolução melhorou o transfer, 81,8% a 87,2% com camadas cíclicas); CNN compacta em 128x128 cinza (64x64 também testado); augmentation das redes completas: rotação 0-360 graus, ganho de brilho (0,8/1,0/1,2), gama (0,5/1,0/2,0), zoom (0,9/1,0/1,1); camadas cíclicas para invariância a rotações de 90 graus [verificado] | Fonte: [Marchant et al. 2020](https://jm.copernicus.org/articles/39/183/2020/)
- Carranza-Rojas et al. (2017): imagens normalizadas para 256x256 e recortes de 224x224 no treino (augmentation padrão do Caffe); folhas de herbário inteiras sem remoção de rótulos [verificado] | Fonte: [Carranza-Rojas et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5553807)
- Hou et al. (2023): framework multiview com vistas Original, Gray e Skeleton (OGS), um modelo base por vista e votação suave; 2.400 imagens de fusulinídeos (16 gêneros, 150 por gênero); OGS supera baselines de vista única e é superior ou comparável a OOO (três modelos na mesma vista original), com ganhos maiores quando os dados de treino diminuem; maior concordância com rótulos originais e com reidentificação de dois especialistas [verificado no resumo; números absolutos a verificar] | Fonte: [Hou et al. 2023, arXiv](https://arxiv.org/abs/2302.08062)
- Yu et al. (2024) resumem Hou et al.: OGS foi melhor em quase todas as arquiteturas testadas, e mapas de ativação mostram "hot zones" diferentes em cada tipo de imagem [verificado] | Fonte: [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Yu et al. (2024): padronização da aquisição de imagens é crítica porque a caracterização fenotípica é fortemente influenciada por propriedades e qualidade da imagem; alternativa é incluir no treino imagens em ambientes e orientações variadas, com custo [verificado] | Fonte: [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Herbário, AT-ViT (Sedrat et al., arXiv 2608.21067, 2026): ViT de dois ramos (scan bruto + versão segmentada) com ponderação de patches guiada por máscara; sob perturbações de ruído de fundo supera ResNet101 em até +32,32 pontos de acurácia e CrossViT em até +5,07; atenção sobre fundo (IoU_b) cai 27,92 a 31,02 pontos [verificado na página do resumo; preprint não revisado] | Fonte: [Sedrat et al. 2026, arXiv](https://www.alphaxiv.org/abs/2608.21067)

### Inferences
- A entrada de 180x180 do modelo do zero é coerente com a faixa de 128-224 px dos estudos de microfósseis; para macrofósseis com caracteres finos (ornamentação de conchas), Marchant et al. sugerem que aumentar a resolução ajuda o transfer, o que justifica usar a resolução nativa de cada backbone (224 a 380 px) nos baselines.
- Como o MNHN tem várias fotos por espécime (vistas diferentes), agregar predições por espécime (média de probabilidades) é uma extensão natural análoga ao ensemble multiview de Hou et al., mas a literatura fóssil não oferece evidência direta; seria contribuição do trabalho, a reportar como análise adicional.
- Rotação livre (0-360) faz sentido para microfósseis; para fotos de museu com orientação padronizada, rotações pequenas e flips são mais seguras.

### Gaps
- Nenhum estudo fóssil encontrado avalia test-time augmentation.
- Nenhum estudo fóssil encontrado com ablação quantitativa de remoção de fundo/recorte (Liu et al. recortam, mas não medem o efeito).
- Não encontrei estudo que agregue múltiplas fotos do mesmo espécime de museu (fusão multi-imagem por espécime) em fósseis.

## 3. Tratamento de desbalanceamento

### Takeaway
A prática nos trabalhos fósseis é heterogênea e pouco avaliada: pesos de classe inversos à frequência (Marchant et al.), sub e sobreamostragem (Liu et al.) e descarte de classes raras. Não encontrei comparação controlada de focal loss vs class weights vs oversampling em fósseis; a referência geral mais citada (Buda et al. 2018) favorece oversampling.

### Cited Findings
- Marchant et al. (2020): loss ponderada inversamente ao tamanho da classe (média geométrica das contagens dividida pela contagem da classe), pesos limitados entre 0,1 e 10; classes com menos de 40 imagens descartadas [verificado] | Fonte: [Marchant et al. 2020](https://jm.copernicus.org/articles/39/183/2020/)
- Marchant et al. (2020): mesmo com pesos, classes difíceis tiveram recall baixo (Neogloboquadrina incompta 39,3%, Orbulina universa 47,4% no conjunto MD97-2138, acurácia global 90,7%), o que mostra que acurácia global esconde falhas por classe [verificado] | Fonte: [Marchant et al. 2020](https://jm.copernicus.org/articles/39/183/2020/)
- Liu et al. (2023): no dataset reduzido, subamostragem aleatória das classes majoritárias; sobreamostragem aleatória apenas para fósseis de serpentes (expandida para 1.200 imagens) [verificado] | Fonte: [Liu et al. 2023](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD)
- Hou et al. (2023): ganhos do ensemble multiview maiores com menos dados de treino e conjuntos menos desbalanceados, segundo resumo de busca [a verificar] | Fonte: [Hou et al. 2023](https://arxiv.org/pdf/2302.08062v3.pdf)
- Yu et al. (2024): CNNs "normalmente precisam" de datasets grandes e balanceados; dados paleontológicos são intrinsecamente esparsos e fragmentários [verificado] | Fonte: [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Buda et al. (2018), estudo geral (MNIST, CIFAR-10, ImageNet): oversampling foi o método dominante em quase todos os cenários e não causou overfitting em CNNs; razão ideal de undersampling depende do grau de desbalanceamento; thresholding por priors também avaliado [a verificar] | Fonte: [Buda et al. 2018, arXiv](https://arxiv.org/abs/1710.05381)

### Inferences
- O uso de class weights no modelo do MNHN tem precedente direto em Marchant et al.; vale considerar limitar os pesos (clipping) dado o desbalanceamento de até 170:1, como eles fizeram (0,1 a 10).
- Como a literatura fóssil não compara estratégias, uma pequena ablação (sem pesos, com pesos, oversampling) seria contribuição útil; reportar macro-F1 e recall por classe é obrigatório para tornar visível o efeito.

### Gaps
- Não encontrei artigo fóssil que use ou avalie focal loss.
- Não encontrei comparação controlada de estratégias de desbalanceamento em imagens de museu.

## 4. Explicabilidade e shortcut learning

### Takeaway
Grad-CAM, guided Grad-CAM, mapas de features e t-SNE/UMAP são as ferramentas usuais em fósseis, mas usados de modo qualitativo para mostrar que o modelo "olha" para regiões plausíveis. A evidência mais concreta de risco de atalho vem de herbários (rótulos, carimbos, códigos de barras e cartelas de cor descritos como ruído significativo; métodos que suprimem fundo ganham robustez). Não encontrei documentação explícita de shortcut learning em imagens de fósseis de museu.

### Cited Findings
- Liu et al. (2023): Grad-CAM e guided Grad-CAM destacaram regiões usadas para classificação; mapas de features de camadas do Inception-ResNet-v2; t-SNE (UMAP como checagem) em 40 espécimes de teste por clado agrupou clados relacionados (plantas, vertebrados, microfósseis) [verificado] | Fonte: [Liu et al. 2023](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD)
- Yu et al. (2024): mapas de ativação em fósseis podem fornecer informação antes negligenciada sobre taxonomia e evolução de caracteres; proporção de fósseis completos vs fragmentários influencia muito a taxa de acerto; resultados de CNNs são "frágeis em interpretabilidade" [verificado] | Fonte: [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Liu et al. (2023): menor recall para esponjas (0,52), briozoários (0,63), agnatos (0,77), icnofósseis (0,78) e fragmentos ósseos (0,80); maior para conodontes (0,99), radiolários (0,97) e dentes de tubarão (0,96) [verificado] | Fonte: [Liu et al. 2023](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD)
- Carranza-Rojas et al. (2017): rótulos manuscritos e datilografados, carimbos institucionais, códigos de barras e barras de referência de cor são "fonte significativa de ruído"; recomendam removê-los por pré-processamento como trabalho futuro (não testado) [verificado] | Fonte: [Carranza-Rojas et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5553807)
- Sedrat et al. (2026, preprint): elementos de fundo (rótulos textuais, artefatos de montagem, cartelas de cor) podem induzir shortcut learning; supressão de fundo reduz a atenção no fundo em cerca de 28 a 31 pontos de IoU e aumenta a robustez a ruído de fundo [verificado na página; não revisado por pares] | Fonte: [Sedrat et al. 2026](https://www.alphaxiv.org/abs/2608.21067)
- Schuettpelz et al. (2017): detecção de exsicatas manchadas por mercúrio com 90% e distinção de duas famílias (Lycopodiaceae vs Selaginellaceae) com 96%; descartar as imagens mais difíceis elevou para 94% e 99% [a verificar] | Fonte: [Schuettpelz et al. 2017, Biodiversity Data Journal](https://doaj.org/article/c48fc52b11444671ae24670f76cabb39)

### Inferences
- Fotos de fósseis do MNHN podem conter escalas, etiquetas, cartelas e fundos padronizados por coleção ou lote; se o fundo se correlaciona com o filo (por exemplo, uma subcoleção fotografada com o mesmo setup), o modelo pode aprender o atalho. Recomenda-se Grad-CAM sobre amostras de cada classe e, se possível, uma métrica quantitativa de atenção fora do espécime (análoga ao IoU_b de Sedrat et al.).
- Um teste simples de atalho: avaliar o modelo em imagens com o espécime mascarado (só fundo); acurácia acima do acaso indicaria vazamento pelo fundo.

### Gaps
- Nenhum caso documentado de shortcut learning em fósseis de museu foi encontrado; também não encontrei estudo de gavetas entomológicas com análise de atalhos.
- Uso de occlusion sensitivity em fósseis não foi encontrado.

## 5. Práticas de avaliação e reprodutibilidade

### Takeaway
Divisões aleatórias por imagem predominam (Liu et al.; Marchant et al. 80/20 com 5-fold CV apenas em uma comparação); a divisão por coletor/espécime aparece em herbário (Carranza-Rojas) e em preprints recentes de micro-CT. Comparação com especialistas existe (Valan, Hsiang, Hou, Lallensack), e métricas por classe são reportadas nos melhores trabalhos. A disponibilidade de código e dados é boa nos trabalhos de referência, mas Yu et al. apontam falta de benchmarks comuns.

### Cited Findings
- Liu et al. (2023): divisão aleatória em treino/validação/teste; imagens coletadas por web crawler (Google, Bing) com deduplicação por AntiDupl.NET e checagem manual; métricas macro (recall 0,88 ± 0,08, precisão 0,89 ± 0,07, F1 0,88 ± 0,08), curvas ROC com AUC macro e micro, recall por classe [verificado] | Fonte: [Liu et al. 2023](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD)
- Liu et al. (2023): código e pesos em github.com/XiaokangLiuCUG/Fossil_Image_Dataset; imagens e URLs em Zenodo (https://doi.org/10.5281/zenodo.6333970) e Dryad (https://doi.org/10.5061/dryad.51c59zwb0); modelo web www.ai-fossil.com; licença CC BY-NC-SA 4.0 [verificado] | Fonte: [Liu et al. 2023](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD)
- Marchant et al. (2020): divisão aleatória 80/20; validação cruzada 5-fold somente na comparação de transfer no Endless Forams; resultados por classe em matrizes de confusão; código (ParticleTrieur, https://doi.org/10.5281/zenodo.3996358) e dados (https://doi.org/10.5281/zenodo.3996436) abertos [verificado] | Fonte: [Marchant et al. 2020](https://jm.copernicus.org/articles/39/183/2020/)
- Carranza-Rojas et al. (2017): H255 70/30 e H1K 80/20, separação garantindo que nenhum coletor aparece em treino e teste; teste entre herbários de regiões diferentes (França para Costa Rica) como avaliação externa [verificado] | Fonte: [Carranza-Rojas et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5553807)
- Preprint de micro-CT de foraminíferos (arXiv 2512.00912): divisão estrita por espécime, todas as fatias de um modelo 3D na mesma partição para evitar vazamento; 109.617 fatias 2D de 97 espécimes [a verificar] | Fonte: [arXiv 2512.00912](https://arxiv.org/pdf/2512.00912)
- Hsiang et al. (2019): melhor modelo 87,4% de acerto no conjunto de validação; concordância entre especialistas citada como cerca de 75% (literatura prévia) e, em entrevista, acurácia humana de 70 a 75%; contagem de imagens de treino/validação difere entre fontes (cerca de 24.000 ou 27.000) [a verificar] | Fonte: [Hsiang et al. 2019 PDF](https://eprints.soton.ac.uk/433625/1/Hsiang_et_al_2019_Paleoceanography_and_Paleoclimatology.pdf); [Eos](https://eos.org/articles/nineteen-eighty-forams)
- Valan et al. (2019): comparação direta com especialista (Oxythyrea, 97%, superando o especialista) e com humanos e sistemas anteriores (Plecoptera, 98,6%); dados no Dryad (https://doi.org/10.5061/dryad.20ch6p5) [verificado via resumo] | Fonte: [Valan et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6802574)
- Yu et al. (2024): Lallensack et al. (2022) classificaram pegadas de ornitísquios vs terópodes com VGG-16 em >1.000 silhuetas; o modelo superou especialistas humanos no teste, mas viés amostral e perda de informação 3D para 2D foram problemas [verificado] | Fonte: [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Yu et al. (2024): revisão de >70 estudos; cerca de dois terços são classificação multiclasse e cerca de 80% usam imagens; muitos estudos recentes ainda usam <10^3 imagens; defasagem de cerca de 20 anos em escala de dados (MNIST 1998 vs Endless Forams 2019); falta de benchmarks claros para comparar métodos em tarefas similares; aumento de estudos atribuído à queda da barreira de entrada mais do que a inovação metodológica; dados coletados por crawler ou crowdsourcing podem introduzir vieses [verificado] | Fonte: [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Yu et al. (2024) criticam estudos antigos com conjuntos minúsculos (ex.: Marmo et al. 2006, 200-207 imagens de treino, 5 classes, 97,1%) cujas acurácias altas são pouco confiáveis [verificado] | Fonte: [Yu et al. 2024](https://ahsiang.github.io/pdfs/Yu-etal-2024-EarthSciRev-AIPaleontology.pdf)
- Hussein et al. (2022), revisão sistemática de >50 estudos de visão computacional em exsicatas digitalizadas: aponta dificuldade de comparar e avaliar métodos propostos e propõe benchmarks de detecção/segmentação [a verificar] | Fonte: [Hussein et al., arXiv 2104.08732](https://arxiv.org/abs/2104.08732)
- Pólen fóssil (Lokteva et al., Journal of Micropalaeontology 2026; e Bourel et al. 2020): CNNs treinadas em pólen moderno perdem acurácia em pólen fóssil, ilustrando queda de desempenho fora da distribuição [a verificar] | Fonte: [J. Micropalaeontology 45: 405, 2026](https://jm.copernicus.org/articles/45/405/2026/jm-45-405-2026.pdf)
- Fora da paleontologia, auditoria de colposcopia mostra que um pipeline com AUC 0,91-0,93 em divisão por imagem cai para 0,50-0,55 com divisão por paciente, ilustrando vazamento por múltiplas imagens da mesma unidade [a verificar; submissão NeurIPS 2026, só snippet] | Fonte: [NeurIPS 2026](https://neurips.cc/virtual/2026/180732)

### Inferences
- Como o MNHN tem várias fotos por espécime, a divisão por espécime (GroupShuffleSplit/StratifiedGroupKFold pelo identificador do espécime GBIF) é necessária; a literatura fóssil de referência (Liu, Marchant) usa divisão aleatória por imagem, de modo que o trabalho pode posicionar a divisão por espécime como melhoria metodológica e, se possível, quantificar a diferença entre as duas divisões.
- Reportar macro-F1, recall por classe e matriz de confusão segue a melhor prática (Liu et al., Marchant et al.); publicar código e lista de IDs de ocorrência GBIF segue o padrão de reprodutibilidade dos trabalhos de referência.

### Gaps
- Não encontrei estudo fóssil que quantifique o vazamento de divisão por imagem vs por espécime em fotos 2D de museu.
- Não encontrei levantamento sistemático da proporção de estudos fósseis com código/dados abertos (Yu et al. discutem disponibilidade de dados, mas não fornecem porcentagem que eu tenha localizado).

## 6. Literatura de herbário e entomologia como análogo metodológico

### Takeaway
Os trabalhos de herbário e insetos confirmam: transfer ImageNet vence treino do zero (ganho maior em datasets menores), features congeladas + SVM já atingem nível de especialista com cerca de 100 imagens por classe, e elementos de curadoria (rótulos, cartelas) são fonte reconhecida de ruído e possível atalho.

### Cited Findings
- Carranza-Rojas et al. (2017): ganhos ImageNet sobre aleatório de +11,8 (H255) e +7,0 (H1K) pontos top-1; pré-treino específico de domínio soma +4,1 pontos quando combinado com ImageNet; transferência herbário para fotos de campo é ruim [verificado] | Fonte: [Carranza-Rojas et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5553807)
- Schuettpelz et al. (2017): 90% (mercúrio) e 96% (duas famílias de licófitas) no U.S. National Herbarium; 94% e 99% descartando imagens difíceis [a verificar] | Fonte: [Schuettpelz et al. 2017](https://doaj.org/article/c48fc52b11444671ae24670f76cabb39); [Smithsonian Insider](https://insider.si.edu/2017/12/using-digitized-botany-specimens-ai-excels-simple-curatorial-tasks/)
- Valan et al. (2019): VGG16 + SVM linear, 92% a 98,6% em quatro datasets de insetos, nível de especialista com cerca de 100 imagens por classe ou menos [verificado via resumo] | Fonte: [Valan et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6802574)
- Hussein et al. (2022): revisão sistemática de visão computacional em exsicatas [a verificar] | Fonte: [Hussein et al. 2022 (preprint)](https://arxiv.org/abs/2104.08732)
- Detecção de cartela de cor em exsicatas (ColorNet, 2020): rede para localizar cartelas, ganho de 30% sobre outros métodos, voltado a pós-processamento [a verificar] | Fonte: [PMC7073326](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7073326/)

### Inferences
- A analogia mais útil para o projeto é Carranza-Rojas (escala do ganho do transfer conforme o tamanho do dataset e divisão por coletor) e Valan (baseline linear sobre features congeladas).

### Gaps
- Não localizei números de gavetas entomológicas digitalizadas com análise de atalhos.
- O conteúdo detalhado de Hussein et al. (2022) não foi lido; a atribuição a Applications in Plant Sciences de Schuettpelz et al. no enunciado parece incorreta (o artigo está no Biodiversity Data Journal).
