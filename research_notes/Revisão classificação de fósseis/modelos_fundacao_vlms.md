# Modelos de fundação de visão e VLMs para imagens de biodiversidade e espécimes de história natural (2020-2026)

Escopo: estado da arte relevante para um artigo de mestrado que compara, em fotos de fósseis do MNHN (Paris, via GBIF), (a) linear probes sobre embeddings de DINOv2, CLIP e BioCLIP e (b) VLMs ajustados com metadados textuais (taxonomia, era geológica, localidade), contra baselines CNN/transfer learning.

Legenda de verificação: [V] = verificado nesta pesquisa em fonte primária (arXiv/proceedings/model card); [S] = apenas via resumo secundário ou snippet de busca; [M] = citado de memória, não verificado nesta sessão (conferir antes de usar).

---

## 1. BioCLIP (CVPR 2024) e BioCLIP 2 (2025): dados, objetivo, resultados, cobertura de fósseis/museus, fraquezas

### Takeaway
BioCLIP (ViT-B/16, TreeOfLife-10M) e BioCLIP 2 (ViT-L/14, TreeOfLife-200M) são o estado da arte aberto em classificação zero/few-shot de organismos, com ganhos de ~16-30 pontos sobre CLIP. Nenhum dos dois foi avaliado em fósseis; o BioCLIP 2 inclusive removeu fósseis, rótulos de herbário e de gaveta do treino com um classificador baseado em CLIP, então fotos de fósseis do MNHN são, por construção, fora de distribuição para ambos.

### Cited Findings
**BioCLIP** [V]: Stevens, S., Wu, J., Thompson, M. J., Campolongo, E. G., Song, C. H., Carlyn, D. E., Dong, L., Dahdul, W. M., Stewart, C., Berger-Wolf, T., Chao, W.-L., Su, Y. (2024). "BioCLIP: A Vision Foundation Model for the Tree of Life." CVPR 2024 (oral). arXiv:2311.18803., [arXiv](https://arxiv.org/abs/2311.18803); [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2024/papers/Stevens_BioCLIP_A_Vision_Foundation_Model_for_the_Tree_of_Life_CVPR_2024_paper.pdf)
- TreeOfLife-10M: ~10,4M imagens, ~454K táxons; fontes iNat21 (2,7M imagens, 10K classes), BIOSCAN-1M (1,1M imagens de insetos, 7.831 classes) e EOL (6,6M imagens, 448.910 classes)., [arXiv HTML](https://arxiv.org/html/2311.18803)
- Objetivo textual: contrastivo CLIP com quatro tipos de texto: nome taxonômico (string Reino→espécie achatada), nome científico (gênero+espécie), nome comum e "mixed text type" (amostragem aleatória por imagem, incluindo Sci+Com e Tax+Com). O ponto central é que a string taxonômica hierárquica permite generalizar para ranks superiores., [arXiv HTML](https://arxiv.org/html/2311.18803)
- Arquitetura: ViT-B/16 inicializado do CLIP da OpenAI, 100 épocas em TreeOfLife-10M., [arXiv HTML](https://arxiv.org/html/2311.18803)
- Resultados (média top-1 em 10 tarefas: Birds 525, Plankton, Insects, Insects 2, PlantNet, Fungi, PlantVillage, Medicinal Leaf, PlantDoc, Rare Species): zero-shot CLIP 21,9 / OpenCLIP 20,4 / BioCLIP 39,4; one-shot 33,6 / 36,7 / 50,3; five-shot 51,5 / 55,9 / 68,8., [arXiv HTML](https://arxiv.org/html/2311.18803)
- Few-shot usa classificador de centroide mais próximo (SimpleShot), não linear probe; o artigo não reporta linear probing como protocolo principal., [arXiv HTML](https://arxiv.org/html/2311.18803)
- Rare Species benchmark: 400 espécies IUCN (Near Threatened a Extinct in the Wild), 30 imagens cada (12.000), removidas do treino para testar táxons não vistos., [arXiv HTML](https://arxiv.org/html/2311.18803). Zero-shot BioCLIP 38,0% vs CLIP 31,8% [S], [HF model card](https://huggingface.co/imageomics/bioclip)
- Ranks superiores: em t-SNE no iNat21 val (não visto), CLIP e BioCLIP separam filos; apenas BioCLIP separa ordens dentro de Insecta e famílias dentro de Lepidoptera., [arXiv HTML](https://arxiv.org/html/2311.18803)
- Cobertura: dados de avaliação incluem fotos, microscopia, desenhos e espécimes de museu; herbário e fósseis não são mencionados., [arXiv HTML](https://arxiv.org/html/2311.18803)
- Limitações declaradas: modelo "fundamentally trained to do classification" (pouca representação de traços); ~84% das imagens com taxonomia completa, ~10% só até família (BIOSCAN-1M); hemihomônimos mal rotulados em ranks superiores (~0,1-0,2%)., [arXiv HTML](https://arxiv.org/html/2311.18803)

**BioCLIP 2** [V]: Gu, J., Stevens, S., Campolongo, E. G., Thompson, M. J., Zhang, N., Wu, J., Kopanev, A., Mai, Z., White, A. E., Balhoff, J., Dahdul, W., Rubenstein, D., Lapp, H., Berger-Wolf, T., Chao, W.-L., Su, Y. (2025). "BioCLIP 2: Emergent Properties from Scaling Hierarchical Contrastive Learning." NeurIPS 2025 (Spotlight). arXiv:2505.23883., [arXiv](https://arxiv.org/abs/2505.23883)
- TreeOfLife-200M: ~214M imagens, 952.257 táxons; fontes GBIF, EOL, BIOSCAN-5M, FathomNet. Do GBIF: 51,8M imagens de espécimes de museu, 617,8K de armadilhas fotográficas, 151M de ciência cidadã., [arXiv HTML v2](https://arxiv.org/html/2505.23883v2)
- **Ponto crítico para fósseis**: espécimes de museu foram mantidos, mas itens "não organísmicos" (etiquetas de herbário, etiquetas de gaveta e **fósseis**) foram removidos com um classificador baseado em CLIP. Câmeras-trap filtradas com MegaDetector; rostos humanos removidos com MTCNN., [arXiv HTML v2](https://arxiv.org/html/2505.23883v2)
- Modelo: ViT-L/14 inicializado de CLIP treinado em LAION-2B; 30 épocas, 32 H100 por ~10 dias; "experience replay" com 26M pares LAION-2B para preservar capacidades gerais; supervisão hierárquica contrastiva., [arXiv HTML v2](https://arxiv.org/html/2505.23883v2)
- Classificação de espécies (média top-1): zero-shot CLIP 25,5 / SigLIP 39,5 / BioCLIP 37,6 / BioCLIP 2 55,6; one-shot 39,8 / 43,9 / 50,0 / 64,1; five-shot 58,3 / 61,9 / 68,5 / 78,3., [arXiv HTML v2](https://arxiv.org/html/2505.23883v2). Model card adiciona BioTrove-CLIP 26,2 zero-shot., [HF model card](https://huggingface.co/imageomics/bioclip-2)
- Tarefas não-espécie (FishNet, NeWT, AwA2, Herbarium19, PlantDoc): BioCLIP 2 média 57,5 vs DINOv2 47,3, DINOv3 48,6, BioCLIP 49,0, CLIP 42,7. Herbarium19 (clustering/descoberta de espécies em exsicatas): BioCLIP 2 48,6 vs DINOv2 28,1 vs DINOv3 31,2., [arXiv HTML v2](https://arxiv.org/html/2505.23883v2); [HF model card](https://huggingface.co/imageomics/bioclip-2)
- Propriedades emergentes: embeddings entre espécies alinham com traços funcionais/ecológicos (tamanho do bico, habitat); variação intraespécie (estágio de vida, sexo) preservada em subespaços ortogonais; crescem com escala de dados., [arXiv](https://arxiv.org/abs/2505.23883)
- Limitações: separação intraespécie não provada formalmente; dados long-tailed entre táxons e tipos de imagem; viés para espécies carismáticas e plantas; microrganismos quase ausentes. Model card: predições podem ser enviesadas para espécies bem representadas; licença MIT; uso via `open_clip` (`hf-hub:imageomics/bioclip-2`)., [arXiv HTML v2](https://arxiv.org/html/2505.23883v2); [HF model card](https://huggingface.co/imageomics/bioclip-2)

### Inferences
- Para fósseis do MNHN, BioCLIP/BioCLIP 2 provavelmente carregam conhecimento útil de morfologia de grupos com representantes viventes (moluscos, braquiópodes, equinodermos, artrópodes), mas táxons extintos (amonites, trilobitas, graptólitos) não constam do vocabulário de treino; zero-shot por nome de espécie deve ser fraco e o linear probe é o protocolo mais justo para comparar com DINOv2/CLIP.
- A remoção deliberada de fósseis no BioCLIP 2 torna o dataset do MNHN um teste genuíno de transferência fora de domínio, um argumento de novidade para o artigo.
- O uso de strings taxonômicas hierárquicas no BioCLIP sugere que zero-shot em ranks superiores (filo/classe/ordem) pode funcionar melhor que em espécie para fósseis; vale reportar acurácia por rank.
- Como BioCLIP 2 supera DINOv2 em tarefas biológicas não-espécie (inclusive Herbarium19, um domínio de espécime preservado), há precedente para hipótese de que BioCLIP 2 > DINOv2 em espécimes de museu; mas o Herbarium19 é clustering, não linear probe.

### Gaps
- Nenhuma avaliação publicada de BioCLIP/BioCLIP 2 em imagens de fósseis foi encontrada.
- Os números do "camera-trap gap" (22,8% sobre BioCLIP) não puderam ser confirmados na tabela extraída.
- Não foi verificado se BioCLIP 2 reporta linear probing explicitamente (os resultados acima são zero/few-shot e tarefas específicas).

---

## 2. Outros modelos/datasets de fundação para biodiversidade e avaliações em espécimes de museu

### Takeaway
O ecossistema inclui BioTrove/Arboretum (iNaturalist, 162M imagens), CLIBD (imagem+DNA+taxonomia), TaxaBind (multimodal sobre BioCLIP), INQUIRE (recuperação texto-imagem) e VLM4Bio (que usa espécimes de peixe de museu). Modelos treinados só em iNaturalist tendem a perder em espécies raras/não vistas para BioCLIP; nenhum desses recursos inclui fósseis.

### Cited Findings
**BioTrove (antes "Arboretum")** [V]: Yang, C.-H., Feuer, B., Jubery, Z., Deng, Z. K., Nakkab, A., Hasan, M. Z., Chiranjeevi, S., Marshall, K., Baishnab, N., Singh, A. K., Singh, A., Sarkar, S., Merchant, N., Hegde, C., Ganapathysubramanian, B. (2024). "BioTrove: A Large Curated Image Dataset Enabling AI for Biodiversity." NeurIPS 2024 Datasets & Benchmarks. arXiv:2406.17720., [arXiv HTML v2](https://arxiv.org/html/2406.17720v2); [NeurIPS poster](https://neurips.cc/virtual/2024/poster/97806)
- 161,9M imagens do iNaturalist, ~366,6K espécies (abstract) ou 372.966 (corpo do texto; inconsistência no próprio artigo)., [arXiv HTML v2](https://arxiv.org/html/2406.17720v2)
- BioTrove-CLIP treinado em BioTrove-Train (~40M imagens, 33K espécies): variantes de OpenAI ViT-B/16, BioCLIP ViT-B/16 e MetaCLIP ViT-L/14., [arXiv HTML v2](https://arxiv.org/html/2406.17720v2)
- Zero-shot top-1: BioTrove-Balanced 91,1 (BT-CLIP-O/M) vs BioCLIP 62,2; mas BioTrove-Unseen BioCLIP 68,2 vs BT-CLIP-O 47,1; BioCLIP-Rare BioCLIP 30,2 vs ~22-24; Life-Stages MetaCLIP 64,3 vs BioCLIP 18,0., [arXiv HTML v2](https://arxiv.org/html/2406.17720v2)
- Limitações: todos os modelos no nível do acaso no benchmark "Confounding species"; queda em níveis abaixo de espécie; perda de capacidade linguística geral., [arXiv HTML v2](https://arxiv.org/html/2406.17720v2)

**CLIBD** [S]: Gong, Z. et al. (2025). "CLIBD: Bridging Vision and Genomics for Biodiversity Monitoring at Scale." ICLR 2025. arXiv:2405.17537. Contrastivo alinhando imagens, DNA barcode e rótulos taxonômicos no mesmo espaço (dados BIOSCAN); permite busca imagem→DNA., [arXiv PDF](https://www.arxiv.org/pdf/2405.17537); projeto bioscan-ml.github.io/clibd. (Lista de autores e título exato não verificados nesta sessão.)

**TaxaBind** [V/S]: Sastry, S. et al. (2025). "TaxaBind: A Unified Embedding Space for Ecological Applications." WACV 2025. arXiv:2411.00683. Espaço de embedding multimodal ancorado em BioCLIP com imagem terrestre, localização, áudio, imagem de satélite e habitat; em uma tabela zero-shot, ArborCLIP 65,84 vs TaxaBind 83,74 (coluna provavelmente top-1; não confirmado)., [CVF](https://openaccess.thecvf.com/content/WACV2025/papers/Sastry_TaxaBind_A_Unified_Embedding_Space_for_Ecological_Applications_WACV_2025_paper.pdf); [arXiv](https://arxiv.org/html/2411.00683v1)

**INQUIRE** [V]: Vendrow, E., Pantazis, O., Shepard, A., Brostow, G., Jones, K. E., Mac Aodha, O., Beery, S., Van Horn, G. (2024). "INQUIRE: A Natural World Text-to-Image Retrieval Benchmark." NeurIPS 2024 D&B. arXiv:2411.02537. iNat24 (5M imagens), 250 consultas de especialistas, 33K correspondências; melhores modelos não passam de 50% mAP@50., [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e4ad9c75f0d60ed75700f020adb3f705-Abstract-Datasets_and_Benchmarks_Track.html); [projeto](https://inquire-benchmark.github.io) (lista de autores [M], conferir no dblp: [dblp](https://dblp.uni-trier.de/rec/conf/nips/VendrowPSBJABH24.html))

**CrypticBio** [S]: Manolache, G. et al. (2025), arXiv:2505.14707. Dataset de espécies visualmente confundíveis; usa BioCLIP, BioTrove-CLIP e TaxaBind como baselines., [arXiv](https://arxiv.org/html/2505.14707v1); [GitHub](https://github.com/georgianagmanolache/crypticbio)

**Herbário** [S]: revisão "A review of artificial intelligence in herbarium specimen image analysis" (2025) relata que Gustineli et al. (2024) ajustaram DINOv2-B no PlantCLEF 2024 (herbário/multirrótulo, cross-domain), 23,0% macro-F1 sem fotos de campo rotuladas., [ResearchGate](https://www.researchgate.net/publication/397125712_A_review_of_artificial_intelligence_in_herbarium_specimen_image_analysis) (autores/venue não verificados)

**Não verificados nesta sessão [M]** (conferir antes de citar): SpeciesNet (Google; Gadot et al., 2024, IET Computer Vision; classificação de câmeras-trap); Pl@ntNet / PlantCLEF; BIOSCAN-5M (Gharaee et al., NeurIPS 2024 D&B; relatado em snippet que DINOv2-base 41,28 vs CLIP ViT-B/16 24,57 em kNN de espécie [S]).

### Inferences
- Dados de citizen science (iNaturalist) dominam esses modelos; espécimes de museu (fundo neutro, iluminação de estúdio, escala/etiquetas) e especialmente fósseis (mineralização, fragmentação, ausência de cor viva) representam mudança de domínio. O VLM4Bio mostrou que fundos de museu removidos/artificiais pioram VLMs em peixes (ver seção 4).
- BioTrove-CLIP vs BioCLIP indica que diversidade taxonômica de treino importa mais que número bruto de imagens para generalizar a táxons não vistos, o que favorece BioCLIP/BioCLIP 2 para fósseis.

### Gaps
- Não encontrei benchmark público de espécimes pinados de insetos ou NHM London avaliando BioCLIP vs DINOv2 com linear probe.
- "BioViL" mencionado na tarefa é um modelo de radiologia (Microsoft), não de biodiversidade [M]; não pesquisado.

---

## 3. DINOv2 / ViTs auto-supervisionados com linear probing em imagens biológicas e de espécimes

### Takeaway
Em biologia de granulação fina, features congeladas de DINOv2/DINOv3 + classificador linear tipicamente superam CLIP genérico e rivalizam CNNs ajustadas; em tarefas taxonômicas, BioCLIP 2 supera DINOv2. O único trabalho encontrado com fósseis (Rodgers, bioRxiv 2025) mostra DINOv3 congelado + linear igualando benchmarks de CNN em pegadas fósseis, pólen, radiolários, foraminíferos e um dataset de fósseis diversos.

### Cited Findings
- **Fósseis, auto-supervisionado** [V parcial]: Rodgers, N. (2025). "Complexity Begets Simplicity: Self-Supervised Learning for Palaeontological Images with Few or No Labels." bioRxiv 10.1101/2025.11.13.688022; aparentemente publicado em J. R. Soc. Interface 23(243):20251243 (2026) [S, página bloqueada 403]. DINOv3 congelado + classificador linear iguala benchmarks CNN da literatura em pegadas fósseis, pólen, radiolários, foraminíferos e fósseis diversos, com menos dados; features servem para few-shot, clustering não supervisionado e quantificação de disparidade., [Sciety](https://sciety.org/articles/activity/10.1101/2025.11.13.688022); [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.11.13.688022v1.full); [Royal Society](https://royalsocietypublishing.org/rsif/article/23/243/20251243/483813/Complexity-begets-simplicity-self-supervised). Snippet de busca: foraminíferos 86,95% vs 87,4-92,0% de CNNs da literatura [S]. Sciety lista apenas um autor; conferir lista completa.
- BioCLIP 2 vs DINOv2 em tarefas biológicas não-espécie: 57,5 vs 47,3 de média; Herbarium19 48,6 vs 28,1; AwA2 69,5 vs 48,6., [HF model card](https://huggingface.co/imageomics/bioclip-2)
- SnakeCLEF 2024: DINOv2 congelado + classificador linear em 182.261 imagens, score 39,69., [arXiv 2407.06178](https://arxiv.org/pdf/2407.06178) [S]
- Geologia: "DINOv2 Rocks Geological Image Analysis" (2024) aplica DINOv2 a classificação/segmentação de imagens geológicas (CT de rochas); autores notam necessidade de adaptação a domínio especializado., [arXiv 2407.18100](https://arxiv.org/pdf/2407.18100) [S]
- Microfósseis: ForamDeepSlice (arXiv 2512.00912) com transfer learning em fatias micro-CT reporta 95,64% de acurácia [S]., [arXiv](https://arxiv.org/html/2512.00912)
- **Referências base [M]**: Oquab, M. et al. (2024). "DINOv2: Learning Robust Visual Features without Supervision." TMLR; arXiv:2304.07193. Radford, A. et al. (2021). "Learning Transferable Visual Models From Natural Language Supervision." ICML; arXiv:2103.00020. Siméoni, O. et al. (2025). "DINOv3." arXiv:2508.10104 [V existência via busca].

### Inferences
- O protocolo linear probe de Rodgers (2025) é praticamente o mesmo planejado para o artigo; deve ser citado como trabalho relacionado mais próximo e possivelmente usado como referência de comparação (incluir DINOv3 se possível).
- Hipótese razoável: DINOv2 > CLIP em linear probe de fósseis (morfologia/textura sem dependência de texto), BioCLIP/BioCLIP 2 competitivos ou superiores quando o táxon tem parentes viventes.

### Gaps
- Não encontrei comparação revisada por pares de DINOv2 vs CLIP vs supervisão ImageNet com linear probe especificamente em espécimes de museu (herbário/insetos).
- Números completos de Rodgers (2025) por dataset e modelos comparados não foram acessados (403).

---

## 4. VLMs generalistas (GPT-4V/4o, Gemini, LLaVA, Qwen-VL, InternVL) em identificação de espécies e raciocínio taxonômico

### Takeaway
VLMs generalistas acertam razoavelmente em múltipla escolha mas colapsam em perguntas abertas de espécie (GPT-4V 82,6% MC vs 17,4% aberto em aves); BioCLIP supera todos. Fine-tuning com LoRA de Qwen-VL/LLaVA em taxonomia é recente (2025-2026) e restrito a aves, peixes e plantas; nenhum trabalho em fósseis.

### Cited Findings
**VLM4Bio** [V]: Maruf, M., Daw, A., et al. (Karpatne, A., autor sênior) (2024). "VLM4Bio: A Benchmark Dataset to Evaluate Pretrained Vision-Language Models for Trait Discovery from Biological Images." NeurIPS 2024 Datasets & Benchmarks. arXiv:2408.16176., [arXiv HTML](https://arxiv.org/html/2408.16176v1); [NeurIPS proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/eced4a5fbc776e81b45e2f72447f0164-Paper-Datasets_and_Benchmarks_Track.pdf); [GitHub](https://github.com/imageomics/VLM4Bio)
- ~469K pares QA sobre ~30K imagens: Fish-10K (FishAIR/GLIN/iDigBio, coleções de museu, fundo removido com GroundingDINO+SAM), Bird-10K (CUB-200-2011), Butterfly-10K (Jiggins Heliconius Collection)., [arXiv HTML](https://arxiv.org/html/2408.16176v1)
- Modelos (zero-shot): GPT-4V, GPT-4o, LLaVA-v1.5 7B/13B, CogVLM, MiniGPT-4, BLIP-FLAN-T5, InstructBLIP; BioCLIP e CLIP comparados à parte., [arXiv HTML](https://arxiv.org/html/2408.16176v1)
- Espécie: aberto muito baixo (GPT-4V ~17,4% em aves; maioria 0-3%); MC GPT-4V 82,58% em aves; LLaVA-7B lidera em peixes (40,20%) e borboletas (50,24%). BioCLIP: 93,93% MC aves, 62,32% MC borboletas., [arXiv HTML](https://arxiv.org/html/2408.16176v1)
- Chain-of-thought: GPT-4V borboletas 13,20%→63,60%; GPT-4o peixes 79,00%→86,00%; modelos pequenos quase não ganham., [arXiv HTML](https://arxiv.org/html/2408.16176v1)
- Falhas: acurácia cai com alternativas mais similares (GPT-4V/4o ~1,5-2% no conjunto difícil de borboletas); aves (fundos naturais, comuns no pré-treino) > peixes de museu; ~59% das respostas "Other" do GPT-4V são recusas; LLaVA-7B concorda com a resposta sugerida 99,8% (falsa confiança); grounding de traços abaixo do acaso (GPT-4V 8,1%)., [arXiv HTML](https://arxiv.org/html/2408.16176v1)

**Fine-tuning de MLLMs para taxonomia** [S]:
- MAviS (EMNLP 2025; arXiv 2603.07294): 1.013 espécies de aves, imagem+áudio+texto; MAviS-Chat ajustado com LoRA, SOTA entre modelos abertos., [ACL Anthology](https://aclanthology.org/2025.emnlp-main.1455.pdf); [arXiv](https://arxiv.org/pdf/2603.07294)
- FishNet++ (arXiv 2509.25564): benchmark marinho; SFT com LoRA em Qwen-VL; resultados por espécie, gênero, família., [arXiv](https://arxiv.org/html/2509.25564)
- DeepTaxon (arXiv 2604.24029): Qwen2.5-VL-7B com LoRA (rank 128), SFT + GRPO, com recuperação (RAG) para ~10K classes., [arXiv](https://arxiv.org/html/2604.24029v1)
- Plantas long-tailed (arXiv 2512.18994): GPT-4o e Gemini-2.5 zero-shot em iNat-Plantae com persona+CoT; modelo proposto ~2x a acurácia de espécie dos MLLMs; CoT ajuda Gemini, pouco GPT-4o., [arXiv](https://arxiv.org/html/2512.18994)
- Artrópodes raros (arXiv 2503.10886): GPT-4o ingênuo ~0,157 em espécie vs ~0,534 em gênero (entre respostas tentadas)., [arXiv](https://arxiv.org/pdf/2503.10886)
- Outros benchmarks recentes não verificados: Bio-VQA (arXiv 2611.05559), RealBirdID (arXiv 2603.27033), "Can Edge-Deployable VLMs Identify Species?" (arXiv 2609.11916)., [Bio-VQA](https://arxiv.org/pdf/2611.05559); [RealBirdID](https://arxiv.org/pdf/2603.27033)

### Inferences
- Para o eixo (b) do artigo, a literatura sugere que VLMs generalistas zero-shot serão fracos em fósseis; o ganho virá de fine-tuning (LoRA) com rótulos/metadados e de formato restrito (classificação fechada ou MC), não geração aberta.
- Metadados (era geológica, localidade) são análogos aos "priors" de localização do TaxaBind e ao RAG do DeepTaxon; há risco de "atalho" (o modelo aprender a classe pela localidade/era e não pela imagem), recomendando ablações imagem-só vs imagem+metadados.
- A degradação acentuada com acurácia em ranks mais finos (gênero >> espécie) sugere reportar resultados por rank taxonômico.

### Gaps
- Nenhum trabalho encontrado avaliando InternVL ou PaliGemma em taxonomia biológica (não pesquisado a fundo).
- Números exatos de Gemini em species ID não obtidos.

---

## 5. Aplicações a fósseis/imagens paleontológicas

### Takeaway
Classificação de fósseis por deep learning é dominada por CNNs com transfer learning (Liu et al. 2023, Paleobiology, ~90% em 50 clados; Hou et al. 2023, MEE, multiview para fusulinídeos). O primeiro uso sistemático de foundation model auto-supervisionado é Rodgers (2025, DINOv3). Não encontrei uso de BioCLIP, CLIP zero-shot ou VLMs ajustados em fósseis: lacuna clara que o artigo proposto pode ocupar.

### Cited Findings
- Liu, X., et al. (2023). "Automatic taxonomic identification based on the Fossil Image Dataset (>415,000 images) and deep convolutional neural networks." Paleobiology 49(1):1-22. DOI 10.1017/pab.2022.14. 415.339 imagens, 50 clados, coletadas por web crawler; Inception-ResNet-v2 com transfer learning, acurácia média 0,90 no teste; microfósseis e vertebrados melhores; esponjas, briozoários e icnofósseis < 0,80., [Cambridge](https://www.cambridge.org/core/product/4863E2FDE20D6115415EE5FE232B9DCD); [BioOne](https://complete.bioone.org/journals/paleobiology/volume-49/issue-1/pab.2022.14/Automatic-taxonomic-identification-based-on-the-Fossil-Image-Dataset-415000/10.1017/pab.2022.14.full) [S para lista de autores]
- Hou, C., et al. (2023). "Fossil image identification using deep learning ensembles of data augmented multiviews." Methods in Ecology and Evolution 14:3020-3034. Vistas Original/Grey/Skeleton com ensemble; estudo de caso em fusulinídeos. arXiv:2302.08062., [arXiv](https://arxiv.org/pdf/2302.08062v3); [DOAJ](https://doaj.org/article/c5889770fc5b4b4d9f0b336ab98efded); dados [Dryad](https://datadryad.org/dataset/doi:10.5061/dryad.51c59zwb0)
- Rodgers (2025), DINOv3 congelado + linear em datasets paleontológicos (ver seção 3)., [Sciety](https://sciety.org/articles/activity/10.1101/2025.11.13.688022)
- "The 3-Billion Fossil Question: How to Automate Classification of Microfossils" (2024, Artificial Intelligence in Geosciences, S2666544124000212): pipeline auto-supervisionado para microfósseis com poucos rótulos., [PDF](https://www.newswise.com/pdf_docs/171922063078086_1-s2.0-S2666544124000212-main.pdf); [ResearchGate](https://www.researchgate.net/publication/377918216_The_3-Billion_Fossil_Question_How_to_Automate_Classification_of_Microfossils) [S; autores não verificados]
- BioCLIP 2 excluiu fósseis do TreeOfLife-200M via classificador CLIP., [arXiv HTML v2](https://arxiv.org/html/2505.23883v2)

### Inferences
- O dataset Liu et al. (2023) é o principal benchmark externo de fósseis e pode servir como comparação ou pré-treino; os ~90% de CNN são a referência que linear probes de foundation models precisariam atingir.
- Classes difíceis na literatura (esponjas, briozoários, icnofósseis, grupos com poucas amostras) são onde embeddings de foundation models e few-shot podem ajudar mais.
- Fotos de museu (MNHN) diferem de imagens web (Liu) e de micro-CT/microscopia (foraminíferos): fundo controlado, mas grande variação de preservação; isso justifica reportar resultados também por tipo de preservação/período se o metadado estiver disponível.

### Gaps
- Nenhum estudo encontrado com CLIP/BioCLIP zero-shot ou linear probe em fósseis, nem VLM (GPT-4o, Qwen-VL, LLaVA) em identificação de fósseis ou com metadados estratigráficos.
- Nenhum estudo encontrado usando imagens de fósseis do MNHN/GBIF para ML.
- Resultados completos de Rodgers (2025) não acessados (403 no bioRxiv e Royal Society).
