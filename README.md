# Classificação de fósseis por imagem

Classificação automática de fósseis a partir de fotografias de acervos de museus, com o objetivo de apoiar a organização e a identificação de coleções paleontológicas.

O projeto começou em 2021 como iniciação científica na Unicamp, com imagens da [coleção de fósseis do Muséum national d'Histoire naturelle](https://www.gbif.org/dataset/b275a4c1-9859-4f3c-8ead-d86dde820fbc) (MNHN, Paris) e redes neurais convolucionais. Hoje ele continua como parte de um mestrado em Ciência da Computação na UNIFESP, voltado a visão computacional e modelos de linguagem.

## O que é um filo

A biologia organiza os seres vivos, e também os fósseis, numa classificação hierárquica chamada **taxonomia**. Cada nível agrupa organismos com parentesco e características em comum, e cada grupo fica dentro de um grupo maior. Do mais amplo para o mais específico, os níveis principais são:

**Domínio > Reino > Filo > Classe > Ordem > Família > Gênero > Espécie**

O **filo** é um dos níveis mais amplos dentro de um reino. Ele reúne organismos que compartilham o mesmo plano corporal básico, ou seja, a mesma "arquitetura" do corpo. Os filos que aparecem neste projeto são:

| Filo | O que caracteriza | Exemplos |
|---|---|---|
| Arthropoda | Exoesqueleto e patas articuladas | Trilobitas, insetos, crustáceos, ostracodes |
| Mollusca | Corpo mole, quase sempre protegido por concha | Caramujos (Gastropoda), mariscos (Bivalvia), amonites e lulas (Cephalopoda) |
| Bryozoa | Animais minúsculos que vivem em colônias com esqueleto calcário | Colônias ramificadas ou em forma de crosta |
| Brachiopoda | Concha de duas valvas, uma de cima e outra de baixo (nos bivalves, as valvas ficam dos lados) | Rhynchonellata, Strophomenata |
| Echinodermata | Esqueleto de placas e simetria em cinco partes | Ouriços-do-mar, estrelas-do-mar, crinoides (lírios-do-mar) |

A árvore abaixo mostra o caminho completo, do reino até a espécie, para dois fósseis bem conhecidos: um trilobita e uma amonite.

```mermaid
flowchart TD
    D["Domínio<br/>Eukarya"] --> R["Reino<br/>Animalia"]
    R --> F1["Filo<br/>Arthropoda"]
    R --> F2["Filo<br/>Mollusca"]
    F1 --> C1["Classe<br/>Trilobita"]
    F2 --> C2["Classe<br/>Cephalopoda"]
    C1 --> O1["Ordem<br/>Ptychopariida"]
    C2 --> O2["Ordem<br/>Ammonitida"]
    O1 --> Fa1["Família<br/>Alokistocaridae"]
    O2 --> Fa2["Família<br/>Dactylioceratidae"]
    Fa1 --> G1["Gênero<br/><i>Elrathia</i>"]
    Fa2 --> G2["Gênero<br/><i>Dactylioceras</i>"]
    G1 --> E1["Espécie<br/><i>Elrathia kingii</i>"]
    G2 --> E2["Espécie<br/><i>Dactylioceras commune</i>"]
    classDef topo fill:#eeeeee,stroke:#777777,color:#1a1a1a
    classDef arthropoda fill:#fde2c4,stroke:#d9822b,color:#1a1a1a
    classDef mollusca fill:#d6e8fa,stroke:#3a7bd5,color:#1a1a1a
    classDef filo stroke-width:3px,font-weight:bold
    class D,R topo
    class F1,C1,O1,Fa1,G1,E1 arthropoda
    class F2,C2,O2,Fa2,G2,E2 mollusca
    class F1,F2 filo
```

Quanto mais baixo o nível, mais grupos existem e mais parecidos eles são entre si. Por isso a classificação fica mais difícil a cada nível: separar filos é a tarefa mais fácil, separar classes dentro de um filo é mais difícil, e chegar à espécie, a partir de uma foto, costuma exigir um especialista. Este projeto trabalha nos níveis de filo e de classe. A árvore abaixo mostra os filos e as principais classes presentes nos dados.

```mermaid
flowchart LR
    R["Reino Animalia"] --> A["Arthropoda"]
    R --> M["Mollusca"]
    R --> B["Bryozoa"]
    R --> Br["Brachiopoda"]
    R --> E["Echinodermata"]
    A --> A1["Trilobita"]
    A --> A2["Insecta"]
    A --> A3["Ostracoda"]
    A --> A4["Malacostraca"]
    M --> M1["Gastropoda"]
    M --> M2["Bivalvia"]
    M --> M3["Cephalopoda"]
    M --> M4["Scaphopoda"]
    M --> M5["Polyplacophora"]
    B --> B1["Stenolaemata"]
    B --> B2["Gymnolaemata"]
    Br --> Br1["Rhynchonellata"]
    Br --> Br2["Strophomenata"]
    E --> E1["Echinoidea"]
    E --> E2["Crinoidea"]
    E --> E3["Asteroidea"]
    classDef topo fill:#eeeeee,stroke:#777777,color:#1a1a1a
    classDef arthropoda fill:#fde2c4,stroke:#d9822b,color:#1a1a1a
    classDef mollusca fill:#d6e8fa,stroke:#3a7bd5,color:#1a1a1a
    classDef bryozoa fill:#dff2d8,stroke:#4c9a2a,color:#1a1a1a
    classDef brachiopoda fill:#efe0f7,stroke:#8e44ad,color:#1a1a1a
    classDef echinodermata fill:#fbd9e0,stroke:#c0392b,color:#1a1a1a
    classDef filo stroke-width:3px,font-weight:bold
    class R topo
    class A,A1,A2,A3,A4 arthropoda
    class M,M1,M2,M3,M4,M5 mollusca
    class B,B1,B2 bryozoa
    class Br,Br1,Br2 brachiopoda
    class E,E1,E2,E3 echinodermata
    class A,M,B,Br,E filo
```

A hierarquia também ajuda a avaliar os erros: confundir dois gêneros da mesma família é um erro menor do que confundir dois filos, e isso faz parte das análises planejadas para o projeto.

## Orientação

O projeto conta com a orientação de:

- Lilian Berton
- Carolina Zabini
- Alysson Mazzoni

## Tarefas

| Tarefa | Classes |
|---|---|
| Filo | Arthropoda, Bryozoa, Mollusca |
| Classe dentro de Mollusca | Gastropoda, Bivalvia, Cephalopoda, Polyplacophora (antiga Amphineura), Scaphopoda |
| Classe dentro de Arthropoda (nova) | Insecta, Malacostraca, Trilobita, entre outras |

## Objetivo do artigo

Comparar, nas mesmas divisões de treino, validação e teste:

1. a CNN baseline de 2021 (`fossil/model.py`);
2. transfer learning com redes pré-treinadas (EfficientNet, ConvNeXt);
3. embeddings de modelos de fundação de visão (DINOv2, CLIP, BioCLIP) com classificadores lineares;
4. modelos visão-linguagem com fine-tuning, usando também os metadados textuais de cada espécime (taxonomia, era geológica, localidade).

As métricas são acurácia, F1 macro e ponderado, AUC-ROC one-vs-rest (macro, ponderada e por classe) e matriz de confusão. As métricas macro são as principais, porque as classes são muito desbalanceadas.

## Dados

### GBIF (fonte atual)

As imagens vêm de coleções de museus publicadas no GBIF. Em novembro de 2026, o GBIF tinha cerca de 1,38 milhão de registros de fósseis com imagem. O notebook de coleta está configurado para quatro museus, com a licença conferida imagem por imagem:

| Museu | Registros de fósseis com imagem | Licença das imagens | Filos com mais registros |
|---|---|---|---|
| Yale Peabody Museum (Paleontologia de Invertebrados) | 281.835 | CC0 | Mollusca, Brachiopoda, Arthropoda, Echinodermata |
| Natural History Museum, Londres | 362.240 | CC BY 4.0 | Echinodermata, Arthropoda, Mollusca, Brachiopoda |
| Smithsonian NMNH (Paleobiologia) | 109.992 | quase todas CC0 | Arthropoda, Echinodermata, Mollusca |
| MNHN Paris (coleção F) | 138.792 | CC BY 4.0 (17% CC BY-NC-ND) | Mollusca, Arthropoda, Bryozoa |

Os números contam registros, não imagens: um registro pode ter várias fotos do mesmo espécime. Os filos usados em comum são Mollusca, Arthropoda, Brachiopoda e Echinodermata; Bryozoa só tem volume no MNHN e em Yale. Só entram imagens CC0 ou CC BY; CC0 dispensa autorização e atribuição, e CC BY exige crédito ao detentor dos direitos, que o notebook guarda para cada imagem.

#### MNHN

A coleção F do MNHN é publicada no GBIF sob licença CC BY 4.0. Contagens de novembro de 2026, com a taxonomia GBIF Backbone (o notebook usa o Catalogue of Life, que dá números parecidos, por exemplo cerca de 25,5 mil para Mollusca; os valores finais são os do download com DOI):

| | Espécimes com imagem |
|---|---|
| Total do dataset | 138.792 |
| Com filo na taxonomia do GBIF | cerca de 58 mil |
| Mollusca | 24.937 (Gastropoda 13.030, Bivalvia 7.506, Cephalopoda 4.084, Polyplacophora 111, Scaphopoda 78) |
| Arthropoda | 4.668 (Insecta 1.574, Malacostraca 1.276, Trilobita 1.206, outras) |
| Bryozoa | 2.300 (Gymnolaemata 1.232, Stenolaemata 1.059) |

O notebook [`notebooks/01_coleta_gbif.ipynb`](notebooks/01_coleta_gbif.ipynb) pede um download ao GBIF (Darwin Core Archive, com DOI citável), monta os metadados e baixa as imagens para o Google Drive, uma por espécime, em `imagens/<museu>/<filo>/<gbifID>.jpg`. Um único download cobre os quatro museus; o notebook testa o acesso a cada museu e segue só com os que respondem.

**Situação atual:** os metadados são obtidos normalmente pelo GBIF, mas o servidor de imagens do MNHN (`mediaphoto.mnhn.fr`) responde HTTP 403. Segundo o GBIF France (novembro de 2026), a causa é um ataque cibernético em andamento no MNHN, que deixou fora do ar todos os sites e serviços hospedados pelo museu; a equipe de coleções do MNHN foi consultada sobre a previsão de volta. Enquanto isso, outras coleções com imagens abertas (Yale Peabody, NHM Londres, Smithsonian) servem de alternativa. Por isso o MNHN fica fora de `MUSEUS_ATIVOS` até o serviço voltar.

### Coleta de 2021

[`data/dados_mnhn_2021.csv`](data/dados_mnhn_2021.csv) tem os metadados de 9.489 espécimes coletados do site do MNHN pelo crawler de 2021 (em `legacy/`). O crawler tinha um bug: quando a página não tinha imagem, ele repetia a foto do espécime anterior. Isso afetou 2.981 registros. [`fossil/metadata.py`](fossil/metadata.py) corrige o problema e deixa 6.508 espécimes com foto válida.

### Como citar

Os metadados usados neste projeto vêm do download abaixo (138.792 registros, taxonomia Catalogue of Life):

> GBIF.org (29 November 2026) GBIF Occurrence Download https://doi.org/10.15468/dl.j9hbhr

Credite também o MNHN e os autores das fotos, que ficam nas colunas `autor_imagem` e `licenca_imagem` de `metadados_gbif.csv`. Um download novo gera outro DOI, impresso pelo notebook; nesse caso, cite o novo.

## Arquitetura da CNN baseline

A CNN é a mesma de 2021, baseada no tutorial de classificação de imagens do TensorFlow, e está em [`fossil/model.py`](fossil/model.py). São três blocos de convolução seguidos de uma camada densa:

| Camada | Configuração | Saída | Parâmetros |
|---|---|---|---|
| Entrada | imagem RGB redimensionada | 180 x 180 x 3 | 0 |
| Data augmentation (só no treino) | flip horizontal e vertical, rotação, zoom e contraste de 15% | 180 x 180 x 3 | 0 |
| Rescaling | pixels de 0 a 255 para 0 a 1 | 180 x 180 x 3 | 0 |
| Conv2D + ReLU | 16 filtros 3 x 3, padding same | 180 x 180 x 16 | 448 |
| MaxPooling2D | 2 x 2 | 90 x 90 x 16 | 0 |
| Conv2D + ReLU | 32 filtros 3 x 3, padding same | 90 x 90 x 32 | 4.640 |
| MaxPooling2D | 2 x 2 | 45 x 45 x 32 | 0 |
| Conv2D + ReLU | 64 filtros 3 x 3, padding same | 45 x 45 x 64 | 18.496 |
| MaxPooling2D | 2 x 2 | 22 x 22 x 64 | 0 |
| Flatten | | 30.976 | 0 |
| Dropout | taxa 0,3 | 30.976 | 0 |
| Dense + ReLU | 128 unidades | 128 | 3.965.056 |
| Dense | uma unidade por classe, sem ativação (logits) | n classes | 387 (3 classes) |

O total é de cerca de 3,99 milhões de parâmetros, e 99% deles estão na camada densa depois do Flatten. As convoluções em si são pequenas (cerca de 23 mil parâmetros). Isso ajuda a entender o overfitting de 2021: a rede tem capacidade de sobra para memorizar alguns milhares de imagens, mas extrai poucas características visuais.

![CNN de 2021 x CNN atual](docs/figuras/arquitetura_cnn_2021_x_atual.png)

Treino em [`scripts/treinar_baseline.py`](scripts/treinar_baseline.py):

- perda: entropia cruzada categórica esparsa sobre os logits; o softmax só é aplicado na avaliação e no app;
- otimizador Adam (taxa de aprendizado 0,001, reduzida pela metade quando a perda de validação estaciona por 3 épocas);
- peso por classe inversamente proporcional à frequência (`compute_class_weight("balanced")`);
- até 50 épocas, com early stopping (paciência de 8) e avaliação no teste com o melhor checkpoint pela perda de validação;
- lotes de 32 imagens, semente fixa (42).

Com `--sem-augmentation --sem-peso-classes --epocas 10`, o treino fica próximo do de 2021 (sem augmentation e sem peso por classe), mas mantém o dropout, a redução da taxa de aprendizado, o early stopping e a divisão com conjunto de teste separado.

## Pipeline

```
01_coleta_gbif.ipynb             GBIF (vários museus) -> metadados_gbif.csv + imagens/<museu>/<filo>/*.jpg (Google Drive)
02_pipeline_baseline_cnn.ipynb   inventário -> preparar_splits.py ou split agrupado do 04 -> treinar_baseline.py -> comparação e diagnóstico
03_modelos_fundacao.ipynb        splits.csv do 02 -> embeddings (DINOv2, CLIP, BioCLIP) -> sonda linear e zero-shot
04_analise_exploratoria.ipynb    coleta do 01 -> validações, funil, imagens, atalhos de estilo, quase-duplicatas, split agrupado
  preparar_splits.py             imagens/ -> deduplicação por md5 -> split estratificado (CSV)
  treinar_baseline.py            CSV de splits -> treino -> avaliação no teste -> métricas e modelo
streamlit_app.py                 análise dos dados + classificador com upload de imagem
```

O notebook `02_pipeline_baseline_cnn.ipynb` roda tudo de uma vez no Colab, para qualquer pasta com uma subpasta por classe (as imagens de 2021 no Drive ou as do GBIF): inventário com duplicatas e arquivos ilegíveis, amostra de 3 imagens por classe, split, os experimentos de treino (a configuração de 2021, a atual e as duas com as bordas da imagem mascaradas) e a comparação com a referência trivial da classe majoritária. Depois, diagnostica o que o modelo aprendeu: imagens com os erros mais confiantes, verificação de vazamento entre treino e teste (quase cópias), Grad-CAM e um teste de oclusão (sem bordas, tons de cinza, só as bordas) que mede a dependência de réguas, barras de escala e cor. Os resultados ficam no Drive.

O notebook `03_modelos_fundacao.ipynb` usa o mesmo split para comparar a CNN com modelos pré-treinados sem ajuste fino: sonda linear sobre embeddings de DINOv2, CLIP e BioCLIP, zero-shot de CLIP e BioCLIP, e os mesmos testes de robustez.

## Como usar

O projeto foi pensado para rodar no Google Colab.

```bash
!git clone https://github.com/ChristianSF/Image_Classifier_Fossil
%cd Image_Classifier_Fossil
!pip install -q -r requirements.txt
```

### 1. Coleta

Abra [`notebooks/01_coleta_gbif.ipynb`](notebooks/01_coleta_gbif.ipynb) no Colab. É preciso uma conta gratuita no [GBIF](https://www.gbif.org), com as credenciais guardadas nos Secrets do Colab como `GBIF_USER`, `GBIF_PWD` e `GBIF_EMAIL`. Escolha os museus em `MUSEUS_ATIVOS` e os filos em `FILOS`. Para os notebooks seguintes, use `imagens/<museu>` como `IMAGENS` para um museu só, ou `imagens` para todos os museus juntos.

Depois da coleta, [`notebooks/04_analise_exploratoria.ipynb`](notebooks/04_analise_exploratoria.ipynb) valida o que foi baixado (arquivos legíveis, rótulos coerentes com o GBIF, licenças, páginas de livro de registro, duplicatas), mostra o funil da coleta e amostras das imagens, mede o quanto cor, brilho e fundo já preveem o filo ou o museu, e procura quase-duplicatas. No fim, monta um split agrupado: imagens com o mesmo md5 ou quase idênticas (como as fotos de bandeja do NHM, repetidas em vários espécimes) ficam sempre no mesmo split, grupos com mais de um filo saem e a divisão é estratificada por museu e filo. Os resultados ficam em `gbif_museus/analise_exploratoria/`, incluindo o `inventario.csv` e o `splits_agrupados.csv`, que pode ser passado direto ao `treinar_baseline.py` com `--splits`.

### 2. Pipeline completo no Colab

Abra [`notebooks/02_pipeline_baseline_cnn.ipynb`](notebooks/02_pipeline_baseline_cnn.ipynb), ajuste `IMAGENS` e `SAIDA` na configuração e rode tudo. Para a coleta do GBIF, aponte também `SPLITS_PRONTO` para o `splits_agrupados.csv` do notebook 04: o notebook usa esse split em vez de rodar o `preparar_splits.py` (que divide por arquivo e deixaria cópias da mesma foto em treino e teste) e mostra o resultado por museu. As seções abaixo mostram os mesmos passos pela linha de comando.

### 3. Modelos de fundação

Depois do notebook 02 (que gera o `splits.csv`), abra [`notebooks/03_modelos_fundacao.ipynb`](notebooks/03_modelos_fundacao.ipynb) com o mesmo `SAIDA`. Com o split agrupado do GBIF, ele mostra também o resultado de cada modelo por museu. Os embeddings ficam salvos no Drive, em `SAIDA/modelos_fundacao/`, e não são recalculados numa segunda execução.

### 4. Split

Qualquer pasta com uma subpasta por classe serve (o nome da subpasta vira o rótulo):

```bash
!python scripts/preparar_splits.py --imagens "/content/drive/MyDrive/Image_Classifier_Fossil/gbif_mnhn/imagens" --saida data/splits_filo.csv
```

Imagens idênticas (mesmo md5) são removidas, inclusive a mesma imagem com rótulos diferentes, e classes com menos de `--min-por-classe` imagens (padrão 20) são descartadas. O split padrão é 70/15/15, estratificado.

### 5. Treino e avaliação

```bash
!python scripts/treinar_baseline.py --splits data/splits_filo.csv --saida modelos/filo_cnn
```

Gera em `--saida`: `modelo.keras`, `classes.json`, `metricas.json`, `relatorio.txt`, `matriz_confusao.csv`, `curvas_roc.csv` e `historico.csv`. Para reproduzir o setup de 2021, use `--sem-augmentation --sem-peso-classes --epocas 10`. Com `--mascarar-bordas 0.08`, uma faixa de 8% em cada lado é pintada de preto em todas as imagens (treino, validação e teste), escondendo réguas e barras de escala.

### 6. App

```bash
MODELO_DIR=modelos/filo_cnn streamlit run app/streamlit_app.py
```

No PowerShell: `$env:MODELO_DIR="modelos/filo_cnn"; streamlit run app/streamlit_app.py`. A aba de dados funciona sem modelo treinado.

### Teste rápido sem dados reais

```bash
!python scripts/gerar_imagens_sinteticas.py --saida data/sinteticas --por-classe 40
!python scripts/preparar_splits.py --imagens data/sinteticas --saida data/splits_sint.csv
!python scripts/treinar_baseline.py --splits data/splits_sint.csv --saida modelos/sint --epocas 3
```

As métricas com imagens sintéticas não significam nada (a separação é trivial); o teste só confirma que o pipeline roda de ponta a ponta.

## Estrutura

```
app/streamlit_app.py           App com análise dos dados e classificador
fossil/                        Código reutilizável
  metadata.py                  Leitura e limpeza dos metadados de 2021
  splits.py                    Listagem de imagens, deduplicação e split
  model.py                     CNN baseline
scripts/
  limpar_metadados.py          Gera o CSV limpo de 2021
  preparar_splits.py           Gera o CSV de splits a partir da pasta de imagens
  treinar_baseline.py          Treina e avalia a CNN
  gerar_imagens_sinteticas.py  Imagens falsas para testar o pipeline
notebooks/
  01_coleta_gbif.ipynb         Coleta de vários museus pelo GBIF para o Google Drive
  02_pipeline_baseline_cnn.ipynb  Inventário, split, treino, avaliação e diagnóstico da CNN baseline
  03_modelos_fundacao.ipynb    DINOv2, CLIP e BioCLIP: sonda linear, zero-shot e robustez
  04_analise_exploratoria.ipynb  Validações, análise exploratória e split agrupado da coleta de vários museus
  registros/                   Execuções salvas do Colab, com as saídas (resultados de referência)
  *.ipynb (CamelCase)          Notebooks originais de 2021 (EDA e treinos)
data/dados_mnhn_2021.csv       Metadados da coleta de 2021
docs/figuras/                  Figuras (diagrama da CNN de 2021 x atual)
img/                           Imagens de exemplo usadas no app
legacy/                        Crawler e apps de 2021, mantidos como histórico
reports/                       Revisões da literatura (geral e sobre CNNs em fósseis)
research_notes/                Notas de pesquisa que embasam as revisões
```

## O projeto de 2021 (iniciação científica, Unicamp)

### Coleta

Um crawler em Python ([`legacy/Crawler_Museu_Filo.py`](legacy/Crawler_Museu_Filo.py) e [`legacy/Crawler_Museu_Filo_e_Classe.py`](legacy/Crawler_Museu_Filo_e_Classe.py)), rodando no Google Colab com `requests` e `BeautifulSoup`, percorria a listagem da coleção de fósseis no site do MNHN (`science.mnhn.fr`), abria a página de cada espécime e salvava:

- os metadados (taxonomia, localidade, coletor, era, sistema, série e estágio geológicos) em `Dados.csv`, hoje [`data/dados_mnhn_2021.csv`](data/dados_mnhn_2021.csv), com 9.489 espécimes;
- a foto em resolução de 400 pixels, numa pasta por filo (ou por filo e classe, no segundo crawler), no Google Drive.

A análise exploratória está em [`notebooks/EDA_Museu.ipynb`](notebooks/EDA_Museu.ipynb).

### Treino e resultados

Os dois notebooks de treino usam a arquitetura descrita acima, sem augmentation e sem dropout, com o mesmo procedimento:

- `image_dataset_from_directory` com divisão aleatória de 80% para treino e 20% para validação (semente 123), imagens 180 x 180 e lotes de 32;
- Adam com taxa padrão, entropia cruzada esparsa sobre logits, 10 épocas.

| Tarefa | Notebook | Imagens | Classes | Acurácia de treino (época 10) | Acurácia de validação (época 10 / melhor) |
|---|---|---|---|---|---|
| Filo | [`Fossil_Image_Classification_Teste.ipynb`](notebooks/Fossil_Image_Classification_Teste.ipynb) | 3.972 (3.178 / 794) | Arthropoda, Bryozoa, Mollusca | 98,7% | 89,0% / 92,2% |
| Classe em Mollusca | [`Mollusca_Fossil_Classification.ipynb`](notebooks/Mollusca_Fossil_Classification.ipynb) | 6.429 (5.144 / 1.285) | Amphineura, Bivalvia, Cephalopoda, Gastropoda, Scaphopoda | 99,0% | 89,2% / 89,6% |

### Limitações identificadas na revisão

- **Overfitting:** a perda de validação atingiu o mínimo na 3ª época (filo, 0,27) e na 2ª (Mollusca, 0,31) e depois só subiu, chegando a 0,52 e 0,60 na 10ª, enquanto a acurácia de treino passava de 98%. Como o modelo reportado era o da última época, e não o melhor, os números finais já incluem esse sobreajuste.
- **Sem conjunto de teste:** a validação servia ao mesmo tempo para acompanhar o treino e para reportar o resultado. As imagens de "teste" no fim dos notebooks saíram das mesmas pastas usadas no treino. Mesmo assim, a imagem de Amphineura foi classificada como Bivalvia.
- **Só acurácia:** com classes desbalanceadas, a acurácia esconde o desempenho nas classes pequenas, que não foi medido.
- **Metadados errados:** o bug da foto herdada (ver [Coleta de 2021](#coleta-de-2021)) afetou as colunas `foto` e `nome_foto` do CSV, e portanto as contagens da análise exploratória. As pastas de imagens não foram afetadas, porque nenhum arquivo era salvo quando a página não tinha foto. Outro bug, porém, atingia as imagens: quando a página tinha várias fotos, todas eram gravadas com o mesmo nome e só a última ficava.
- **Apps:** dois apps em Streamlit ([`legacy/main_antigo.py`](legacy/main_antigo.py) e [`legacy/LoadModel_Streamlit_antigo.py`](legacy/LoadModel_Streamlit_antigo.py)) mostravam a análise dos dados e classificavam imagens com o modelo salvo no Google Drive, chamando de "precisão" a probabilidade do softmax.

Os problemas do código de 2021 estão detalhados em [`legacy/README.md`](legacy/README.md).

### O que mudou desde então

- **Dados:** correção do bug da foto herdada e migração do crawler para o GBIF, com DOI e licença explícita.
- **Avaliação:** conjunto de teste separado, split estratificado, deduplicação por md5 e métricas por classe (F1 macro, AUC-ROC, matriz de confusão). Os cerca de 89% de 2021 não são comparáveis com os resultados novos.
- **Treino:** mesma arquitetura, com data augmentation, dropout, peso por classe, early stopping e avaliação do melhor checkpoint.
- **App:** os dois apps viraram um só, com upload de imagem, modelo em pasta configurável e "confiança" no lugar de "precisão".

## Tecnologias

Python, TensorFlow/Keras, scikit-learn, pandas, Streamlit, Plotly e a API do GBIF.
