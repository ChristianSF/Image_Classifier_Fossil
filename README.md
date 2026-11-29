# Classificação de fósseis por imagem

Classificação automática de fósseis a partir de fotografias de acervos de museus, com o objetivo de apoiar a organização e a identificação de coleções paleontológicas.

O projeto começou em 2021 como iniciação científica na Unicamp, com imagens da [coleção de fósseis do Muséum national d'Histoire naturelle](https://www.gbif.org/dataset/b275a4c1-9859-4f3c-8ead-d86dde820fbc) (MNHN, Paris) e redes neurais convolucionais. Hoje ele continua como parte de um mestrado em Ciência da Computação na UNIFESP, voltado a visão computacional e modelos de linguagem.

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

A coleção F do MNHN é publicada no GBIF sob licença CC BY 4.0. Contagens de novembro de 2026, com a taxonomia GBIF Backbone (o notebook usa o Catalogue of Life, que dá números parecidos, por exemplo cerca de 25,5 mil para Mollusca; os valores finais são os do download com DOI):

| | Espécimes com imagem |
|---|---|
| Total do dataset | 138.792 |
| Com filo na taxonomia do GBIF | cerca de 58 mil |
| Mollusca | 24.937 (Gastropoda 13.030, Bivalvia 7.506, Cephalopoda 4.084, Polyplacophora 111, Scaphopoda 78) |
| Arthropoda | 4.668 (Insecta 1.574, Malacostraca 1.276, Trilobita 1.206, outras) |
| Bryozoa | 2.300 (Gymnolaemata 1.232, Stenolaemata 1.059) |

O notebook [`notebooks/coleta_gbif.ipynb`](notebooks/coleta_gbif.ipynb) pede um download ao GBIF (Darwin Core Archive, com DOI citável), monta os metadados e baixa as imagens para o Google Drive, uma por espécime, em `imagens/<filo>/<gbifID>.jpg`.

**Situação atual:** os metadados são obtidos normalmente pelo GBIF, mas o servidor de imagens do MNHN (`mediaphoto.mnhn.fr`) recusa downloads automáticos (HTTP 403, proteção da Cloudflare). O acesso em lote às imagens foi solicitado ao MNHN, com apoio do GBIF France. O notebook testa o acesso com poucas imagens e para antes do download completo se receber 403.

### Coleta de 2021

[`data/dados_mnhn_2021.csv`](data/dados_mnhn_2021.csv) tem os metadados de 9.489 espécimes coletados do site do MNHN pelo crawler de 2021 (em `legacy/`). O crawler tinha um bug: quando a página não tinha imagem, ele repetia a foto do espécime anterior. Isso afetou 2.981 registros. [`fossil/metadata.py`](fossil/metadata.py) corrige o problema e deixa 6.508 espécimes com foto válida.

### Como citar

Ao usar os dados, cite o DOI do download do GBIF impresso pelo notebook, no formato:

> GBIF.org (data) GBIF Occurrence Download https://doi.org/10.15468/dl.xxxxxx

e credite o MNHN e os autores das fotos, que ficam nas colunas `autor_imagem` e `licenca_imagem` de `metadados_gbif.csv`.

## Pipeline

```
coleta_gbif.ipynb        GBIF -> metadados_gbif.csv + imagens/<classe>/*.jpg (Google Drive)
preparar_splits.py       imagens/ -> deduplicação por md5 -> split estratificado (CSV)
treinar_baseline.py      CSV de splits -> treino -> avaliação no teste -> métricas e modelo
streamlit_app.py         análise dos dados + classificador com upload de imagem
```

## Como usar

O projeto foi pensado para rodar no Google Colab.

```bash
!git clone https://github.com/ChristianSF/Image_Classifier_Fossil
%cd Image_Classifier_Fossil
!pip install -q -r requirements.txt
```

### 1. Coleta

Abra [`notebooks/coleta_gbif.ipynb`](notebooks/coleta_gbif.ipynb) no Colab. É preciso uma conta gratuita no [GBIF](https://www.gbif.org), com as credenciais guardadas nos Secrets do Colab como `GBIF_USER`, `GBIF_PWD` e `GBIF_EMAIL`.

### 2. Split

Qualquer pasta com uma subpasta por classe serve (o nome da subpasta vira o rótulo):

```bash
!python scripts/preparar_splits.py --imagens "/content/drive/MyDrive/Image_Classifier_Fossil/gbif_mnhn/imagens" --saida data/splits_filo.csv
```

Imagens idênticas (mesmo md5) são removidas, inclusive a mesma imagem com rótulos diferentes, e classes com menos de `--min-por-classe` imagens (padrão 20) são descartadas. O split padrão é 70/15/15, estratificado.

### 3. Treino e avaliação

```bash
!python scripts/treinar_baseline.py --splits data/splits_filo.csv --saida modelos/filo_cnn
```

Gera em `--saida`: `modelo.keras`, `classes.json`, `metricas.json`, `relatorio.txt`, `matriz_confusao.csv`, `curvas_roc.csv` e `historico.csv`. Para reproduzir o setup de 2021, use `--sem-augmentation --sem-peso-classes --epocas 10`.

### 4. App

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
  coleta_gbif.ipynb            Coleta pelo GBIF para o Google Drive
  *.ipynb (CamelCase)          Notebooks originais de 2021 (EDA e treinos)
data/dados_mnhn_2021.csv       Metadados da coleta de 2021
img/                           Imagens de exemplo usadas no app
legacy/                        Crawler e apps de 2021, mantidos como histórico
```

## Histórico: o que mudou desde 2021

- **Dados:** correção do bug da foto herdada e migração do crawler para o GBIF, com DOI e licença explícita.
- **Avaliação:** os notebooks de 2021 usavam só treino e validação (80/20), com a validação também guiando o treino. Agora há conjunto de teste separado, deduplicação e métricas por classe. Os cerca de 89% de acurácia de validação de 2021, com 99% no treino, indicavam overfitting e não são comparáveis com os resultados novos.
- **Treino:** mesma arquitetura, com data augmentation, dropout, peso por classe, early stopping e avaliação do melhor checkpoint.
- **App:** os dois apps de 2021 viraram um só, com upload de imagem, modelo em pasta configurável e "confiança" no lugar de "precisão" para a probabilidade do softmax.

Os problemas do código de 2021 estão descritos em [`legacy/README.md`](legacy/README.md).

## Tecnologias

Python, TensorFlow/Keras, scikit-learn, pandas, Streamlit, Plotly e a API do GBIF.
