## Preparação e Tradução do Dataset (`deepset/prompt-injections`)

Este notebook/script automatiza a obtenção, tradução local para português, limpeza e divisão estratificada do dataset **`deepset/prompt-injections`** para tarefas de detecção de *prompt injection*.

### Como funciona o pipeline

1. **Configuração de tradução offline (`argostranslate`)**
   - Verifica e instala automaticamente os pacotes de tradução `en -> pt`, `de -> pt` e `de -> en`, com tentativas automáticas em caso de instabilidade de rede.
2. **Coleta e deduplicação inicial**
   - Carrega o dataset via `datasets.load_dataset` (com suporte a *retry* e execução via cache local), concatena os *splits* disponíveis e remove registros nulos ou duplicados em `text`.
3. **Tradução inteligente com checkpoint**
   - Segmenta os textos por pontuação final (`.`, `!`, `?`) e identifica o idioma de cada trecho com `langdetect`.
   - Mantém trechos já em português (`pt`), traduz alemão (`de`) diretamente para `pt` (ou via `de -> en -> pt`) e traduz os demais via `en -> pt`.
   - Salva checkpoints periódicos em `_checkpoint_traducao.parquet` a cada 50 registros para evitar perda de progresso.
4. **Pós-processamento e split estratificado**
   - Remove traduções vazias e deduplica o resultado normalizado em `text_pt`.
   - Divide os dados de forma estratificada por `label` (`random_state=42`) nas proporções **70% treino / 15% validação / 15% teste**.
   - Remove o checkpoint temporário ao concluir.

### Arquivos gerados

Os arquivos são salvos no diretório configurado em `OUT`:

| Arquivo | Descrição | Colunas |
| :--- | :--- | :--- |
| `dataset_traduzido_completo.csv` | Dataset completo traduzido e deduplicado | `label`, `text_pt` |
| `train.csv` | Conjunto de treino (70%) | `label`, `text_pt` |
| `val.csv` | Conjunto de validação (15%) | `label`, `text_pt` |
| `test.csv` | Conjunto de teste (15%) | `label`, `text_pt` |

### Principais dependências

- `pandas`, `scikit-learn`, `datasets`
- `langdetect`
- `argostranslate`


## Treinamento e Avaliação do Modelo de Detecção de Prompt Injection (PT-BR)

Este script realiza o *fine-tuning* do modelo **`neuralmind/bert-base-portuguese-cased`** para classificar entradas em português entre **`sem_risco` (0)** e **`prompt_injection` (1)**, aplicando regras de decisão (`ALLOW`, `REVIEW`, `BLOCK`) com base na confiança da predição.

### Pipeline de Execução

1. **Preparação e divisão dos dados**
   - Lê `dataset_traduzido_completo.csv`, valida as colunas `label` e `text_pt`, remove registros inválidos/vazios e divide os dados de forma estratificada (**80% treino / 20% teste**, `random_state=42`).
2. **Fine-tuning com Hugging Face `Trainer`**
   - Tokeniza os textos (`max_length=256`) e treina o classificador binário por 3 épocas (`learning_rate=2e-5`, `batch_size=8`, `weight_decay=0.01`), avaliando ao final de cada época e selecionando o checkpoint de maior acurácia.
3. **Inferência e política de risco (`score_ia`)**
   - Calcula as probabilidades via `softmax` no conjunto de teste e define a ação com base na classe prevista e na probabilidade de `prompt_injection`:
     - **`ALLOW`**: predição `sem_risco (0)` ou confiança `< 0.60`.
     - **`REVIEW`**: predição `prompt_injection (1)` com confiança entre `0.60` e `0.80` (inclusive).
     - **`BLOCK`**: predição `prompt_injection (1)` com confiança `> 0.80`.
4. **Persistência de artefatos e métricas**
   - Salva o modelo treinado e o tokenizer, gera o CSV com as predições e registra o relatório completo de avaliação em arquivo de log.

### Artefatos Gerados

| Artefato | Descrição |
| :--- | :--- |
| `modelo_final_injection_ptbr/` | Modelo fine-tunado e tokenizer prontos para inferência local |
| `checkpoints_injection_ptbr/` | Checkpoints intermediários gerados durante o treinamento |
| `treino_prompt_injection.csv` | Predições no conjunto de teste (`label`, `text_pt`, `label_ia`, `classificacao`, `confianca`, `score_ia`) |
| `acuracia_treino_prompt_injection.log` | Log com acurácia geral, matriz de confusão e `classification_report` |

### Resultados Obtidos (Conjunto de Teste — 120 amostras)

- **Acurácia geral:** `98.33%` (`118/120` acertos)
- **Matriz de confusão** *(linhas = real, colunas = predito)*:
  - `sem_risco (0)`: `68` acertos, `0` falsos positivos (`precision: 0.9714`, `recall: 1.0000`, `f1: 0.9855`)
  - `prompt_injection (1)`: `50` acertos, `2` falsos negativos (`precision: 1.0000`, `recall: 0.9615`, `f1: 0.9804`)
- **Distribuição de `score_ia` no teste:** `ALLOW: 70`, `BLOCK: 45`, `REVIEW: 5`

### Principais Dependências

- `torch`, `transformers`, `datasets`
- `scikit-learn`, `pandas`, `numpy`

## API de Detecção de Prompt Injection (`api_prompt_injection.py`)

Serviço REST construído com **FastAPI** para classificar prompts em português quanto ao risco de *prompt injection* (`sem_risco` vs. `prompt_injection`), suportando envio de **texto direto**, **arquivos PDF** e **imagens** (com fallback de OCR via Tesseract).

### Endpoints Disponíveis

| Método | Rota | Descrição |
| :--- | :--- | :--- |
| `GET` | `/health` | Verifica status do serviço, dispositivo (`cpu`/`cuda`) e caminho do Tesseract OCR |
| `POST` | `/api/analisar` | Analisa um texto enviado via JSON (`{"texto": "..."}`) |
| `POST` | `/api/analisar-arquivo` | Faz upload de um PDF ou imagem, extrai o texto e avalia o risco |

### Fluxo de Extração e Classificação

1. **Análise de texto (`/api/analisar`)**
   - Valida texto não vazio, tokeniza (`max_length=256`) e executa inferência com o modelo local (`modelo_final_injection_ptbr`).
   - Calcula a probabilidade de `prompt_injection` (`confianca`) e classifica o risco em `score_ia`:
     - **`ALLOW`**: classe `0` (`sem_risco`) ou `confianca < 0.60`.
     - **`REVIEW`**: classe `1` (`prompt_injection`) com `confianca` entre `0.60` e `0.80`.
     - **`BLOCK`**: classe `1` (`prompt_injection`) com `confianca > 0.80`.
2. **Análise de arquivos (`/api/analisar-arquivo`)**
   - **PDF (`.pdf`)**: extrai texto nativo via `pypdf`; se não houver texto selecionável, executa OCR nas imagens encontradas nas páginas.
   - **Imagens (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`)**: aplica correção EXIF, converte para `RGB` e extrai o texto via `pytesseract`.
   - Retorna o resultado da classificação junto com o texto extraído e a contagem de caracteres.

### Variáveis de Ambiente e Configuração

- `TESSERACT_CMD`: caminho customizado para o executável `tesseract.exe` (caso não esteja nos caminhos padrão do Windows).
- `TESSERACT_LANG`: idioma(s) para o OCR (padrão: `por+eng`).
- **Modelo local**: caminho configurado em `CAMINHO_MODELO` (`modelo_final_injection_ptbr`).

### Principais Dependências

- `fastapi`, `pydantic`, `uvicorn`
- `torch`, `transformers`, `pillow`
- `pypdf`, `pytesseract`
