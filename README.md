# AI Engineering · Coderhouse

Pre-entregas del curso **AI Engineering (Coderhouse)**, en Python 3.11+.

| Pre-entrega | Qué es | Código | Script de prueba |
|---|---|---|---|
| [1 · Cliente de LLM robusto y asíncrono](#pre-entrega-1-cliente-de-llm-robusto-y-asíncrono) | Una interfaz asíncrona común para OpenAI y Anthropic, con streaming y errores controlados | `llm_client/` | `main.py` |
| [2 · Pipeline de procesamiento validado](#pre-entrega-2-pipeline-de-procesamiento-validado) | Una cadena LCEL que extrae tecnologías, criticidad y un resumen técnico de un texto, validados con Pydantic | `entity_pipeline/` | `run_pipeline.py` |
| [3 · Sistema de recuperación semántica local (RAG)](#pre-entrega-3-sistema-de-recuperación-semántica-local-rag) | Un RAG que responde con la documentación de `data/`, cita sus fuentes y dice "No lo sé" si la respuesta no está | `rag/` | `ingest.py` y `run_rag.py` |
| [4 · Sistema RAG escalable en la nube con Pinecone](#pre-entrega-4-sistema-rag-escalable-en-la-nube-con-pinecone) | Ingesta incremental a Pinecone Serverless con metadatos, recuperador híbrido BM25 + vectores y evaluación con Recall@5 y Precision@5 | `hybrid_rag/` | `init_index.py`, `ingest_pinecone.py`, `buscar.py` y `evaluate.py` |

Cada pre-entrega reutiliza piezas de las anteriores: la configuración (`Settings`) y la
clasificación de errores de la 1, el armado del modelo y los logs de la 2, y la carga y el
chunking de documentos de la 3.

## Instalación

Requisitos: Python 3.11+ y [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # crea el entorno e instala dependencias, incluidas las de desarrollo
cp .env.example .env         # completá al menos una API key
```

Sin uv:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # solo para ejecutar los scripts
pip install -r requirements-dev.txt    # además, pytest y ruff para correr los tests
```

### Variables de entorno

| Variable | Default | Validación |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` o `anthropic` |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | vacía | se guardan como `SecretStr`; vacía = proveedor no configurado |
| `OPENAI_MODEL` | `gpt-4o-mini` | texto no vacío |
| `OPENAI_TEMPERATURE` | `0.7` | entre 0 y 2 (solo Pre-entrega 1; la extracción usa 0) |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | texto no vacío (para pruebas más baratas: `claude-haiku-5-5`) |
| `ANTHROPIC_EFFORT` | `low` | `low`, `medium`, `high`, `xhigh` o `max` |
| `LLM_MAX_TOKENS` | `16000` | entre 1 y 128 000 |
| `LLM_TIMEOUT_SECONDS` | `60` | mayor a 0 y hasta 600 |
| `LLM_MAX_ATTEMPTS` | `3` | entre 1 y 10 |
| `LLM_BASE_DELAY_SECONDS` / `LLM_MAX_DELAY_SECONDS` | `1` / `20` | la base no puede superar al máximo |
| `RAG_DATA_DIR` | `data` | carpeta con los `.md` / `.txt` a indexar |
| `RAG_VECTORSTORE_DIR` | `vectorstore` | carpeta donde ChromaDB guarda la base (no se versiona) |
| `RAG_EMBEDDING_CACHE_DIR` | `.cache/fastembed` | dónde queda el modelo de embeddings descargado (no se versiona) |
| `RAG_EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | modelo de embeddings local (fastembed) |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `120` / `20` | en tokens del modelo de embeddings, que lee hasta 128; el solapamiento tiene que ser menor que el tamaño |
| `RAG_TOP_K` | `4` | entre 3 y 5 fragmentos por pregunta |
| `RAG_MIN_RELEVANCE` | `0.45` | similitud coseno mínima, entre 0 y 1, para pasarle un fragmento al LLM |
| `PINECONE_API_KEY` | vacía | `SecretStr`; obligatoria para la Pre-entrega 4 |
| `INDEX_NAME` | `nimbus-docs` | minúsculas, números y guiones, hasta 45 caracteres (reglas de Pinecone) |
| `PINECONE_NAMESPACE` | `docs-nimbus` | namespace del índice donde vive este corpus |
| `PINECONE_CLOUD` / `PINECONE_REGION` | `aws` / `us-east-1` | dónde se crea el índice serverless |
| `HYBRID_DATA_DIRS` | `["data", "data/ampliado"]` | lista JSON de carpetas a indexar en Pinecone |
| `HYBRID_EMBEDDING_MODEL` | `text-embedding-3-small` | `text-embedding-3-small` (1536 dimensiones) o `text-embedding-3-large` (3072); usa `OPENAI_API_KEY` |
| `HYBRID_CHUNK_SIZE` / `HYBRID_CHUNK_OVERLAP` | `500` / `50` | en tokens de `tiktoken` del modelo de embeddings |
| `HYBRID_TOP_K` / `HYBRID_FETCH_K` | `5` / `10` | fragmentos que devuelve el sistema / candidatos que aporta cada buscador antes de fusionar |
| `HYBRID_SEMANTIC_WEIGHT` | `0.5` | peso de la búsqueda vectorial en la fusión; BM25 recibe el resto |

Un valor fuera de rango corta el arranque con un mensaje claro, antes de llamar a cualquier API.
El `.env` se lee siempre desde la raíz del proyecto, sin importar desde qué carpeta se ejecute.

### Tests

```bash
uv run pytest           # 244 tests, sin red ni API keys
uv run ruff check .
```

Salida en Python 3.11, la versión del entorno de corrección (`.python-version` la fija):

```text
$ uv run python --version
Python 3.11.15
$ uv run pytest -q
........................................................................ [ 29%]
........................................................................ [ 59%]
........................................................................ [ 88%]
............................                                             [100%]
244 passed, 1 warning in 19.90s
```

Con pip, después de `pip install -r requirements-dev.txt`: `pytest` y `ruff check .`.

Los tests usan los SDK reales contra respuestas HTTP simuladas: así se prueba que el request que
sale y la respuesta que vuelve se traducen bien, incluidos los errores 401, 402, 429, 500 y 529,
el streaming, las conexiones que se cortan, las respuestas cortadas por límite de tokens y los
rechazos del modelo.

### Estructura

```
llm_client/                 # Pre-entrega 1
├── schemas.py              # modelos Pydantic: mensajes, configuración, respuesta y error
├── settings.py             # lectura y validación del .env (pydantic-settings)
├── errors.py               # LLMError y traducción de excepciones de los SDK a ErrorInfo
├── manager.py              # AsyncLLMManager: elige proveedor, reintenta y normaliza
└── clients/
    ├── base.py             # BaseLLMClient (ABC): generate(), stream(), aclose()
    ├── openai_client.py    # OpenAIClient sobre AsyncOpenAI
    └── anthropic_client.py # AnthropicClient sobre AsyncAnthropic
entity_pipeline/            # Pre-entrega 2
├── schemas.py              # contrato Pydantic: ExtraccionTecnica, Criticidad, SolicitudDeExtraccion
└── chain.py                # prompt + LLM con salida estructurada + validación + reintentos + logs
main.py                     # script de la Pre-entrega 1: modo normal y streaming
run_pipeline.py             # script de la Pre-entrega 2: extracción sobre textos de ejemplo
rag/                        # Pre-entrega 3
├── settings.py             # RagSettings: carpetas, modelo de embeddings, chunking, top_k (3 a 5)
├── embeddings.py           # LocalEmbeddings: embeddings ONNX en la máquina, sin API key
├── ingest.py               # carga, limpieza, chunking, persistencia en ChromaDB, control de embeddings
├── schemas.py              # contrato Pydantic: SolicitudRAG, RespuestaDelModelo, RespuestaRAG, Fuente
└── chain.py                # cadena LCEL asíncrona y get_rag_response
data/                       # dataset de la Pre-entrega 3: 4 documentos .md
├── ampliado/               # 8 documentos más que suma la Pre-entrega 4
└── catalogo.json           # categoría y etiquetas de cada documento (metadatos de la 4)
ingest.py                   # script de la Pre-entrega 3: indexa data/ en ./vectorstore
run_rag.py                  # script de la Pre-entrega 3: responde preguntas con RAG
hybrid_rag/                 # Pre-entrega 4
├── settings.py             # HybridSettings: Pinecone, embeddings, chunking, top_k y pesos
├── infra.py                # ensure_index (serverless) y PineconeNamespace (lotes y reintentos)
├── clients.py              # clientes de Pinecone y de embeddings de OpenAI
├── ingest.py               # chunking con metadatos y sincronización incremental del namespace
├── lexical.py              # tokenizador para BM25: minúsculas, sin tildes ni stopwords
├── system.py               # RAGSystem: EnsembleRetriever (Pinecone + BM25), filtro por categoría
└── evaluation.py           # Recall@k, Precision@k, MRR y reporte
evaluacion/golden_set.json  # benchmark: 18 preguntas con su documento esperado
init_index.py               # script de la Pre-entrega 4: crea o verifica el índice
ingest_pinecone.py          # script de la Pre-entrega 4: sube data/ a Pinecone
buscar.py                   # script de la Pre-entrega 4: búsqueda híbrida desde la consola
evaluate.py                 # script de la Pre-entrega 4: métricas contra el golden set
tests/
```

---

## Pre-entrega 1: Cliente de LLM robusto y asíncrono

Un cliente asíncrono que habla con **OpenAI** y **Anthropic** a través de una sola interfaz, con
streaming de tokens, validación con Pydantic y manejo de errores que no corta el programa.

```python
from llm_client import AsyncLLMManager, Provider, Settings

async with AsyncLLMManager(Settings()) as llm:
    con_el_default = await llm.generate("¿Qué es la entropía?")
    con_claude = await llm.generate("¿Qué es la entropía?", provider=Provider.ANTHROPIC)

    async for token in llm.stream("¿Qué es la entropía?"):
        print(token, end="", flush=True)
```

```bash
uv run main.py                      # pregunta "¿Qué es la entropía?" a cada proveedor con key
uv run main.py --provider anthropic
```

### Qué resuelve

| Requisito | Dónde está |
|---|---|
| **Intercambiabilidad**: elegir OpenAI o Anthropic bajo una interfaz común | `AsyncLLMManager` (`llm_client/manager.py`) crea el cliente según `LLM_PROVIDER` o el argumento `provider=`. Los dos clientes heredan de `BaseLLMClient` y devuelven el mismo `ModelResponse`. |
| **Asincronía**: ninguna llamada bloquea el event loop | Se usan `AsyncOpenAI` y `AsyncAnthropic`; todo es `async`/`await`. |
| **Streaming**: generador asíncrono de tokens | `stream()` es un `async def` con `yield` que recorre el stream del SDK con `async for`. |
| **Validación con Pydantic** | `llm_client/schemas.py`: `ChatMessage`, `ChatRequest`, `LLMConfig`, `RetryPolicy`, `ModelResponse`, `ErrorInfo`. La configuración del `.env` se valida con `pydantic-settings`. |
| **Resiliencia**: fallos de red y rate limiting sin romper el flujo | Reintentos con backoff exponencial y jitter, respeto de `Retry-After`, errores normalizados en `ErrorInfo`. |

### Decisiones de diseño

**Una interfaz, dos proveedores.** Las diferencias entre SDK quedan dentro de cada cliente:

| | OpenAI | Anthropic |
|---|---|---|
| Prompt de sistema | va como mensaje con `role: system` | se saca de la lista y va en el parámetro `system` |
| Texto de la respuesta | `choices[0].message.content` | concatenación de los bloques `text` de `content` (se ignoran los de `thinking`) |
| Streaming | `chat.completions.create(stream=True)` | `messages.stream()` → `text_stream` |
| Creatividad | `temperature` | `effort` (desde la API `2026-10-21`, Anthropic rechaza `temperature`) |

`LLMConfig` valida esa última fila: pedir `temperature` para Anthropic o `effort` para OpenAI es
un error de configuración.

**Errores con forma conocida.** Cada cliente atrapa las excepciones de su SDK y las de red
(`httpx2`, TLS y cierre de conexión), y las convierte en `LLMError` con un `ErrorInfo` (`kind`,
`status_code`, `retry_after_seconds`, `attempts`, `retryable`). El resto del código nunca ve una
excepción de `openai`, `anthropic` ni de la conexión. Si el error llega como evento dentro de un
stream que ya respondió 200, se clasifica por su tipo (`overloaded_error`, `rate_limit_error`,
etc.) y queda con `status_code: null`.

| `kind` | Origen | ¿Se reintenta? |
|---|---|---|
| `rate_limit` | HTTP 429 o `rate_limit_error` | sí, esperando lo que pide `Retry-After`* |
| `timeout`, `connection` | timeout, red caída o conexión cortada | sí |
| `provider_unavailable` | HTTP 5xx, 529 o `overloaded_error` | sí |
| `quota_exceeded` | 429 `insufficient_quota` de OpenAI, 402 de Anthropic | no: reintentar no recupera crédito |
| `authentication` | HTTP 401/403 (key inválida) | no |
| `invalid_request` | otros 4xx | no |

\* Si `Retry-After` pide esperar más que `LLM_MAX_DELAY_SECONDS`, no se reintenta: se devuelve el
error con `retry_after_seconds` para que quien llama decida cuándo volver a intentar.

**Reintentos en un solo lugar.** Los SDK se crean con `max_retries=0` y el `AsyncLLMManager`
reintenta con backoff exponencial y jitter (`RetryPolicy`). Así hay una sola política y queda
registrada en los logs.

**El programa no se cae.**
- `generate()` nunca lanza por un fallo del proveedor: devuelve un `ModelResponse` con `ok=False` y
  el `error` estructurado.
- `stream()` reintenta solo si el fallo ocurre **antes del primer token** (después repetiría texto
  ya mostrado). Si no se recupera, lanza `LLMError` con el mismo `ErrorInfo`, y `main.py` lo atrapa.
- Lo único que lanza `ValueError` es un error del programador: un prompt vacío, una conversación que
  no termina en un mensaje del usuario, o un proveedor sin API key (`ConfigurationError`).

### Salida de ejemplo

Con una key inválida, el programa informa y sigue con el siguiente modo y proveedor:

```
=== anthropic · modo normal ===
La llamada falló, pero el programa sigue. Error estructurado:
{
  "kind": "authentication",
  "provider": "anthropic",
  "message": "Error code: 401 - ... invalid x-api-key ...",
  "status_code": 401,
  "retry_after_seconds": null,
  "attempts": 1,
  "retryable": false
}
```

Sin red, los errores de conexión se reintentan antes de informar:

```
INFO llm_client.manager: anthropic respondió connection (intento 1/3); reintento en 0.9 s
INFO llm_client.manager: anthropic respondió connection (intento 2/3); reintento en 1.6 s
```

---

## Pre-entrega 2: Pipeline de procesamiento validado

Un pipeline que recibe un párrafo técnico (una descripción de arquitectura o un log de error) y
devuelve un objeto `ExtraccionTecnica` validado: las tecnologías que nombra, el nivel de
criticidad y un resumen técnico.

```python
from entity_pipeline import build_extraction_chain, extract
from llm_client import Settings

chain = build_extraction_chain(Settings())
resultado = await extract(chain, "ERROR payment-service: FATAL: too many clients already")
print(resultado.model_dump_json(indent=2))
```

```bash
uv run run_pipeline.py                         # procesa en paralelo los 3 textos de ejemplo
uv run run_pipeline.py "Texto propio a analizar"
uv run run_pipeline.py --provider anthropic
```

Sin `--provider`, usa `LLM_PROVIDER` si tiene key, o el otro proveedor configurado.

### Qué resuelve

| Componente | Dónde está |
|---|---|
| **Esquema Pydantic** con `tecnologias` (lista), `nivel_de_criticidad` (enum `baja`/`media`/`alta`) y `resumen_tecnico` | `entity_pipeline/schemas.py`: `ExtraccionTecnica` y `Criticidad`. El texto de entrada también se valida (`SolicitudDeExtraccion`). |
| **Prompt template** modular con el texto y las instrucciones de formato | `build_prompt()` en `chain.py`: un `ChatPromptTemplate` con las variables `{texto}` y `{format_instructions}`. Las instrucciones se generan desde las descripciones de los campos del esquema. |
| **Cadena LCEL** Prompt + LLM + Output Parser | `prompt \| llm.with_structured_output(ExtraccionTecnica) \| validar_extraccion` en `build_extraction_chain()`. |
| **Resiliencia**: reintento si el JSON llega mal formado o incompleto | `.with_retry(...)` sobre el modelo y la validación, con backoff exponencial y jitter; hasta `LLM_MAX_ATTEMPTS` intentos. |
| **Ejecución asíncrona y logs** | `extract()` usa `await chain.ainvoke(...)`; `run_pipeline.py` procesa los textos en paralelo con `asyncio.gather`. Un callback de LangChain (`PipelineLogger`) registra cada llamada, cada respuesta, cada validación y cada reintento. |

### Restricciones del contrato

- `tecnologias`: al menos una; se recortan espacios y se quitan los duplicados sin importar
  mayúsculas (`Kafka` y `kafka` cuentan como una).
- `nivel_de_criticidad`: solo `baja`, `media` o `alta`. La regla para elegir va en la descripción
  del campo, así que el modelo la recibe en el esquema y en el prompt.
- `resumen_tecnico`: no vacío y de hasta 600 caracteres.
- No se aceptan campos que no estén en el contrato (`extra="forbid"`).
- El texto de entrada no puede estar vacío ni superar los 20 000 caracteres.

### Salida de ejemplo

Para el log de error de los ejemplos (los valores exactos dependen del modelo):

```json
{
  "tecnologias": [
    "psycopg",
    "PostgreSQL"
  ],
  "nivel_de_criticidad": "alta",
  "resumen_tecnico": "El servicio de pagos no puede abrir conexiones a PostgreSQL porque la base alcanzó su límite de clientes, y el checkout responde 503."
}
```

Si la primera respuesta del modelo no cumple el esquema, el log muestra la validación fallida y
el reintento:

```
INFO entity_pipeline.chain: Llamando a gpt-4o-mini
WARNING entity_pipeline.chain: La salida no cumple el esquema: tecnologias: Value error, el texto tiene que nombrar al menos una tecnología
INFO entity_pipeline.chain: Reintentando: intento 2
INFO entity_pipeline.chain: Llamando a gpt-4o-mini
INFO entity_pipeline.chain: Respuesta recibida: fin=stop, tokens=… entrada / … salida
INFO entity_pipeline.chain: Salida validada: 2 tecnologías, criticidad alta
```

El tercer ejemplo es un texto ambiguo, sin tecnologías claras: es la prueba de estrés. Si el
modelo devuelve una lista de tecnologías vacía, el validador la rechaza y la cadena reintenta. Como
el request se repite igual (en OpenAI, con `temperature=0`), lo más probable es que el error se
repita; al agotar los intentos, el script muestra el error estructurado y sigue con el resto:

```
=== texto ambiguo ===
La extracción falló, pero el programa sigue:
{
  "error": "salida_invalida",
  "detalle": "tecnologias: Value error, el texto tiene que nombrar al menos una tecnología"
}
```

### Decisiones de diseño

**Salida estructurada nativa en los dos proveedores.** `with_structured_output` usa
`method="json_schema"`: OpenAI recibe el esquema en `response_format` con `strict: true`, y
Anthropic en `output_config.format`. En Anthropic se evita el modo por tool calling porque obliga
a forzar `tool_choice`, y eso devuelve un 400 en Claude Opus 5.5.

**No se ignora el `finish_reason`.** Si el modelo cortó la respuesta por límite de tokens, el
objeto se descarta como incompleto aunque el JSON parcial pareciera válido, y se reintenta:

| | OpenAI | Anthropic |
|---|---|---|
| Respuesta cortada | `finish_reason: "length"`; el SDK lanza `LengthFinishReasonError` al parsear | `stop_reason: "max_tokens"`; el paso `validar_extraccion` lo revisa antes de aceptar el objeto y lanza `IncompleteOutputError` |
| JSON mal formado | `ValidationError` | `OutputParserException` |
| JSON válido que no cumple el esquema | `ValidationError` | `OutputParserException`, con el `ValidationError` como causa |
| El modelo se niega a responder | `ModelRefusalError` o `ContentFilterFinishReasonError` | `ModelRefusalError` (`stop_reason: "refusal"`) |

Cuando el JSON no cumple el esquema, los logs y la salida del script muestran el campo que falló y
por qué, con el mismo texto en los dos proveedores. Cualquier otro error inesperado en un texto se
informa como `"error": "inesperado"` y no frena el procesamiento de los demás.

**Qué se reintenta y qué no.** Se reintentan los errores de formato (JSON mal formado, campos que
no cumplen el contrato, respuesta incompleta) y los errores transitorios del proveedor (red,
timeout, 429 de rate limit, 5xx, 529). Para decidir sobre los errores del proveedor se reutiliza
la clasificación de la Pre-entrega 1 (`classify_sdk_error`). Una key inválida o la falta de cuota
no se reintentan: repetir la llamada no los arregla. Tampoco se reintenta cuando el modelo se
niega a responder; el script lo informa como `"error": "sin_respuesta"`. Los SDK se crean con
`max_retries=0`, así que los reintentos ocurren en un solo lugar, el `.with_retry()` de la cadena.

**Temperatura 0 en OpenAI.** Para extraer datos conviene que el modelo varíe lo menos posible, así
que la cadena usa `temperature=0` aunque `OPENAI_TEMPERATURE` diga otra cosa. En Anthropic no se
envía `temperature` (la API ya no la acepta) y se usa `ANTHROPIC_EFFORT`.

**Prompt sin f-strings.** El texto del usuario entra por la variable `{texto}` del
`ChatPromptTemplate` y las instrucciones por `{format_instructions}` (con `.partial()`), así
LangChain gestiona las variables y el prompt se puede cambiar sin tocar la cadena.

---

## Pre-entrega 3: Sistema de recuperación semántica local (RAG)

Un sistema RAG de punta a punta sobre la documentación interna de una plataforma ficticia,
**Nimbus**: cuatro documentos de `data/` sobre despliegues, incidentes, la API pública y
observabilidad. Recibe una pregunta, busca los fragmentos relevantes en una base vectorial
**ChromaDB** persistida en `./vectorstore` y genera una respuesta que usa solo esa información,
con sus fuentes. Si la respuesta no está en los documentos, responde **"No lo sé"**.

```python
from rag import get_rag_response

respuesta = await get_rag_response(chain, "¿Se puede desplegar un viernes?")
respuesta.respuesta  # texto basado solo en los documentos, o "No lo sé"
respuesta.fuentes  # [Fuente(archivo="despliegues.md", seccion="Ventanas de despliegue", ...)]
```

### Cómo se ejecuta

```bash
uv run ingest.py                       # fragmenta data/ y lo guarda en ./vectorstore
uv run run_rag.py                      # responde 3 preguntas de ejemplo (2 del tema, 1 fuera de tema)
uv run run_rag.py "¿Cuánto duran los tokens de acceso?"
uv run run_rag.py --solo-recuperar     # muestra qué fragmentos se recuperan, sin LLM ni API key
uv run ingest.py --rebuild             # reindexa aunque nada haya cambiado
```

`run_rag.py` corre la ingesta antes de responder, así que con una base ya indexada no repite
el trabajo. Para generar respuestas hace falta una API key de OpenAI o de Anthropic en el `.env`.
Los embeddings no necesitan ninguna: el modelo corre en la máquina y se descarga una sola vez
(unos 220 MB) en `.cache/fastembed`.

### Cómo funciona

| Paso | Dónde | Qué hace |
|---|---|---|
| 1. Carga | `rag/ingest.py` · `load_documents` | Lee los `.md` y `.txt` de `data/` y guarda el nombre del archivo como metadato |
| 2. Limpieza | `clean_text` | Saca caracteres basura, espacios repetidos y saltos de línea de más |
| 3. Chunking | `split_documents` | Corta primero por sección de Markdown (`#`, `##`), que queda como metadato. Si una sección supera `RAG_CHUNK_SIZE`, la parte con `RecursiveCharacterTextSplitter` (párrafo → línea → oración → palabra), con `RAG_CHUNK_OVERLAP` de solapamiento. Mide en **tokens del tokenizer del propio modelo de embeddings**, que trunca a 128: así ningún fragmento pierde su final al vectorizarse. Un `RAG_CHUNK_SIZE` mayor de lo que lee el modelo se rechaza |
| 4. Persistencia | `ingest` | Guarda los fragmentos en ChromaDB (`./vectorstore`, distancia coseno) con IDs deterministas (`despliegues.md#004`). Antes de indexar compara una huella de los documentos y de la configuración: si no cambió nada, no reindexa. La huella se escribe recién cuando todos los fragmentos quedaron guardados; si la vectorización falla, la colección queda sin huella y la próxima ingesta la reconstruye desde cero |
| 5. Recuperación | `rag/chain.py` · `retrieve` | Convierte la pregunta en embedding con **el mismo modelo** que indexó y trae los `RAG_TOP_K` (3 a 5) fragmentos más parecidos. Descarta los que no llegan a `RAG_MIN_RELEVANCE` |
| 6. Generación | `build_rag_chain` | `prompt | llm | PydanticOutputParser` con los fragmentos numerados como CONTEXTO. El prompt prohíbe usar conocimiento propio y obliga a responder "No lo sé" si el contexto no alcanza. Reintenta con backoff exponencial ante salidas inválidas y ante errores temporales del proveedor (429, 5xx, timeouts), con la misma política que la Pre-entrega 2 |
| 7. Fuentes | `cite_sources` | El modelo devuelve qué fragmentos usó; las fuentes (archivo, sección, ID, relevancia) salen de los **metadatos** de esos fragmentos, no del texto del modelo |

Toda la cadena es asíncrona: `get_rag_response` hace `await chain.ainvoke(...)`, la búsqueda usa
`asimilarity_search_with_relevance_scores` y el modelo se llama por su vía async.

### Salida de ejemplo

Ingesta, dos veces seguidas:

```text
$ uv run ingest.py
INFO rag.ingest: Indexados 25 fragmentos de 4 documentos en .../vectorstore
Listo: 25 fragmentos de 4 documentos guardados en .../vectorstore
$ uv run ingest.py
INFO rag.ingest: La colección 'nimbus_docs' ya está al día (25 fragmentos): no se reindexa
La base vectorial ya estaba al día (25 fragmentos): no se reindexó
```

Recuperación con los embeddings reales (`--solo-recuperar`): relevancia, si pasa el umbral, ID y
sección de cada fragmento.

```text
=== ¿Qué pasa si durante el canario la tasa de errores 5xx supera el 1 %? ===
0.495  usado=sí  despliegues.md#004  Criterios de rollback
0.487  usado=sí  despliegues.md#003  Flujo de despliegue
0.447  usado=no  api-publica.md#003  Límites de uso (rate limiting)
0.437  usado=no  incidentes.md#000  Niveles de severidad

=== ¿Cuál es la capital de Australia? ===
0.058  usado=no  despliegues.md#001  Ventanas de despliegue
0.039  usado=no  despliegues.md#000  Ventanas de despliegue
0.032  usado=no  api-publica.md#001  Versionado
0.024  usado=no  despliegues.md#003  Flujo de despliegue
```

Respuestas de `run_rag.py`. Esta corrida usó un servidor local que imita la API de OpenAI y
devuelve textos fijos, así que **la redacción de las respuestas es simulada**. Todo lo demás es
real: la recuperación, el prompt que se envía, el parseo con Pydantic y las fuentes.

```json
{
  "pregunta": "¿Qué pasa si durante el canario la tasa de errores 5xx supera el 1 %?",
  "respuesta": "Se hace rollback automático: si durante el canario la tasa de errores 5xx supera el 1 %, el despliegue vuelve a la versión anterior.",
  "encontrada": true,
  "fuentes": [
    {
      "archivo": "despliegues.md",
      "seccion": "Criterios de rollback",
      "fragmento_id": "despliegues.md#004",
      "relevancia": 0.495
    }
  ]
}
{
  "pregunta": "¿Cuál es la capital de Australia?",
  "respuesta": "No lo sé",
  "encontrada": false,
  "fuentes": []
}
```

```text
INFO rag.chain: Recuperados 2 de 4 fragmentos con relevancia >= 0.45: despliegues.md#004 (0.495), despliegues.md#003 (0.487), api-publica.md#003 (0.447), incidentes.md#000 (0.437)
INFO rag.chain: Recuperados 0 de 4 fragmentos con relevancia >= 0.45: despliegues.md#001 (0.058), ...
INFO rag.chain: Ningún fragmento supera la relevancia mínima: se responde sin llamar al modelo
INFO entity_pipeline.chain: Llamando a gpt-4o-mini
```

Con una API key en el `.env`, `uv run run_rag.py` hace la misma corrida contra el modelo real.

### Preguntas fuera de contexto

Hay dos barreras:

1. **Antes del LLM.** Si ningún fragmento llega a `RAG_MIN_RELEVANCE`, la cadena responde
   "No lo sé" sin llamar al modelo: no gasta tokens y no hay riesgo de que invente. El umbral
   (0.45) se calibró con el modelo de embeddings real y 17 preguntas: las 10 del tema traen su
   mejor fragmento con 0.48 a 0.69. Las 7 ajenas quedan debajo: "¿Cuál es la capital de
   Australia?" (0.06), "¿Cómo configuro Kubernetes en Nimbus?" (0.22) y hasta "¿Cuál es el
   sueldo de un ingeniero de guardia?" (0.44), que comparte palabras con la sección de guardias.
2. **En el LLM.** Si pasa algún fragmento del tema pero no contesta lo que se pregunta, el prompt
   obliga a responder exactamente "No lo sé". La cadena acepta también "No lo sé." con punto, lo
   normaliza, deja `encontrada` en `false` y `fuentes` vacía.

### Contrato Pydantic

- **`SolicitudRAG`** valida la pregunta antes de buscar: sin espacios sobrantes, de 3 a 1000
  caracteres.
- **`RespuestaDelModelo`** es lo que parsea el `PydanticOutputParser`: `respuesta` y
  `fragmentos_usados`. Una respuesta que no es "No lo sé" tiene que citar al menos un fragmento.
  Si el JSON está mal formado, no cita o cita un fragmento que no existe, la cadena reintenta
  (`.with_retry`, hasta `LLM_MAX_ATTEMPTS`).
- **`RespuestaRAG`** es la salida final, con `pregunta`, `respuesta`, `encontrada` y `fuentes`
  (`Fuente`: `archivo`, `seccion`, `fragmento_id`, `relevancia`). Su validador impide una
  respuesta encontrada sin fuentes, o un "No lo sé" con fuentes.

### Decisiones de diseño

**Embeddings locales y el mismo modelo siempre.** Se usa
`paraphrase-multilingual-MiniLM-L12-v2` (fastembed, ONNX), que entiende español, no cuesta
tokens y permite probar la recuperación sin API key. El nombre del modelo queda en los metadatos
de la colección. Si se consulta con otro modelo, `open_vectorstore` corta con
`EmbeddingMismatchError` en lugar de devolver resultados al azar. Cambiar el modelo en el `.env`
cambia la huella, así que la próxima ingesta reindexa sola.

**Persistencia sin trabajo repetido.** La huella combina el contenido de cada documento, el
modelo de embeddings y el tamaño y el solapamiento de los fragmentos. Si coincide con la
guardada, no se vuelve a fragmentar ni a calcular embeddings. Si un documento cambia, la
colección se reconstruye entera, así no quedan fragmentos viejos.

**Las fuentes no dependen del modelo.** El LLM solo dice qué números de fragmento usó. El
archivo, la sección y el ID salen de los metadatos que guardó la ingesta, así una fuente no
puede ser inventada.

**Credenciales.** Las API keys se leen del `.env` como `SecretStr`, que no se imprime ni en los
logs ni en los errores. El `.env`, `./vectorstore` y `.cache/` están en `.gitignore`. Lo prueban
`test_the_chain_runs_against_the_openai_api_without_leaking_the_key` (la key viaja solo en el
encabezado `Authorization`: no aparece en los logs, en la respuesta ni en `repr(settings)`) y
`tests/test_schemas.py`.

### Pruebas

`tests/test_rag_ingest.py`, `tests/test_rag_chain.py` y `tests/test_rag_schemas.py` (38 tests)
corren sin red. Usan Chroma en una carpeta temporal, embeddings de palabras clave y un modelo
falso que solo responde por la vía asíncrona. Cubren:

- el chunking: secciones, IDs, límite de tamaño y solapamiento;
- que una segunda ingesta no reindexa, y que sí reindexa si cambia un documento, con `--rebuild`
  o después de una ingesta que falló;
- el error con otro modelo de embeddings, y los límites de `top_k` (3 a 5);
- las fuentes tomadas de los metadatos, y que el modelo recibe solo el contexto relevante;
- "No lo sé" sin llamar al modelo cuando la pregunta está fuera de contexto;
- que la búsqueda usa la API asíncrona del vector store;
- los reintentos ante JSON inválido, citas inexistentes o un 429 del proveedor;
- las validaciones de `SolicitudRAG` y `RespuestaRAG`;
- una corrida contra la API de OpenAI simulada, con el request que sale.

---

## Pre-entrega 4: Sistema RAG escalable en la nube con Pinecone

Lleva la recuperación de la Pre-entrega 3 a la nube y la mide. La documentación de Nimbus
crece a 12 documentos técnicos (los 4 de `data/` más 8 de `data/ampliado/`: bases de datos,
colas, caché, secretos, CLI, almacenamiento, costos y redes). Se fragmenta, se vectoriza con
`text-embedding-3-small` y se sube a un índice **Pinecone Serverless** con metadatos.
`RAGSystem` combina esa búsqueda vectorial con **BM25** en un `EnsembleRetriever`, y
`evaluate.py` calcula **Recall@5** y **Precision@5** contra un golden set.

```python
from hybrid_rag import HybridSettings, RAGSystem

system = RAGSystem.from_settings(HybridSettings())
system.retrieve("¿Qué dispara la alerta CACHE-NO-TTL?")  # top-5 híbrido: list[Document]
system.retrieve("¿Qué pasa si se llena la memoria?", categoria="datos")  # filtro por metadatos
system.retrieve("SECRET-DETECTED", modo="lexico")  # también "semantico" o "hibrido"
```

### Cómo replicar el índice

1. Creá una cuenta gratis en [pinecone.io](https://www.pinecone.io) y copiá la API key.
2. Completá el `.env` (partiendo de `.env.example`): `PINECONE_API_KEY`, `OPENAI_API_KEY` (los
   embeddings son de OpenAI) e `INDEX_NAME`. El resto tiene valores por defecto.
3. Corré:

```bash
uv run init_index.py          # crea el índice serverless si no existe (aws/us-east-1, 1536, coseno)
uv run ingest_pinecone.py     # fragmenta data/ y data/ampliado/ y los sube al namespace
uv run buscar.py "¿Se puede desplegar un viernes?"   # --modo semantico|lexico, --categoria datos
uv run evaluate.py            # Recall@5 y Precision@5 de los tres modos; --detalle por pregunta
```

`ingest_pinecone.py` también crea el índice si falta, así que alcanza con correrlo a él. Indexar
los 48 fragmentos cuesta menos de un centavo de dólar en embeddings.

### Cómo funciona

| Paso | Dónde | Qué hace |
|---|---|---|
| 1. Índice | `hybrid_rag/infra.py` · `ensure_index` | Si `INDEX_NAME` no está en `pc.list_indexes()`, lo crea con `ServerlessSpec(cloud, region)`, métrica coseno y la dimensión del modelo de embeddings, y espera a que esté listo. Si ya existe con otra dimensión u otra métrica, corta con `IndexConfigError` en lugar de mezclar vectores incompatibles |
| 2. Carga | `hybrid_rag/ingest.py` · `load_corpus` | Lee los `.md` y `.txt` de cada carpeta de `HYBRID_DATA_DIRS` con el mismo `load_documents` de la Pre-entrega 3. El nombre del archivo identifica a la fuente, así que dos archivos con el mismo nombre se rechazan |
| 3. Chunking | `build_chunks` | Reutiliza `split_documents`: primero por sección de Markdown y, si una sección supera `HYBRID_CHUNK_SIZE` (500 tokens de `tiktoken`, el tokenizer del modelo), con `RecursiveCharacterTextSplitter` y 50 tokens de solapamiento |
| 4. Metadatos | `chunk_metadata` | Cada fragmento lleva `chunk_id`, `fuente`, `titulo`, `seccion`, `fragmento`, `categoria`, `etiquetas` y `tokens`. La categoría y las etiquetas salen de `data/catalogo.json`, validado con Pydantic: un documento sin catálogo no se indexa. El **texto original va en la metadata** (`text`), así la búsqueda devuelve el contenido sin consultar otra base |
| 5. Ingesta incremental | `sync_namespace` | Compara un hash del texto, la metadata y el modelo de cada fragmento con el guardado en Pinecone. Vectoriza y sube solo los nuevos o cambiados, en lotes de 100, y borra los que ya no existen. Verifica la dimensión de los vectores antes de subirlos |
| 6. Recuperación híbrida | `hybrid_rag/system.py` · `RAGSystem` | Un `EnsembleRetriever` con dos buscadores: el `PineconeVectorStore` de LangChain (semántico) y un `BM25Retriever` (léxico). Cada uno aporta 10 candidatos y se fusionan con Reciprocal Rank Fusion (pesos 0,5 y 0,5), sin duplicados por `chunk_id`. Devuelve los 5 primeros |
| 7. Evaluación | `hybrid_rag/evaluation.py` · `evaluate.py` | Corre las 18 preguntas de `evaluacion/golden_set.json` en los tres modos y calcula Recall@5, Precision@5 y MRR |

El corpus de BM25 se arma con los fragmentos que **están en Pinecone** (se listan los IDs del
namespace y se traen con `fetch`), no con los archivos locales. Así los dos buscadores ven siempre
el mismo contenido, y `buscar.py` y `evaluate.py` funcionan aunque la máquina no tenga `data/`.

### Salida de ejemplo

Creación del índice e ingesta, dos veces seguidas:

```text
$ uv run init_index.py
INFO hybrid_rag.infra: Creando el índice serverless nimbus-docs (aws/us-east-1, dim 1536)
Índice nimbus-docs creado: serverless aws/us-east-1, dimensión 1536, métrica cosine
$ uv run ingest_pinecone.py
Índice nimbus-docs, namespace docs-nimbus: 48 fragmentos (48 subidos, 0 sin cambios, 0 borrados)
Vectores en el namespace: 48
$ uv run ingest_pinecone.py
Índice nimbus-docs, namespace docs-nimbus: 48 fragmentos (0 subidos, 48 sin cambios, 0 borrados)
Vectores en el namespace: 48
```

Búsqueda híbrida de un código exacto:

```text
$ uv run buscar.py "SECRET-DETECTED"
Top 5 (hibrido) para: SECRET-DETECTED

1. secretos.md#002  [seguridad]  Escaneo de repositorios
   ## Escaneo de repositorios Todos los repositorios pasan por un escáner de secretos en cada push. Si detecta una clave con formato conocido, por ejemplo una que ...
2. secretos.md#001  [seguridad]  Rotación
   ...
```

Filtro por metadatos: con `--categoria datos`, Pinecone filtra con `{"categoria": {"$eq": "datos"}}`
y BM25 busca solo entre los fragmentos de esa categoría:

```text
$ uv run buscar.py "¿Qué pasa si se llena la memoria?" --categoria datos
1. cache.md#003  [datos]  Memoria y desalojo
2. colas-y-eventos.md#001  [datos]  Reintentos y cola de mensajes muertos
3. cache.md#002  [datos]  Invalidación
...
```

### Evaluación

`evaluacion/golden_set.json` tiene 18 pares `{"pregunta", "documento_id_esperado"}`:

- 10 preguntas comunes;
- 4 con identificadores exactos (`SECRET-DETECTED`, `nimbus queue redrive`, `lock_timeout`,
  `403 SignatureExpired`), donde la coincidencia literal debería ayudar;
- 4 parafraseadas, sin las palabras del documento ("¿cómo evito cobrar dos veces lo mismo si un
  aviso me llega repetido?" para la sección de idempotencia), donde debería ayudar la semántica.

Las 8 últimas se escribieron antes de correrlas, sin elegir las que daban mejor resultado.

Un fragmento recuperado cuenta como **útil** si viene del documento esperado:

- **Recall@5**: 1 si el documento esperado aparece entre los 5 recuperados, 0 si no.
- **Precision@5**: fragmentos del documento esperado entre los 5 recuperados, dividido 5.
- **MRR**: 1 / posición del primer fragmento útil. Mide si lo correcto aparece arriba, que es lo
  que más pesa cuando el contexto va a un LLM.

```text
$ uv run evaluate.py
Golden set: 18 preguntas · 48 fragmentos indexados · k=5 · peso semántico 0.5

modo        Recall@5  Precision@5    MRR  P@k máx.
--------------------------------------------------
hibrido         1.00         0.40   1.00      0.80
semantico       1.00         0.46   0.97      0.80
lexico          1.00         0.40   0.91      0.80

P@k máx.: la Precision@k más alta posible, porque un documento con menos de k fragmentos no puede llenar el top-k.
```

Lectura de los resultados:

- **Recall@5 es 1,00 en los tres modos**: en las 18 preguntas el documento correcto aparece en
  el top 5. Con 12 documentos esta métrica discrimina poco.
- **El modo híbrido es el único que pone un fragmento correcto primero en las 18 preguntas**
  (MRR 1,00). La búsqueda semántica falla el primer puesto en una pregunta parafraseada: para
  "¿cómo evito cobrar dos veces…?" pone primero observabilidad. BM25 lo falla en tres, entre
  ellas "¿cuántos días se conservan los backups?", donde puntúa más alto a secretos. La fusión
  corrige esos casos porque un fragmento bien ubicado en las dos listas sube.
- **La precisión del híbrido (0,40) es menor que la del semántico (0,46).** RRF intercala las
  colas de las dos listas, y lo que cada buscador trae en los puestos 3 a 5 suele ser de otros
  documentos. Es el costo de ganar el primer puesto en todas las preguntas.
- **El techo de Precision@5 es 0,80**: cada documento tiene 4 secciones y por eso 4 fragmentos,
  así que ninguno puede llenar los 5 puestos.

Probé otros pesos sobre el mismo golden set. Con 0,3 para la semántica, el MRR baja a 0,94; con
0,7, la precisión sube a 0,42 y el MRR queda en 1,00. Dejé 0,5: una diferencia de 0,02 en 18
preguntas no alcanza para elegir, y ajustar el peso con las mismas preguntas que se usan para
medir lo sobreajustaría.

### Decisiones de diseño

**Embeddings de OpenAI y dimensión validada.** `text-embedding-3-small` (1536 dimensiones) es el
modelo que sugiere la consigna. La dimensión del índice sale del modelo configurado, no de un
número aparte. Hay tres controles contra el desajuste de dimensiones: al crear o abrir el índice,
al subir vectores y al consultar.

**Fragmentos por sección.** La consigna sugiere fragmentos de 500 a 800 tokens. Acá el límite es
500, pero cada sección de estos documentos mide entre 56 y 152 tokens y es una idea completa (por
ejemplo, "Reintentos y cola de mensajes muertos"). Juntar secciones distintas para llegar a 500
mezclaría temas en un mismo vector. Con documentos más largos, el `RecursiveCharacterTextSplitter`
corta las secciones que pasen de 500.

**Metadatos con esquema fijo.** Las claves de metadata son siempre las mismas (`ChunkMetadata`,
un `TypedDict`) y la categoría sale de un catálogo validado. Así se evita el "schema drift": que
un proceso guarde `categoria` y otro `category`, y los filtros dejen de encontrar documentos.
Pinecone rechaza valores nulos, por eso la sección solo se guarda cuando existe. Además, guarda
todos los números como decimales: `fragmento` vuelve como `3.0` y se convierte a entero al leer.

**Namespace por corpus.** Los vectores van al namespace `docs-nimbus`. Otro corpus o entorno
(por ejemplo, `staging`) puede compartir el índice sin mezclar resultados, cambiando solo
`PINECONE_NAMESPACE`.

**Ingesta idempotente e incremental.** Los IDs son deterministas (`cache.md#003`), así que volver
a subir un fragmento lo reemplaza en lugar de duplicarlo. El hash por fragmento hace que una
segunda ingesta no gaste embeddings, y los fragmentos de documentos borrados se eliminan.

**Reintentos donde sirven.** Las llamadas a Pinecone (upsert, fetch y delete) reintentan con
backoff exponencial ante errores temporales: 5xx, 429 y cortes de conexión. Un 400 no se reintenta,
porque volvería a fallar igual. Los embeddings usan los reintentos del cliente de OpenAI.

**BM25 para español.** El `BM25Retriever` por defecto separa por espacios, así que "Redis," y
"redis" serían palabras distintas. `bm25_tokens` pasa a minúsculas, saca tildes y stopwords, y
guarda los códigos compuestos enteros y por partes: `DB-REPLICA-LAG` encuentra tanto la consulta
exacta como "réplica".

**Credenciales.** `PINECONE_API_KEY` y `OPENAI_API_KEY` se leen del `.env` como `SecretStr`, así
que no aparecen en `repr` (`test_keys_are_hidden_when_printed`). Un error de configuración muestra
qué variable está mal pero no los valores leídos (`test_a_config_error_never_echoes_the_values_it_read`).
Si falta alguna key, los scripts terminan con un mensaje que dice cuál. La de OpenAI se controla
antes de la primera llamada a Pinecone, así una ingesta sin ella no llega a crear el índice
(`test_ingest_stops_on_a_missing_openai_key_before_touching_pinecone`). El `.gitignore` excluye
`.env` y cualquier `.env.*` salvo `.env.example`.

**Pre-entrega 3 intacta.** Los 8 documentos nuevos están en `data/ampliado/` porque la Pre-entrega
3 lee solo el primer nivel de `data/`. Con los 12 documentos, su umbral de relevancia (0,45),
calibrado para 4, dejaba pasar fragmentos de otros temas. Así sigue indexando sus 4 documentos y
su salida de ejemplo no cambia.

`langchain-community`, de donde sale `BM25Retriever`, avisa que dejará de mantenerse. La consigna
pide ese recuperador, así que se usa, y el aviso queda visible en los tests en lugar de silenciarlo.

**Límite de escala de BM25.** La parte vectorial escala con Pinecone, pero `BM25Retriever` arma su
índice en memoria con todos los fragmentos del namespace, que se traen de Pinecone cada vez que se
construye un `RAGSystem`. Con 48 fragmentos es instantáneo; con cientos de miles no entraría en
memoria. A esa escala, la parte léxica se movería al propio Pinecone con vectores dispersos
(sparse) en un índice híbrido, y la fusión la haría la consulta en lugar de `EnsembleRetriever`.

### Pruebas

`tests/test_hybrid_*.py` (78 tests) corren sin red. Usan un Pinecone falso que pagina IDs, cuenta
lotes y puede fallar a pedido, y un `InMemoryVectorStore` con embeddings de palabras clave en el
lugar de Pinecone. Cubren:

- la creación del índice serverless, la espera hasta que está listo, y el rechazo de un índice
  con otra dimensión o métrica, tanto al crearlo como al abrirlo para consultar;
- `RAGSystem.from_settings`: que una búsqueda semántica consulta el namespace configurado y
  devuelve el texto guardado en la metadata, y que el corpus de BM25 se trae del índice;
- los lotes de 100, el reintento de un error 503 y que un 400 no se reintenta;
- la metadata de cada fragmento, el catálogo obligatorio y los nombres de archivo repetidos;
- la ingesta incremental: la primera sube todo, la segunda no vectoriza nada, un cambio
  revectoriza solo ese fragmento y un documento borrado se elimina del índice;
- que vectores de otra dimensión nunca se suben;
- `RAGSystem`: top-k sin duplicados, que el híbrido es la unión de los dos buscadores, el filtro
  por categoría en ambos y los pesos;
- el tokenizador de BM25;
- Recall@k, Precision@k y MRR con valores calculados a mano, y que el golden set del repo apunta
  a documentos que existen;
- la configuración: nombres de índice válidos, claves ocultas y vacías, y `HYBRID_FETCH_K` ≥
  `HYBRID_TOP_K`.
