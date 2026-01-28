# Quick Start: vLLM Guided JSON for LightRAG

## 1. Start vLLM Server

```bash
# Start vLLM with guided decoding support
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --dtype float32 \
  --guided-decoding-backend xgrammar \
  --port 8001
```

## 2. Configure LightRAG

**Using Environment Variable:**
```bash
export USE_VLLM_GUIDED_JSON=true
export OPENAI_API_BASE=http://localhost:8001/v1
```

**Or in Python:**
```python
from lightrag import LightRAG
from lightrag.llm import openai_complete

# Configure vLLM endpoint
llm_model_func = lambda *args, **kwargs: openai_complete(
    *args,
    **kwargs,
    base_url="http://localhost:8001/v1",
    api_key="dummy"
)

# Create LightRAG instance with guided JSON enabled
rag = LightRAG(
    working_dir="./rag_storage",
    llm_model_func=llm_model_func,
    llm_model_name="Qwen/Qwen2.5-1.5B-Instruct",
    use_vllm_guided_json=True  # ✅ Enable guided JSON
)
```

## 3. Use as Normal

```python
# Insert documents - entity extraction uses guided JSON automatically
await rag.ainsert("Tokyo is the capital of Japan and the largest city...")

# Query - works the same as before
result = await rag.aquery("Tell me about Tokyo")
print(result)
```

## 4. Verify It's Working

Check logs for:
```
DEBUG: Using vLLM guided JSON for entity extraction on chunk: chunk-xxxxx
DEBUG: Extracted N entities and M relationships from JSON
```

## Key Differences from Normal LightRAG

| Aspect | Traditional | With Guided JSON |
|--------|------------|------------------|
| **Entity Extraction** | Delimiter-based (`<\|#\|>`) | JSON schema-enforced |
| **Reliability** | Parsing can fail | Guaranteed structure |
| **Format** | `entity<\|#\|>name<\|#\|>type<\|#\|>desc` | `{"entities": [...]}` |
| **Configuration** | Default | `use_vllm_guided_json=True` |

## Troubleshooting

### Error: "vLLM request failed"
- Check vLLM server is running: `curl http://localhost:8001/v1/models`
- Verify guided decoding is enabled in vLLM startup command

### Error: "Failed to parse vLLM output as JSON"
- vLLM may not have xgrammar enabled
- Check server started with `--guided-decoding-backend=xgrammar`
- Verify model supports constrained decoding

### Falls back to delimiter parsing
- Set `USE_VLLM_GUIDED_JSON=true` or `use_vllm_guided_json=True`
- Check logs for "Using vLLM guided JSON" message
- Verify response_format parameter is reaching the LLM function

## Advanced Configuration

### Custom Schema (Future Enhancement)

```python
from pydantic import BaseModel

class CustomEntityFormat(BaseModel):
    entities: list[dict]
    relationships: list[dict]
    metadata: dict  # Additional fields

# Use custom schema (requires additional implementation)
rag = LightRAG(
    ...,
    entity_extraction_schema=CustomEntityFormat
)
```

### Mixed Mode (Use Guided JSON for Some Operations)

```python
# Enable only for entity extraction
rag = LightRAG(
    ...,
    use_vllm_guided_json=True  # Only affects entity extraction
)

# Queries still use normal text generation
result = await rag.aquery("What is Tokyo?")
```

## Performance Expectations

- **Slower per request** - Constrained decoding adds overhead
- **Higher reliability** - Eliminates parsing failures
- **Better scalability** - Fewer retries needed
- **Local cost** - No API fees for vLLM

## Comparison with OpenAI

```python
# OpenAI (if you have access)
rag_openai = LightRAG(
    ...,
    use_vllm_guided_json=False  # Uses OpenAI's response_format
)

# vLLM (local, free)
rag_vllm = LightRAG(
    ...,
    use_vllm_guided_json=True  # Uses vLLM's guided_json
)
```

Both produce identical results, but vLLM provides stronger guarantees and is free to run locally.
