# vLLM Guided JSON Implementation for LightRAG

## Overview

This implementation adds support for vLLM's `guided_json` parameter to enable constrained decoding with JSON schema validation for entity extraction in LightRAG. This provides stronger guarantees than traditional delimiter-based parsing or OpenAI's `response_format`.

## Changes Made

### 1. Pydantic Schemas ([types.py](lightrag-fork/LightRAG/lightrag/types.py))

Added structured formats for entity extraction:

```python
class EntityRecord(BaseModel):
    """Single entity extraction record."""
    entity_name: str
    entity_type: str
    entity_description: str

class RelationRecord(BaseModel):
    """Single relation extraction record."""
    source_entity: str
    target_entity: str
    relationship_keywords: str
    relationship_description: str

class GPTEntityExtractionFormat(BaseModel):
    """Structured format for entity and relationship extraction."""
    entities: list[EntityRecord]
    relationships: list[RelationRecord]
```

### 2. Enhanced LLM Cache Wrapper ([utils.py](lightrag-fork/LightRAG/lightrag/utils.py))

Extended `use_llm_func_with_cache()` with new parameters:

```python
async def use_llm_func_with_cache(
    ...
    response_format: type = None,  # Pydantic BaseModel for structured output
    use_vllm_guided_json: bool = False,  # Enable vLLM mode
) -> tuple[str, int]:
```

### 3. OpenAI Client Integration ([openai.py](lightrag-fork/LightRAG/lightrag/llm/openai.py))

Modified `openai_complete_if_cache()` to support both OpenAI and vLLM modes:

**vLLM Mode (guided_json):**
```python
if use_vllm_guided_json:
    json_schema = response_format.model_json_schema()
    extra_body = {
        "guided_json": json_schema,
        "guided_decoding_backend": "xgrammar"
    }
    kwargs["extra_body"] = extra_body
```

**OpenAI Mode (response_format):**
```python
else:
    kwargs["response_format"] = response_format
```

**Response Handling:**
- vLLM: Returns JSON string in `message.content`
- OpenAI: Returns parsed Pydantic model in `message.parsed`

### 4. Entity Extraction Updates ([operate.py](lightrag-fork/LightRAG/lightrag/operate.py))

**Enhanced extraction with guided JSON support:**

```python
# Check if vLLM guided JSON is enabled
use_guided_json = global_config.get("use_vllm_guided_json", False)

# Add guided JSON parameters if enabled
if use_guided_json:
    extraction_kwargs["response_format"] = GPTEntityExtractionFormat
    extraction_kwargs["use_vllm_guided_json"] = True
```

**Dual-mode processing in `_process_extraction_result()`:**

1. **JSON Mode** (guided_json): Parses structured JSON response
2. **Delimiter Mode** (fallback): Uses original tuple-delimiter parsing

Both modes produce the same internal data structure for seamless compatibility.

### 5. Configuration ([lightrag.py](lightrag-fork/LightRAG/lightrag/lightrag.py))

Added configuration field:

```python
use_vllm_guided_json: bool = field(
    default=os.getenv("USE_VLLM_GUIDED_JSON", "false").lower() in ("true", "1", "yes")
)
```

## Usage

### Enable vLLM Guided JSON

**Option 1: Environment Variable**
```bash
export USE_VLLM_GUIDED_JSON=true
```

**Option 2: Direct Configuration**
```python
from lightrag import LightRAG

rag = LightRAG(
    working_dir="./rag_storage",
    llm_model_func=your_llm_function,
    use_vllm_guided_json=True  # Enable guided JSON
)
```

### vLLM Server Requirements

Start vLLM with guided decoding enabled:

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --dtype float32 \
  --guided-decoding-backend xgrammar \
  --port 8001
```

**Important:**
- `--dtype float32` is required (xgrammar doesn't support bfloat16 on CPU)
- `--guided-decoding-backend xgrammar` enables constrained decoding

## Benefits

### Compared to Delimiter-Based Parsing

❌ **Old Approach:**
```
entity<|#|>Tokyo<|#|>location<|#|>Tokyo is the capital...
relation<|#|>Tokyo<|#|>Japan<|#|>capital<|#|>Tokyo is capital of Japan
```

✅ **New Approach (Guided JSON):**
```json
{
  "entities": [
    {
      "entity_name": "Tokyo",
      "entity_type": "location",
      "entity_description": "Tokyo is the capital..."
    }
  ],
  "relationships": [...]
}
```

**Advantages:**
1. **Guaranteed schema compliance** - vLLM enforces structure at token level
2. **Eliminates parsing errors** - No delimiter corruption or misformatting
3. **Better reliability** - Mathematical guarantee vs. prompt-based hints
4. **Easier debugging** - Structured data is self-documenting
5. **Type safety** - Pydantic validation ensures data quality

### Compared to OpenAI `response_format`

| Feature | vLLM `guided_json` | OpenAI `response_format` |
|---------|-------------------|-------------------------|
| **Enforcement** | Token-level constraint | Post-processing |
| **Guarantee** | Hard (mathematical) | Soft (may still fail) |
| **Speed** | Constrained decoding | No overhead |
| **Cost** | Local (free) | API costs |
| **Backend** | xgrammar/outlines | Proprietary |

## Backward Compatibility

The implementation maintains full backward compatibility:

- **Disabled by default** - Must explicitly enable `use_vllm_guided_json=True`
- **Fallback parsing** - If JSON parsing fails, falls back to delimiter-based
- **Same output format** - Both modes produce identical internal data structures
- **No breaking changes** - Existing code continues to work unchanged

## Testing

Test the implementation:

```python
# 1. Start vLLM server with guided decoding
# 2. Enable guided JSON in LightRAG
rag = LightRAG(
    working_dir="./test_rag",
    use_vllm_guided_json=True
)

# 3. Insert documents - entity extraction uses guided JSON
await rag.ainsert("Tokyo is the capital of Japan...")

# 4. Verify structured extraction in logs
# Look for: "Using vLLM guided JSON for entity extraction"
```

## Future Enhancements

Potential improvements:

1. **Auto-detection** - Detect vLLM from base_url patterns
2. **Keyword extraction** - Extend guided JSON to keyword extraction
3. **Custom schemas** - Allow user-defined extraction schemas
4. **Performance metrics** - Track JSON vs delimiter mode performance
5. **Error recovery** - Automatic fallback on schema validation failures

## References

- [vLLM Guided Decoding Documentation](https://docs.vllm.ai/en/latest/features/guided_decoding.html)
- [xgrammar Backend](https://github.com/mlc-ai/xgrammar)
- [OpenAI Structured Outputs](https://platform.openai.com/docs/guides/structured-outputs)
