# Gradio Errors Tracking

**Purpose:** Track errors that occur despite following Gradio 6.x guidelines for potential bug reports.

---

## Errors Encountered

### 1. `theme` Parameter Not Supported in gr.Blocks()
**Date:** 2025-11-30
**Gradio Version:** 6.0.1
**Error:**
```
TypeError: BlockContext.__init__() got an unexpected keyword argument 'theme'
```

**Code That Failed:**
```python
with gr.Blocks(
    title="Local AI Media Scout",
    theme=gr.themes.Soft(),
    css="..."
) as demo:
```

**Documentation Reference:** None found explicitly stating theme is unsupported in gr.Blocks()
**Workaround:** Removed `theme` parameter
**Status:** Resolved with workaround

---

### 2. `css` Parameter Not Supported in gr.Blocks()
**Date:** 2025-11-30
**Gradio Version:** 6.0.1
**Error:**
```
TypeError: BlockContext.__init__() got an unexpected keyword argument 'css'
```

**Code That Failed:**
```python
with gr.Blocks(
    title="Local AI Media Scout",
    css="""
    .privacy-banner { ... }
    """
) as demo:
```

**Documentation Reference:** CSS parameter mentioned in some examples but not working in 6.0.1
**Workaround:** Moved CSS into gr.HTML() component using inline styles
**Status:** Resolved with workaround

---

## Notes

- Both `theme` and `css` parameters appear in various online examples but don't work in Gradio 6.0.1
- These may be features from earlier or later versions of Gradio
- Current implementation uses inline styles and gr.update() for dynamic updates

---

**Last Updated:** 2025-11-30
