/* The formulas of the memory calculator: pure functions without the page.
   tools/check_calculator.py runs this file in Node and compares it with the
   Python listings of chapter 2 on every model of data/models.json. */
const Memory = (function () {
  /* Fields without which the cache of a model cannot be calculated. */
  function missing(config) {
    const need = config.kv_lora_rank ? ["num_hidden_layers", "qk_rope_head_dim"]
      : config.head_dim ? ["num_hidden_layers", "num_key_value_heads"]
      : ["num_hidden_layers", "num_key_value_heads", "hidden_size", "num_attention_heads"];
    return need.filter(name => !(config[name] > 0));
  }
  /* Layers grouped by what each stores: values per token and the number of recent tokens kept. */
  function groups(config) {
    const layers = config.num_hidden_layers;
    if (config.kv_lora_rank) {
      const latent = config.kv_lora_rank + config.qk_rope_head_dim + (config.index_head_dim || 0);
      return [{ layers: layers, elements: latent, window: null }];
    }
    const head = config.head_dim || Math.floor(config.hidden_size / config.num_attention_heads);
    const elements = 2 * config.num_key_value_heads * head;
    if (config.full_attention_interval) {
      return [{ layers: Math.floor(layers / config.full_attention_interval), elements: elements, window: null }];
    }
    const sliding = (config.layer_types || []).filter(t => t === "sliding_attention").length;
    if (!sliding) return [{ layers: layers, elements: elements, window: null }];
    const full = 2 * (config.num_global_key_value_heads || config.num_key_value_heads) * (config.global_head_dim || head);
    return [{ layers: layers - sliding, elements: full, window: null },
            { layers: sliding, elements: elements, window: config.sliding_window }];
  }
  /* Values stored for one sequence of the given length. */
  function elements(parts, tokens) {
    return parts.reduce((sum, g) => sum + g.layers * g.elements * Math.min(tokens, g.window || tokens), 0);
  }
  function estimate(model, s) {
    const parts = groups(model.config);
    const weights = model.parameters * s.wbits / 8;
    const sequence = elements(parts, s.context) * s.kbits / 8;
    const cache = sequence * s.sequences;
    const usable = s.memory * (1 - s.reserve);
    return {
      weights: weights, sequence: sequence, cache: cache, total: weights + cache,
      perToken: elements(parts, 1) * s.kbits / 8,
      fits: usable > weights ? Math.floor((usable - weights) / sequence) : 0,
      accelerators: Math.ceil((weights + cache) / usable),
      decodeBound: s.bandwidth / (model.active * s.wbits / 8 + sequence)
    };
  }
  return { missing: missing, groups: groups, elements: elements, estimate: estimate };
})();
