# Benchmarks

Latest: **2026-12-23T20:05:10Z** — commit `f2bb4a1`

## hoosh

| Benchmark | Baseline (`4f0a1b6`) | Previous (`63bbc8d`) | Current (`f2bb4a1`) |
|-----------|------|------|------|
| `route_select_20_providers` | 449 ns | 411 ns **-8%** | 400 ns **-11%** |
| `route_round_robin_10` | 74 ns | 70 ns **-5%** | 66 ns **-11%** |
| `pool_reserve_commit` | 22 ns | 21 ns **-5%** | 21 ns **-5%** |
| `pool_available` | 3 ns | 3 ns | 3 ns |
| `cache_get_hit` | 57 ns | 55 ns **-4%** | 51 ns **-11%** |
| `cache_get_miss` | 40 ns | 38 ns **-5%** | 36 ns **-10%** |
| `cache_insert` | 96 ns | 92 ns **-4%** | 87 ns **-9%** |
| `cache_insert_full` | 713 ns | 674 ns **-5%** | 640 ns **-10%** |
| `route_matches_model` | 16 ns | 16 ns | 15 ns **-6%** |
| `estimate_tokens_per_provider` | 6 ns | 5 ns **-17%** | 5 ns **-17%** |
| `dlp_scan_clean_prompt` | 2.74 us | 2.55 us **-7%** | 2.59 us **-6%** |
| `mcp_tools_list` | 1.81 us | 1.66 us **-8%** | 1.68 us **-7%** |
| `mcp_tools_call` | 2.85 us | 2.59 us **-9%** | 2.58 us **-10%** |
| `mcp_szal_math_eval` | 5.32 us | 4.88 us **-8%** | 4.90 us **-8%** |
| `batch_split_4` | 476 ns | 433 ns **-9%** | 412 ns **-13%** |
| `latency_bucket_find` | 33 ns | 30 ns **-9%** | 32 ns **-3%** |
| `work_queue_push_pop` | 118 ns | 110 ns **-7%** | 108 ns **-8%** |
| `cli_parse_serve` | 1.88 us | 1.91 us | 1.83 us |
| `auth_verify_token` | 61 ns | 56 ns **-8%** | 55 ns **-10%** |
| `auth_verify_wrong_late` | 61 ns | 56 ns **-8%** | 56 ns **-8%** |
| `auth_verify_wrong_early` | 60 ns | 55 ns **-8%** | 56 ns **-7%** |
| `rate_limit_check` | 50 ns | 46 ns **-8%** | 46 ns **-8%** |
| `cost_record_known_model` | 84 ns | 77 ns **-8%** | 84 ns |
| `cost_record_local_free` | 39 ns | 36 ns **-8%** | 36 ns **-8%** |
| `cost_record_live_catalog` | 249 ns | 228 ns **-8%** | 255 ns |
| `metadata_lookup_live_catalog` | 232 ns | 213 ns **-8%** | 227 ns |
| `catalog_body_build_200` | 1.02 ms | 940.20 us **-8%** | 939.88 us **-8%** |
| `catalog_body_held_200` | 5 ns | 5 ns | 5 ns |
| `models_list_200_arena` | 552.75 us | 504.57 us **-9%** | 506.07 us **-8%** |
| `recommend_200` | 445.40 us | 407.45 us **-9%** | 406.65 us **-9%** |
| `ollama_effort` | 563 ns | 576 ns | 521 ns **-7%** |
| `audit_record_sign` | 2.30 us | 2.17 us **-5%** | 2.16 us **-6%** |
| `event_publish_ring` | 184 ns | 167 ns **-9%** | 166 ns **-10%** |
| `event_completed_ring` | 527 ns | 477 ns **-9%** | 473 ns **-10%** |
| `provider_err_set_utf8_511b` | 2.83 us | 2.60 us **-8%** | 2.57 us **-9%** |
| `trace_begin_child` | 424 ns | 389 ns **-8%** | 393 ns **-7%** |
| `cache_key_arena` | 687 ns | 625 ns **-9%** | 570 ns **-17%** |
| `chat_body_arena` | 1.99 us | 1.82 us **-8%** | 1.81 us **-9%** |
| `provider_body_arena` | 1.53 us | 1.41 us **-8%** | 1.28 us **-16%** |
| `anthropic_body_tool_call_4k` | 49.34 us | 45.29 us **-8%** | 38.41 us **-22%** |
| `gemini_body_tool_call_4k` | 51.72 us | 47.90 us **-7%** | 40.74 us **-21%** |
| `responses_body_tool_call_4k` | 62.27 us | 57.44 us **-8%** | 44.70 us **-28%** |
| `toolsig_keep_and_return_20k` | 7.67 us | 7.04 us **-8%** | 6.96 us **-9%** |
| `images_none_4k` | 5.54 us | 5.07 us **-8%** | 3.42 us **-38%** |
| `image_1mb_to_anthropic` | 3.62 ms | 3.31 ms **-9%** | 2.17 ms **-40%** |
| `thinking_back_renamed` | 2.48 us | 2.25 us **-9%** | 2.38 us **-4%** |
| `thinking_back_none` | 479 ns | 439 ns **-8%** | 431 ns **-10%** |
| `anthropic_body_cached_4k` | 49.62 us | 45.97 us **-7%** | 38.99 us **-21%** |
| `splice_args_4k` | 14.85 us | 13.83 us **-7%** | 13.85 us **-7%** |
| `sse_chunk_send` | 1.40 us | 1.26 us **-10%** | 1.29 us **-8%** |
| `http_request_head` | 537 ns | 491 ns **-9%** | 495 ns **-8%** |
| `stream_line_openai` | 3.42 us | 3.13 us **-9%** | 3.33 us |
| `stream_line_anthropic` | 3.40 us | 3.23 us **-5%** | 3.09 us **-9%** |
| `stream_line_responses` | 2.50 us | 2.42 us **-3%** | 2.35 us **-6%** |
| `tentib_reply_8tok` | 61.49 us | 56.26 us **-9%** | 56.78 us **-8%** |
| `tentib_reply_22tok` | 162.72 us | 149.18 us **-8%** | 149.74 us **-8%** |
| `tentib_reply_22tok_sampled` | 381.69 us | 350.34 us **-8%** | 356.35 us **-7%** |
| `tentib_pick_temperature` | 5.63 us | 5.14 us **-9%** | 5.14 us **-9%** |
| `tentib_pick_top_p` | 12.99 us | 11.84 us **-9%** | 12.00 us **-8%** |
| `tentib_load` | 197.43 us | 184.35 us **-7%** | 192.61 us |
| `tentib_reload_same` | 34.47 us | 30.98 us **-10%** | 31.25 us **-9%** |
| `tentib_load_same_shape` | 156.95 us | 142.93 us **-9%** | 145.91 us **-7%** |
| `span_forward_off` | 20 ns | 17 ns **-15%** | 17 ns **-15%** |
| `span_forward_json` | 2.88 us | 2.62 us **-9%** | 2.61 us **-9%** |
| `span_forward_protobuf` | 3.62 us | 3.31 us **-9%** | 3.31 us **-9%** |
| `semantic_parse_768` | 31.86 us | 29.27 us **-8%** | 28.80 us **-10%** |
| `semantic_keep_768` | 1.98 us | 1.81 us **-9%** | 1.85 us **-7%** |
| `semantic_find_1000x768` | 810.51 us | 730.73 us **-10%** | 740.17 us **-9%** |
| `speech_plan_sentence` | 59.31 us | 54.69 us **-8%** | 55.09 us **-7%** |
| `speech_render_sentence` | 21.25 ms | 19.45 ms **-8%** | 19.58 ms **-8%** |
| `req_index_short` | — | — | 388 ns |
| `req_index_1mb` | — | — | 479.77 us |
| `compress_ws_1mb` | — | — | 2.02 ms |

---

Generated by `./scripts/bench-history.sh`. Full history in `bench-history.csv`.
