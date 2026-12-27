# Benchmarks

Latest: **2026-12-27T04:54:45Z** — commit `89cb697`

## hoosh

| Benchmark | Baseline (`a437b74`) | Previous (`5a372de`) | Current (`89cb697`) |
|-----------|------|------|------|
| `route_select_20_providers` | 436 ns | 417 ns **-4%** | 413 ns **-5%** |
| `route_round_robin_10` | 71 ns | 71 ns | 76 ns +7% |
| `pool_reserve_commit` | 26 ns | 25 ns **-4%** | 26 ns |
| `pool_available` | 3 ns | 3 ns | 3 ns |
| `cache_get_hit` | 53 ns | 52 ns | 54 ns |
| `cache_get_miss` | 46 ns | 38 ns **-17%** | 40 ns **-13%** |
| `cache_insert` | 95 ns | 93 ns | 97 ns |
| `cache_insert_full` | 695 ns | 655 ns **-6%** | 729 ns +5% |
| `route_matches_model` | 16 ns | 16 ns | 17 ns +6% |
| `estimate_tokens_per_provider` | 6 ns | 5 ns **-17%** | 6 ns |
| `dlp_scan_clean_prompt` | 965 ns | 923 ns **-4%** | 967 ns |
| `mcp_tools_list` | 1.74 us | 1.65 us **-5%** | 1.79 us +3% |
| `mcp_tools_call` | 2.72 us | 2.59 us **-5%** | 2.81 us +3% |
| `mcp_szal_math_eval` | 5.20 us | 5.12 us | 5.46 us +5% |
| `batch_split_4` | 636 ns | 610 ns **-4%** | 670 ns +5% |
| `latency_bucket_find` | 36 ns | 34 ns **-6%** | 37 ns |
| `work_queue_push_pop` | 115 ns | 110 ns **-4%** | 119 ns +3% |
| `cli_parse_serve` | 1.77 us | 1.46 us **-17%** | 1.27 us **-28%** |
| `auth_verify_token` | 59 ns | 55 ns **-7%** | 62 ns +5% |
| `auth_verify_wrong_late` | 59 ns | 56 ns **-5%** | 61 ns +3% |
| `auth_verify_wrong_early` | 59 ns | 56 ns **-5%** | 61 ns +3% |
| `rate_limit_check` | 50 ns | 48 ns **-4%** | 50 ns |
| `cost_record_known_model` | 105 ns | 109 ns +4% | 109 ns +4% |
| `cost_record_local_free` | 57 ns | 57 ns | 59 ns +4% |
| `cost_record_live_catalog` | 396 ns | 367 ns **-7%** | 351 ns **-11%** |
| `metadata_lookup_live_catalog` | 303 ns | 241 ns **-20%** | 259 ns **-15%** |
| `catalog_body_build_200` | 810.93 us | 775.36 us **-4%** | 830.66 us |
| `catalog_body_held_200` | 5 ns | 5 ns | 5 ns |
| `models_list_200_arena` | 147.49 us | 135.85 us **-8%** | 150.18 us |
| `recommend_200` | 452.53 us | 433.23 us **-4%** | 470.18 us +4% |
| `ollama_effort` | 567 ns | 549 ns **-3%** | 594 ns +5% |
| `audit_record_sign` | 2.26 us | 2.25 us | 3.20 us +42% |
| `event_publish_ring` | 177 ns | 175 ns | 180 ns |
| `event_completed_ring` | 512 ns | 502 ns | 527 ns |
| `provider_err_set_utf8_511b` | 2.77 us | 2.71 us | 2.89 us +4% |
| `trace_begin_child` | 412 ns | 407 ns | 423 ns |
| `cache_key_arena` | 601 ns | 584 ns | 633 ns +5% |
| `chat_body_arena` | 1.92 us | 1.84 us **-4%** | 2.01 us +5% |
| `provider_body_arena` | 1.19 us | 1.14 us **-4%** | 1.24 us +4% |
| `anthropic_body_tool_call_4k` | 36.43 us | 35.10 us **-4%** | 38.63 us +6% |
| `gemini_body_tool_call_4k` | 37.35 us | 35.70 us **-4%** | 39.04 us +5% |
| `responses_body_tool_call_4k` | 42.35 us | 40.79 us **-4%** | 45.06 us +6% |
| `toolsig_keep_and_return_20k` | 7.28 us | 7.00 us **-4%** | 7.64 us +5% |
| `images_none_4k` | 3.56 us | 3.42 us **-4%** | 3.80 us +7% |
| `image_1mb_to_anthropic` | 2.25 ms | 2.42 ms +8% | 2.35 ms +5% |
| `thinking_back_renamed` | 2.21 us | 2.14 us **-3%** | 2.32 us +5% |
| `thinking_back_none` | 446 ns | 433 ns | 472 ns +6% |
| `anthropic_body_cached_4k` | 36.92 us | 35.52 us **-4%** | 38.98 us +6% |
| `splice_args_4k` | 14.53 us | 13.79 us **-5%** | 16.55 us +14% |
| `sse_chunk_send` | 706 ns | 679 ns **-4%** | 992 ns +41% |
| `http_request_head` | 496 ns | 483 ns | 734 ns +48% |
| `stream_line_openai` | 3.49 us | 3.25 us **-7%** | 3.77 us +8% |
| `stream_line_anthropic` | 2.06 us | 1.90 us **-8%** | 2.38 us +16% |
| `stream_line_responses` | 1.81 us | 1.70 us **-6%** | 2.73 us +51% |
| `tentib_reply_8tok` | 60.35 us | 59.37 us | 106.60 us +77% |
| `tentib_reply_22tok` | 158.67 us | 153.11 us **-3%** | 171.46 us +8% |
| `tentib_reply_22tok_sampled` | 373.61 us | 359.58 us **-4%** | 405.41 us +9% |
| `tentib_pick_temperature` | 5.56 us | 5.22 us **-6%** | 5.85 us +5% |
| `tentib_pick_top_p` | 12.77 us | 12.21 us **-4%** | 13.78 us +8% |
| `tentib_load` | 200.37 us | 185.98 us **-7%** | 204.24 us |
| `tentib_reload_same` | 33.01 us | 31.40 us **-5%** | 35.43 us +7% |
| `tentib_load_same_shape` | 152.32 us | 140.26 us **-8%** | 155.83 us |
| `span_forward_off` | 18 ns | 18 ns | 19 ns +6% |
| `span_forward_json` | 2.84 us | 2.74 us **-3%** | 6.03 us +113% |
| `span_forward_protobuf` | 3.50 us | 3.33 us **-5%** | 6.83 us +95% |
| `semantic_parse_768` | 30.08 us | 29.04 us **-3%** | 31.79 us +6% |
| `semantic_keep_768` | 1.92 us | 1.80 us **-6%** | 1.98 us |
| `semantic_find_1000x768` | 782.80 us | 754.29 us **-4%** | 816.14 us +4% |
| `speech_plan_sentence` | 57.48 us | 55.49 us **-3%** | 61.02 us +6% |
| `speech_render_sentence` | 20.53 ms | 18.90 ms **-8%** | 23.48 ms +14% |
| `req_index_short` | 448 ns | 420 ns **-6%** | 461 ns |
| `req_index_1mb` | 503.85 us | 481.43 us **-4%** | 540.05 us +7% |
| `compress_ws_1mb` | 2.12 ms | 2.06 ms **-3%** | 2.28 ms +8% |
| `compact_240_messages` | 97.86 us | 91.94 us **-6%** | 100.86 us +3% |
| `prune_80_calls` | 204.19 us | 194.19 us **-5%** | 247.76 us +21% |

---

Generated by `./scripts/bench-history.sh`. Full history in `bench-history.csv`.
